"""Stage A: vision mechanism test.

Split CIFAR-100: 20 tasks of 5 classes, class-incremental (no task label at test time).
The stream has 25 steps: the 20 tasks plus 5 earlier tasks that return.
Frozen ResNet-18 (ImageNet weights) turns each image into 512 features once; those are cached.
On top of it every method has a trainable base layer (512 -> 256, ReLU) and a cosine head.
All methods share the same memory cap in bytes (CFG["budget_bytes"]).

Run:  python3 stage_a_vision.py                 (all 7 methods, seeds 0 1 2)
      python3 stage_a_vision.py --seeds 0 --methods relativistic
"""
import argparse
import json
import math
import os
import tarfile
import time
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (FP32, Clock, StoredBlock, compress_pairs, decay_blocks, enforce_budget,
                    flat, match_block, new_pairs, rehydrate_pairs, route, summarize)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz"
RESNET_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"

CFG = {
    # Tight cap: the trainable base (525,312 bytes) + 10 rank-8 blocks of 5 classes (19,968 bytes each).
    # LoRA + router therefore hits the wall at task 11.
    "budget_bytes": 725_000,
    "tasks": 20,
    # 25-step stream: the 20 tasks in order, with 5 earlier tasks coming back (indices into the 20 tasks).
    "stream": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 10, 11, 12, 4, 13, 14, 15, 7, 16, 17, 0, 18, 10, 19],
    "epochs": 5,
    "batch": 128,
    "lr": 1e-3,
    "hidden": 256,
    "rank": 8,
    "lam": 0.18,
    "eps": 0.1,
    "scale": 16.0,          # cosine head temperature
    "ewc_lambda": 5000.0,
    "ewc_samples": 500,
    "grow_units": 64,       # hidden units added per task by capped dynamic growth
    "ema": 0.9,
    # v = uncertainty of the closest stored block on the new data (normalized entropy, before new
    # class rows are added). With c = mean + 3 std, familiar data sits near 0.9c, so the growth
    # threshold is 1.0c.
    "grow_at": 1.0,
    "cap": 0.99,
    "image_bytes": 32 * 32 * 3 + 1,   # one raw CIFAR image + its label, for the replay buffer
}


# ---------------- data ----------------

def download(url, path):
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print("downloading", url)
    tmp = path + ".part"
    headers = {"User-Agent": "python-urllib"}
    have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    if have:
        headers["Range"] = f"bytes={have}-"      # resume a stopped download
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req) as r:
        mode = "ab" if have and r.status == 206 else "wb"
        with open(tmp, mode) as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
    os.replace(tmp, path)


class BasicBlock(nn.Module):
    def __init__(self, inp, out, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(inp, out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out)
        self.conv2 = nn.Conv2d(out, out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out)
        self.downsample = None
        if stride != 1 or inp != out:
            self.downsample = nn.Sequential(nn.Conv2d(inp, out, 1, stride, bias=False), nn.BatchNorm2d(out))

    def forward(self, x):
        idt = x if self.downsample is None else self.downsample(x)
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.relu(y + idt)


class ResNet18(nn.Module):
    """Same layer names as torchvision, so the official ImageNet weights load directly."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(3, 2, 1)

        def layer(i, o, s):
            return nn.Sequential(BasicBlock(i, o, s), BasicBlock(o, o, 1))

        self.layer1 = layer(64, 64, 1)
        self.layer2 = layer(64, 128, 2)
        self.layer3 = layer(128, 256, 2)
        self.layer4 = layer(256, 512, 2)
        self.fc = nn.Linear(512, 1000)

    def features(self, x):
        x = self.maxpool(F.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return x.mean((2, 3))


def read_cifar_bin(tf, name):
    raw = tf.extractfile("cifar-100-binary/" + name).read()
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3074)
    labels = torch.from_numpy(arr[:, 1].astype(np.int64))
    images = torch.from_numpy(arr[:, 2:].copy()).view(-1, 3, 32, 32)
    return images, labels


def get_features():
    cache = os.path.join(DATA, "cifar100_resnet18_features.pt")
    if os.path.exists(cache):
        return torch.load(cache, weights_only=True)
    tar_path = os.path.join(DATA, "cifar-100-binary.tar.gz")
    w_path = os.path.join(DATA, "resnet18-f37072fd.pth")
    download(CIFAR_URL, tar_path)
    download(RESNET_URL, w_path)
    with tarfile.open(tar_path) as tf:
        tr_img, tr_y = read_cifar_bin(tf, "train.bin")
        te_img, te_y = read_cifar_bin(tf, "test.bin")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net = ResNet18()
    net.load_state_dict(torch.load(w_path, map_location="cpu", weights_only=True))
    net.eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def run(images):
        out = []
        for i in range(0, len(images), 250):
            x = images[i:i + 250].float() / 255.0
            x = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
            x = ((x - mean) / std).to(device)
            with torch.no_grad():
                out.append(net.features(x).float().cpu())
            if i % 10000 == 0:
                print("  features", i, "/", len(images))
        return torch.cat(out)

    print("computing frozen ResNet-18 features (one time)")
    feats = {"train_x": run(tr_img), "train_y": tr_y, "test_x": run(te_img), "test_y": te_y}
    torch.save(feats, cache)
    return feats


# ---------------- helpers ----------------

def cos_logits(h, W, scale):
    return scale * F.normalize(h, dim=1) @ F.normalize(W, dim=1).T


def batches(n, bs, epochs, gen):
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, bs):
            yield perm[i:i + bs]


def lookup(labels):
    lut = torch.full((100,), -1, dtype=torch.long)
    for i, c in enumerate(labels):
        lut[c] = i
    return lut


def class_protos(X, Y, classes):
    Xn = F.normalize(X, dim=1)
    return torch.stack([Xn[Y == c].mean(0) for c in classes])


# ---------------- methods with one shared head ----------------

class SharedHead:
    """Base layer + one cosine head over every class seen so far."""

    def __init__(self, cfg, gen):
        H = cfg["hidden"]
        self.cfg = cfg
        self.gen = gen
        self.W = (torch.randn(H, 512, generator=gen) / math.sqrt(512)).requires_grad_()
        self.b = torch.zeros(H, requires_grad=True)
        self.head = torch.zeros(100, H, requires_grad=True)   # a row is filled when its class appears
        self.seen = []
        self.log = []

    def hidden(self, x):
        return F.relu(x @ self.W.T + self.b)

    def logits(self, x):
        return cos_logits(self.hidden(x), self.head[self.seen], self.cfg["scale"])

    def params(self):
        return [self.W, self.b, self.head]

    def fixed_bytes(self):
        return FP32 * sum(p.numel() for p in self.params())

    def bytes_used(self):
        return self.fixed_bytes()

    def add_classes(self, X, Y, classes):
        new = [c for c in classes if c not in self.seen]    # a returning task keeps its rows
        with torch.no_grad():
            h = F.normalize(self.hidden(X), dim=1)
            for c in new:
                self.head[c] = h[Y == c].mean(0)
        self.seen += new

    def loss(self, x, y):
        return F.cross_entropy(self.logits(x), lookup(self.seen)[y])

    def extra_loss(self):
        return 0.0

    def train_task(self, X, Y, replay=None):
        opt = torch.optim.Adam([p for p in self.params() if p.requires_grad], lr=self.cfg["lr"])
        for idx in batches(len(X), self.cfg["batch"], self.cfg["epochs"], self.gen):
            x, y = X[idx], Y[idx]
            if replay is not None:
                rx, ry = replay(len(idx))
                if rx is not None:
                    x = torch.cat([x, rx])
                    y = torch.cat([y, ry])
            loss = self.loss(x, y) + self.extra_loss()
            opt.zero_grad()
            loss.backward()
            opt.step()

    def learn_task(self, t, X, Y, classes, Xte, Yte):
        self.add_classes(X, Y, classes)
        self.train_task(X, Y)

    def predict(self, X):
        with torch.no_grad():
            return torch.tensor(self.seen)[self.logits(X).argmax(1)]


class FineTune(SharedHead):
    pass


class EWC(SharedHead):
    """Online EWC: one running Fisher diagonal and one anchor, both float32."""

    def __init__(self, cfg, gen):
        super().__init__(cfg, gen)
        self.fisher = None
        self.anchor = None

    def bytes_used(self):
        return 3 * self.fixed_bytes()    # weights + Fisher + anchor

    def extra_loss(self):
        if self.fisher is None:
            return 0.0
        total = 0.0
        for p, f, a in zip(self.params(), self.fisher, self.anchor):
            total = total + (f * (p - a) ** 2).sum()
        return 0.5 * self.cfg["ewc_lambda"] * total

    def learn_task(self, t, X, Y, classes, Xte, Yte):
        super().learn_task(t, X, Y, classes, Xte, Yte)
        params = self.params()
        fis = [torch.zeros_like(p) for p in params]
        idx = torch.randperm(len(X), generator=self.gen)[: self.cfg["ewc_samples"]]
        for i in idx:
            loss = self.loss(X[i:i + 1], Y[i:i + 1])
            grads = torch.autograd.grad(loss, params)
            for f, g in zip(fis, grads):
                f += g.detach() ** 2
        fis = [f / len(idx) for f in fis]
        self.fisher = fis if self.fisher is None else [a + b for a, b in zip(self.fisher, fis)]
        self.anchor = [p.detach().clone() for p in params]


class Replay(SharedHead):
    """Experience replay. The buffer is sized in bytes as raw CIFAR images (3,073 bytes each);
    for speed it holds their frozen features, which are the same images seen through the backbone."""

    def __init__(self, cfg, gen):
        super().__init__(cfg, gen)
        self.cap = (cfg["budget_bytes"] - self.fixed_bytes()) // cfg["image_bytes"]
        self.buf_x = torch.zeros(0, 512)
        self.buf_y = torch.zeros(0, dtype=torch.long)

    def bytes_used(self):
        return self.fixed_bytes() + len(self.buf_y) * self.cfg["image_bytes"]

    def sample(self, n):
        if len(self.buf_y) == 0:
            return None, None
        idx = torch.randint(len(self.buf_y), (n,), generator=self.gen)
        return self.buf_x[idx], self.buf_y[idx]

    def learn_task(self, t, X, Y, classes, Xte, Yte):
        self.add_classes(X, Y, classes)
        self.train_task(X, Y, replay=self.sample)
        quota = self.cap // len(self.seen)        # equal share per class
        xs, ys = [], []
        for c in self.seen:
            if c in classes:
                pool_x = X[Y == c]
                pool_x = pool_x[torch.randperm(len(pool_x), generator=self.gen)]
            else:
                pool_x = self.buf_x[self.buf_y == c]
            xs.append(pool_x[:quota])
            ys.append(torch.full((len(pool_x[:quota]),), c, dtype=torch.long))
        self.buf_x = torch.cat(xs)
        self.buf_y = torch.cat(ys)


class CappedGrowth:
    """Adds `grow_units` hidden units per task (old units frozen), until the budget is full."""

    def __init__(self, cfg, gen):
        self.cfg = cfg
        self.gen = gen
        H = cfg["hidden"]
        self.Ws = [(torch.randn(H, 512, generator=gen) / math.sqrt(512)).requires_grad_()]
        self.bs = [torch.zeros(H, requires_grad=True)]
        self.heads = [torch.zeros(100, H, requires_grad=True)]
        self.seen = []
        self.log = []

    def hidden(self, x):
        return torch.cat([F.relu(x @ W.T + b) for W, b in zip(self.Ws, self.bs)], 1)

    def head(self):
        return torch.cat(self.heads, 1)

    def logits(self, x):
        return cos_logits(self.hidden(x), self.head()[self.seen], self.cfg["scale"])

    def bytes_used(self):
        return FP32 * sum(p.numel() for p in self.Ws + self.bs + self.heads)

    def learn_task(self, t, X, Y, classes, Xte, Yte):
        k = self.cfg["grow_units"]
        unit_bytes = FP32 * (512 + 1 + 100)
        grew = False
        if t > 0 and self.bytes_used() + k * unit_bytes <= self.cfg["budget_bytes"]:
            for p in self.Ws + self.bs:
                p.requires_grad_(False)
            self.Ws.append((torch.randn(k, 512, generator=self.gen) / math.sqrt(512)).requires_grad_())
            self.bs.append(torch.zeros(k, requires_grad=True))
            self.heads.append(torch.zeros(100, k, requires_grad=True))
            grew = True
        new = [c for c in classes if c not in self.seen]
        with torch.no_grad():
            h = F.normalize(self.hidden(X), dim=1)
            for c in new:
                row = h[Y == c].mean(0)
                start = 0
                for hd in self.heads:
                    hd[c] = row[start:start + hd.shape[1]]
                    start += hd.shape[1]
        self.seen += new
        params = [p for p in self.Ws + self.bs if p.requires_grad] + self.heads
        opt = torch.optim.Adam(params, lr=self.cfg["lr"])
        lut = lookup(self.seen)
        for idx in batches(len(X), self.cfg["batch"], self.cfg["epochs"], self.gen):
            loss = F.cross_entropy(self.logits(X[idx]), lut[Y[idx]])
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.log.append({"task": t, "grew": grew, "hidden": sum(W.shape[0] for W in self.Ws)})

    def predict(self, X):
        with torch.no_grad():
            return torch.tensor(self.seen)[self.logits(X).argmax(1)]


# ---------------- methods with energy blocks and a router ----------------

class RouterModel:
    """Base layer + stored low-rank blocks. Each block holds: delta on the base layer (B @ A),
    head rows for its classes, and one signature per class (mean frozen feature) for routing."""

    def __init__(self, cfg, gen):
        H = cfg["hidden"]
        self.cfg = cfg
        self.gen = gen
        self.W = (torch.randn(H, 512, generator=gen) / math.sqrt(512)).requires_grad_()
        self.b = torch.zeros(H, requires_grad=True)
        self.blocks = []
        self.log = []

    def hidden(self, x, pairs=None):
        W = self.W
        if pairs is not None:
            B, A = pairs[0]
            W = W + B.float() @ A.float()
        return F.relu(x @ W.T + self.b)

    def fixed_bytes(self):
        return FP32 * (self.W.numel() + self.b.numel())

    def bytes_used(self):
        return self.fixed_bytes() + sum(b.nbytes() for b in self.blocks)

    def new_rows(self, X, Y, classes, pairs):
        with torch.no_grad():
            h = F.normalize(self.hidden(X, pairs), dim=1)
            return torch.stack([h[Y == c].mean(0) for c in classes])

    def block_loss(self, x, y, pairs, head, lut):
        return F.cross_entropy(cos_logits(self.hidden(x, pairs), head, self.cfg["scale"]), lut[y])

    def oracle_acc(self, pairs, head, labels, Xte, Yte):
        """Accuracy on the block's own classes when it is given the right block (tests compression)."""
        mask = lookup(labels)[Yte] >= 0
        with torch.no_grad():
            lg = cos_logits(self.hidden(Xte[mask], pairs), head.float(), self.cfg["scale"])
            pred = torch.tensor(labels)[lg.argmax(1)]
        return (pred == Yte[mask]).float().mean().item()

    def store(self, pairs, head, protos, labels, Xte, Yte):
        before = self.oracle_acc(pairs, head, labels, Xte, Yte)
        blk = StoredBlock(compress_pairs(pairs, self.cfg["rank"]), protos.half(), labels, head.detach().half())
        after = self.oracle_acc(rehydrate_pairs(blk.pairs, 0, "cpu", self.gen, False), blk.extra, labels, Xte, Yte)
        return blk, {"acc_before_compress": round(before, 4), "acc_after_rehydrate": round(after, 4)}

    def predict(self, X):
        with torch.no_grad():
            owner = route(self.blocks, X)
            out = torch.zeros(len(X), dtype=torch.long)
            for k in owner.unique().tolist():
                m = owner == k
                blk = self.blocks[k]
                pairs = rehydrate_pairs(blk.pairs, 0, "cpu", self.gen, False)
                lg = cos_logits(self.hidden(X[m], pairs), blk.extra.float(), self.cfg["scale"])
                out[m] = torch.tensor(blk.labels)[lg.argmax(1)]
            return out


class LoRARouter(RouterModel):
    """Ablation baseline: one new block per task, same rank and routing. Base trained on task 1
    then frozen. No time dilation, no v/c growth trigger, no decay. Oldest block evicted if over budget."""

    def learn_task(self, t, X, Y, classes, Xte, Yte):
        cfg = self.cfg
        pairs = new_pairs([(cfg["hidden"], 512)], cfg["rank"], "cpu", self.gen)
        head = self.new_rows(X, Y, classes, pairs).requires_grad_()
        labels = list(classes)
        lut = lookup(labels)
        params = flat(pairs) + [head] + ([self.W, self.b] if t == 0 else [])
        opt = torch.optim.Adam(params, lr=cfg["lr"])
        for idx in batches(len(X), cfg["batch"], cfg["epochs"], self.gen):
            loss = self.block_loss(X[idx], Y[idx], pairs, head, lut)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if t == 0:
            self.W.requires_grad_(False)
            self.b.requires_grad_(False)
        blk, fid = self.store(pairs, head, class_protos(X, Y, classes), labels, Xte, Yte)
        self.blocks.append(blk)
        ev = enforce_budget(self.blocks, self.fixed_bytes(), cfg["budget_bytes"], "oldest")
        self.log.append({"task": t, "blocks": len(self.blocks), "fidelity": fid, "events": ev})


class Relativistic(RouterModel):
    """The full system: E = mc^2 budget, time dilation, v/c growth, rehydration, rank-shrinking decay.
    Main model: base frozen after task 1, so stored blocks keep matching the base they were trained on.
    v = uncertainty of the closest stored block on the incoming batch, measured before any new
    class rows are added: normalized entropy of its predictions over its own classes (0..1)."""

    frozen_base = True

    def __init__(self, cfg, gen):
        super().__init__(cfg, gen)
        self.clock = Clock(cfg["ema"], cfg["grow_at"], cfg["cap"])

    def uncertainty(self, x, pairs, head):
        with torch.no_grad():
            p = cos_logits(self.hidden(x, pairs), head.float(), self.cfg["scale"]).softmax(1)
            ent = -(p * p.clamp_min(1e-12).log()).sum(1).mean().item()
        return ent / math.log(head.shape[0])

    def learn_task(self, t, X, Y, classes, Xte, Yte):
        cfg = self.cfg
        lr = cfg["lr"]
        entry = {"task": t, "classes": list(classes)}

        if not self.blocks and self.clock.c is None:
            # warmup: base + first block at full speed; the block's own uncertainty sets c
            pairs = new_pairs([(cfg["hidden"], 512)], cfg["rank"], "cpu", self.gen)
            head = self.new_rows(X, Y, classes, pairs).requires_grad_()
            labels = list(classes)
            lut = lookup(labels)
            opt = torch.optim.Adam(flat(pairs) + [head, self.W, self.b], lr=lr)
            for idx in batches(len(X), cfg["batch"], cfg["epochs"], self.gen):
                loss = self.block_loss(X[idx], Y[idx], pairs, head, lut)
                opt.zero_grad()
                loss.backward()
                opt.step()
            # c = mean + 3 std of the finished block's uncertainty on its own data
            warm = [self.uncertainty(X[idx], pairs, head) for idx in batches(len(X), cfg["batch"], 1, self.gen)]
            warm = warm + warm    # calibrate() keeps the second half; here every value is settled
            entry["c"] = round(self.clock.calibrate(warm), 4)
            if self.frozen_base:
                self.W.requires_grad_(False)
                self.b.requires_grad_(False)
            blk, entry["fidelity"] = self.store(pairs, head, class_protos(X, Y, classes), labels, Xte, Yte)
            self.blocks.append(blk)
            entry["event"] = "warmup"
            entry["blocks"] = [{"labels": b.labels, "rank": b.rank, "energy": round(b.energy, 3)} for b in self.blocks]
            entry["bytes"] = self.bytes_used()
            self.log.append(entry)
            return

        # 1. one task of time passes: unused energy decays, ranks shrink, weak blocks are purged
        self.blocks, entry["decay"] = decay_blocks(self.blocks, cfg["lam"], cfg["eps"], cfg["rank"])

        steps = list(batches(len(X), cfg["batch"], cfg["epochs"], self.gen))

        # 2. find the closest energy block; keep a frozen copy to measure surprise against
        matched, snap = None, None
        if self.blocks:
            matched, score = match_block(self.blocks, X[steps[0]])
            entry["match_score"] = round(score, 4)
            mb = self.blocks[matched]
            snap = (rehydrate_pairs(mb.pairs, 0, "cpu", self.gen, False), mb.extra.float())
        entry["matched_block"] = matched

        def fresh_block():
            p = new_pairs([(cfg["hidden"], 512)], cfg["rank"], "cpu", self.gen)
            return p, self.new_rows(X, Y, classes, p).requires_grad_(), list(classes), class_protos(X, Y, classes)

        if matched is not None:
            # rehydrate E -> m; classes the block already holds keep their rows (returning task)
            pairs = rehydrate_pairs(mb.pairs, cfg["rank"], "cpu", self.gen, True)
            add = [c for c in classes if c not in mb.labels]
            head = mb.extra.float()
            protos = mb.protos.float()
            if add:
                head = torch.cat([head, self.new_rows(X, Y, add, pairs)])
                protos = torch.cat([protos, class_protos(X, Y, add)])
            head = head.clone().requires_grad_()
            labels = mb.labels + add
            entry["returning_classes_in_block"] = len(classes) - len(add)
        else:
            pairs, head, labels, protos = fresh_block()
        grown = matched is None

        def make_opt():
            groups = [{"params": flat(pairs) + [head], "lr": lr}]
            if not self.frozen_base:
                groups.append({"params": [self.W, self.b], "lr": lr})
            return torch.optim.Adam(groups)

        opt = make_opt()
        lut = lookup(labels)
        self.clock.reset()
        ratios, gammas = [], []

        # 3. train under time dilation
        for idx in steps:
            if snap is not None:
                self.clock.update(self.uncertainty(X[idx], *snap))
                ratios.append(self.clock.ratio())
            if not grown and self.clock.should_grow():
                # new distribution: leave the old block untouched, add new mass from the budget
                grown = True
                self.blocks[matched].touch()
                entry["grew_at_step"] = len(ratios)
                pairs, head, labels, protos = fresh_block()
                lut = lookup(labels)
                opt = make_opt()
            loss = self.block_loss(X[idx], Y[idx], pairs, head, lut)
            g = self.clock.gamma() if snap is not None else 1.0
            gammas.append(g)
            opt.param_groups[0]["lr"] = lr if grown else lr * g    # matched block: dilated
            if not self.frozen_base:
                opt.param_groups[1]["lr"] = lr * g                 # base: dilated
            opt.zero_grad()
            loss.backward()
            opt.step()

        # 4. compress back to energy (m -> E)
        blk, entry["fidelity"] = self.store(pairs, head, protos, labels, Xte, Yte)
        if grown:
            self.blocks.append(blk)
            entry["event"] = "grew"
        else:
            self.blocks[matched] = blk
            entry["event"] = "rehydrated"
        entry["v_over_c_first"] = round(ratios[0], 4) if ratios else None
        entry["v_over_c_max"] = round(max(ratios), 4) if ratios else None
        entry["gamma_min"] = round(min(gammas), 4)
        entry["evicted"] = enforce_budget(self.blocks, self.fixed_bytes(), cfg["budget_bytes"], "lowest_energy")
        entry["blocks"] = [{"labels": b.labels, "rank": b.rank, "energy": round(b.energy, 3)} for b in self.blocks]
        entry["bytes"] = self.bytes_used()
        self.log.append(entry)


class RelativisticTrainableBase(Relativistic):
    """Ablation: base keeps learning after task 1 with learning rate x gamma."""

    frozen_base = False


METHODS = {
    "finetune": FineTune,
    "ewc": EWC,
    "replay": Replay,
    "growth": CappedGrowth,
    "lora_router": LoRARouter,
    "relativistic": Relativistic,
    "relativistic_trainable_base": RelativisticTrainableBase,
}


# ---------------- experiment ----------------

def run_one(name, seed, feats, cfg):
    """Runs the stream (20 tasks + returning tasks). After every step: accuracy on each distinct task
    seen so far, class-incremental (prediction over all seen classes, no task label)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    order = torch.randperm(100, generator=torch.Generator().manual_seed(seed)).tolist()
    T = cfg["tasks"]
    per = 100 // T
    tasks = [order[i * per:(i + 1) * per] for i in range(T)]
    stream = [k for k in cfg["stream"] if k < T]
    trX, trY, teX, teY = feats["train_x"], feats["train_y"], feats["test_x"], feats["test_y"]
    model = METHODS[name](cfg, gen)
    R = []          # R[step][task] = accuracy, None if the task has not appeared yet
    first_seen = {}
    peak = 0
    start = time.time()
    for step, k in enumerate(stream):
        classes = tasks[k]
        first_seen.setdefault(k, step)
        m = torch.isin(trY, torch.tensor(classes))
        seen = torch.tensor([c for j in first_seen for c in tasks[j]])
        mte = torch.isin(teY, seen)
        model.learn_task(step, trX[m], trY[m], classes, teX[mte], teY[mte])
        peak = max(peak, model.bytes_used())
        row = [None] * T
        for j in first_seen:
            mj = torch.isin(teY, torch.tensor(tasks[j]))
            row[j] = (model.predict(teX[mj]) == teY[mj]).float().mean().item()
        R.append(row)
    final = R[-1]
    done = [j for j in range(T) if final[j] is not None]
    avg_acc = sum(final[j] for j in done) / len(done)
    forgetting = sum(max(R[s][j] for s in range(first_seen[j], len(R))) - final[j] for j in done) / len(done)
    return {
        "method": name, "seed": seed, "avg_acc": avg_acc, "forgetting": forgetting,
        "final_bytes": model.bytes_used(), "peak_bytes": peak, "budget_bytes": cfg["budget_bytes"],
        "within_budget": peak <= cfg["budget_bytes"], "seconds": round(time.time() - start, 1),
        "stream": stream, "tasks": tasks, "acc_matrix": R, "log": model.log,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--tasks", type=int, default=CFG["tasks"])
    ap.add_argument("--epochs", type=int, default=CFG["epochs"])
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    cfg = dict(CFG, tasks=args.tasks, epochs=args.epochs)
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    feats = get_features()
    os.makedirs(RESULTS, exist_ok=True)
    rows = []
    for seed in args.seeds:
        for name in args.methods:
            res = run_one(name, seed, feats, cfg)
            rows.append(res)
            print(f"seed {seed}  {name:26s} avg acc {res['avg_acc']*100:5.1f}%  forgetting {res['forgetting']*100:5.1f}%  "
                  f"peak bytes {res['peak_bytes']:>9,}  within budget {res['within_budget']}  ({res['seconds']}s)")
            with open(os.path.join(RESULTS, f"stage_a{args.tag}_seed{seed}_{name}.json"), "w") as f:
                json.dump({"config": cfg, **res}, f, indent=1)
    print("\nSummary (mean ± std over seeds)")
    for name in args.methods:
        r = [x for x in rows if x["method"] == name]
        a = summarize([x["avg_acc"] * 100 for x in r])
        fg = summarize([x["forgetting"] * 100 for x in r])
        pb = max(x["peak_bytes"] for x in r)
        print(f"  {name:26s} avg acc {a[0]:5.1f} ± {a[1]:4.1f}%   forgetting {fg[0]:5.1f} ± {fg[1]:4.1f}%   "
              f"peak bytes {pb:>9,} / {cfg['budget_bytes']:,}")


if __name__ == "__main__":
    main()
