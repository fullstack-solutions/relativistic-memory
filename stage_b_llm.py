"""Stage B: LLM test.

SmolLM-135M (frozen) learns 8 text domains one after another:
code, medical, legal, math, news, finance, science, fiction.
Every method trains small LoRA weights on the attention q and v projections of all 30 layers.
"Base" here = one shared LoRA of rank 16 (the trainable base, like the 512->256 layer in Stage A).
Energy blocks = extra LoRA blocks of rank 8, stored as float16 SVD factors.
Measured: perplexity on every domain after each domain (retention), budget bytes, peak GPU memory.

The stream has 11 steps: the 8 domains plus 3 earlier domains that return.
All methods share the same memory cap in bytes (CFG["budget_bytes"]).
Long runs can pause and resume (--max-seconds).

Run:  python3 stage_b_llm.py                    (all 7 methods, seeds 0 1 2)
      python3 stage_b_llm.py --seeds 0 --methods relativistic
"""
import argparse
import json
import math
import os
import time

import pyarrow.parquet as pq
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import (FP32, Clock, StoredBlock, compress_pairs, decay_blocks, enforce_budget,
                    flat, match_block, new_pairs, pairs_numel, rehydrate_pairs, route, summarize)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")
MODEL_ID = "HuggingFaceTB/SmolLM-135M"

CFG = {
    "seq": 256,
    "batch": 8,
    "steps": 150,            # training steps per domain
    "lr": 3e-4,
    "shared_rank": 16,
    "rank": 8,
    "grow_rank": 8,          # rank added per domain by capped dynamic growth
    "lora_scale": 2.0,
    "lam": 0.18,
    "eps": 0.1,
    "ewc_lambda": 5000.0,
    "ewc_samples": 16,
    # Tight cap: shared LoRA (3,686,400 bytes) + 5 rank-8 blocks (922,752 bytes each).
    # LoRA + router therefore hits the wall at step 6 of 11.
    "budget_bytes": 8_300_200,
    # 11-step stream: the 8 domains, with 3 earlier domains coming back (indices into the domain order).
    "stream": [0, 1, 2, 3, 4, 5, 1, 6, 3, 7, 0],
    "v_steps": 10,           # steps on which v is measured (it is measured against a frozen snapshot)
    "train_chunks": 1200,
    "eval_chunks": 32,
    "proto_chunks": 128,
    "max_docs": 6000,
    "ema": 0.9,
    # v = loss with the closest stored block / loss of the frozen SmolLM on the same batch.
    # Same rule as Stage A: grow at v >= 1.0c.
    "grow_at": 1.0,
    "cap": 0.99,
}


def j(*parts):
    return "\n".join(p for p in parts if p)


def code_text(r):
    return j(r.get("instruction"), r.get("input"), r.get("output"))


def medical_text(r):
    ctx = r.get("context") or {}
    return j(r.get("question"), " ".join(ctx.get("contexts") or []), r.get("long_answer"))


def legal_text(r):
    return "\n".join(r.get("text") or [])


def math_text(r):
    return j(r.get("question"), r.get("answer"))


def news_text(r):
    return r.get("article") or ""


def finance_text(r):
    return j(r.get("context"), r.get("question"), r.get("answer"))


def science_text(r):
    return j(r.get("support"), r.get("question"), r.get("correct_answer"))


def fiction_text(r):
    return (r.get("story") or "").replace("<newline>", "\n")


DOMAINS = [
    ("code", "iamtarun/python_code_instructions_18k_alpaca", "data/train-00000-of-00001-8b6e212f3e1ece96.parquet", code_text),
    ("medical", "qiaojin/PubMedQA", "pqa_labeled/train-00000-of-00001.parquet", medical_text),
    ("legal", "coastalcph/lex_glue", "ecthr_a/validation-00000-of-00001.parquet", legal_text),
    ("math", "openai/gsm8k", "main/train-00000-of-00001.parquet", math_text),
    ("news", "abisee/cnn_dailymail", "3.0.0/validation-00000-of-00001.parquet", news_text),
    ("finance", "virattt/financial-qa-10K", "data/train-00000-of-00001.parquet", finance_text),
    ("science", "allenai/sciq", "data/train-00000-of-00001.parquet", science_text),
    ("fiction", "euclaise/writingprompts", "data/validation-00000-of-00001-137b93e1e979d138.parquet", fiction_text),
]


# ---------------- data ----------------

def pack(docs, tok, seq, max_chunks):
    ids, chunks, nbytes = [], [], []
    for d in docs:
        ids.extend(tok(d, add_special_tokens=False)["input_ids"])
        ids.append(tok.eos_token_id)
        while len(ids) >= seq and len(chunks) < max_chunks:
            chunks.append(ids[:seq])
            ids = ids[seq:]
        if len(chunks) >= max_chunks:
            break
    for c in chunks:
        nbytes.append(len(tok.decode(c).encode("utf-8")))
    return torch.tensor(chunks, dtype=torch.long), torch.tensor(nbytes, dtype=torch.long)


def prepare_data(tok, cfg):
    cache = os.path.join(DATA, f"llm_chunks_{cfg['seq']}.pt")
    if os.path.exists(cache):
        return torch.load(cache, weights_only=True)
    out = {}
    for name, repo, fname, fn in DOMAINS:
        path = hf_hub_download(repo, fname, repo_type="dataset")
        rows = pq.read_table(path).slice(0, cfg["max_docs"]).to_pylist()
        docs = [fn(r) for r in rows]
        docs = [d for d in docs if len(d) > 50]
        g = torch.Generator().manual_seed(1234)
        docs = [docs[i] for i in torch.randperm(len(docs), generator=g).tolist()]
        n_eval = max(20, len(docs) // 10)
        ev, _ = pack(docs[:n_eval], tok, cfg["seq"], cfg["eval_chunks"])
        tr, tr_bytes = pack(docs[n_eval:], tok, cfg["seq"], cfg["train_chunks"])
        print(f"  {name:8s} docs {len(docs):5d}  train chunks {len(tr):5d}  eval chunks {len(ev):3d}")
        out[name] = {"train": tr, "train_bytes": tr_bytes, "eval": ev}
    torch.save(out, cache)
    return out


# ---------------- LoRA plumbing ----------------

class LoRALinear(nn.Module):
    def __init__(self, base, scale):
        super().__init__()
        self.base = base
        self.scale = scale
        self.shared = []      # list of (B, A)
        self.block = None     # (B, A) or None
        self.on = True

    def forward(self, x):
        y = self.base(x)
        if not self.on:
            return y
        for B, A in self.shared:
            y = y + self.scale * ((x @ A.T) @ B.T)
        if self.block is not None:
            B, A = self.block
            y = y + self.scale * ((x @ A.T) @ B.T)
        return y


class Env:
    """Frozen model + tokenizer + data + signatures, shared by every method run."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(MODEL_ID)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.mods = []
        for layer in self.model.model.layers:
            at = layer.self_attn
            at.q_proj = LoRALinear(at.q_proj, cfg["lora_scale"])
            at.v_proj = LoRALinear(at.v_proj, cfg["lora_scale"])
            self.mods += [at.q_proj, at.v_proj]
        self.shapes = [(m.base.out_features, m.base.in_features) for m in self.mods]
        self.vocab = self.model.config.vocab_size
        self.data = prepare_data(self.tok, cfg)
        self.names = [d[0] for d in DOMAINS]
        self.sigs = self.signatures()
        self.base_ppl = {n: self.ppl(self.data[n]["eval"]) for n in self.names}
        self.reset()

    def reset(self):
        self.set_shared([])
        self.set_block(None)

    def set_shared(self, slices):
        for i, m in enumerate(self.mods):
            m.shared = [s[i] for s in slices]

    def set_block(self, pairs):
        for i, m in enumerate(self.mods):
            m.block = None if pairs is None else pairs[i]

    def set_on(self, on):
        for m in self.mods:
            m.on = on

    def loss(self, x):
        x = x.to(self.device)
        return self.model(input_ids=x, labels=x, use_cache=False).loss

    @torch.no_grad()
    def ppl(self, chunks):
        tot = 0.0
        for i in range(0, len(chunks), self.cfg["batch"]):
            x = chunks[i:i + self.cfg["batch"]]
            tot += self.loss(x).item() * len(x)
        return math.exp(tot / len(chunks))

    @torch.no_grad()
    def signature(self, chunks):
        """Mean last hidden state of the frozen model (adapters off). Used for routing only."""
        self.set_on(False)
        out = []
        for i in range(0, len(chunks), self.cfg["batch"]):
            x = chunks[i:i + self.cfg["batch"]].to(self.device)
            hs = self.model(input_ids=x, output_hidden_states=True, use_cache=False).hidden_states[-1]
            out.append(hs.mean(1).float().cpu())
        self.set_on(True)
        return torch.cat(out)

    def signatures(self):
        cache = os.path.join(DATA, f"llm_sigs_{self.cfg['seq']}.pt")
        if os.path.exists(cache):
            return torch.load(cache, weights_only=True)
        sigs = {}
        for n in self.names:
            sigs[n] = {"train": self.signature(self.data[n]["train"][: self.cfg["proto_chunks"]]),
                       "eval": self.signature(self.data[n]["eval"])}
        torch.save(sigs, cache)
        return sigs

    def mem(self):
        if self.device == "mps":
            return torch.mps.driver_allocated_memory()
        return 0


# ---------------- methods ----------------

class Method:
    """Shared LoRA (the trainable base) trained on each domain in turn."""

    def __getstate__(self):
        # saved for pause/resume without the frozen model and the random generator
        d = self.__dict__.copy()
        d["env"] = None
        d["gen"] = None
        return d

    def __init__(self, env, cfg, gen):
        self.env = env
        self.cfg = cfg
        self.gen = gen
        self.slices = [new_pairs(env.shapes, cfg["shared_rank"], env.device, gen)]
        self.budget = cfg["budget_bytes"]
        self.peak_mem = 0
        self.log = []
        env.reset()
        env.set_shared(self.slices)

    def fixed_bytes(self):
        return FP32 * sum(pairs_numel(s) for s in self.slices)

    def bytes_used(self):
        return self.fixed_bytes()

    def batch(self, name):
        tr = self.env.data[name]["train"]
        return tr[torch.randint(len(tr), (self.cfg["batch"],), generator=self.gen)]

    def extra_loss(self):
        return 0.0

    def replay(self):
        return None

    def train(self, name, params):
        opt = torch.optim.AdamW(params, lr=self.cfg["lr"], weight_decay=0.0)
        for _ in range(self.cfg["steps"]):
            loss = self.env.loss(self.batch(name))
            r = self.replay()
            if r is not None:
                loss = 0.5 * (loss + self.env.loss(r))
            loss = loss + self.extra_loss()
            opt.zero_grad()
            loss.backward()
            opt.step()
            self.peak_mem = max(self.peak_mem, self.env.mem())

    def learn(self, t, name):
        self.train(name, flat(self.slices[0]))

    def evaluate(self, name):
        return self.env.ppl(self.env.data[name]["eval"])


class FineTune(Method):
    pass


class EWC(Method):
    def __init__(self, env, cfg, gen):
        super().__init__(env, cfg, gen)
        self.fisher = None
        self.anchor = None

    def bytes_used(self):
        return 3 * self.fixed_bytes()

    def extra_loss(self):
        if self.fisher is None:
            return 0.0
        total = 0.0
        for p, f, a in zip(flat(self.slices[0]), self.fisher, self.anchor):
            total = total + (f * (p - a) ** 2).sum()
        return 0.5 * self.cfg["ewc_lambda"] * total

    def learn(self, t, name):
        super().learn(t, name)
        params = flat(self.slices[0])
        fis = [torch.zeros_like(p) for p in params]
        tr = self.env.data[name]["train"]
        idx = torch.randperm(len(tr), generator=self.gen)[: self.cfg["ewc_samples"]]
        for i in idx.tolist():
            grads = torch.autograd.grad(self.env.loss(tr[i:i + 1]), params)
            for f, g in zip(fis, grads):
                f += g.detach() ** 2
        fis = [f / len(idx) for f in fis]
        self.fisher = fis if self.fisher is None else [a + b for a, b in zip(self.fisher, fis)]
        self.anchor = [p.detach().clone() for p in params]


class Replay(Method):
    """Replay buffer of raw text chunks, counted by their UTF-8 bytes."""

    def __init__(self, env, cfg, gen):
        super().__init__(env, cfg, gen)
        self.room = self.budget - self.fixed_bytes()
        self.buf = {}       # domain -> list of chunk indices

    def buffer_bytes(self):
        return sum(int(self.env.data[n]["train_bytes"][i]) for n, ids in self.buf.items() for i in ids)

    def bytes_used(self):
        return self.fixed_bytes() + self.buffer_bytes()

    def replay(self):
        pool = [(n, i) for n, ids in self.buf.items() for i in ids]
        if not pool:
            return None
        pick = torch.randint(len(pool), (self.cfg["batch"],), generator=self.gen).tolist()
        return torch.stack([self.env.data[pool[k][0]]["train"][pool[k][1]] for k in pick])

    def learn(self, t, name):
        super().learn(t, name)
        tr_bytes = self.env.data[name]["train_bytes"]
        self.buf[name] = torch.randperm(len(tr_bytes), generator=self.gen).tolist()
        share = self.room // len(self.buf)          # equal bytes per domain
        for n in self.buf:
            kept, used = [], 0
            for i in self.buf[n]:
                b = int(self.env.data[n]["train_bytes"][i])
                if used + b > share:
                    break
                kept.append(i)
                used += b
            self.buf[n] = kept
        self.log.append({"domain": name, "buffer_chunks": {n: len(v) for n, v in self.buf.items()}})


class CappedGrowth(Method):
    """Adds a new rank-8 LoRA slice per domain (old slices frozen) until the budget is full."""

    def learn(self, t, name):
        grew = False
        if t > 0:
            add = pairs_numel(new_pairs(self.env.shapes, self.cfg["grow_rank"], "cpu", self.gen)) * FP32
            if self.fixed_bytes() + add <= self.budget:
                for p in flat(self.slices[-1]):
                    p.requires_grad_(False)
                self.slices.append(new_pairs(self.env.shapes, self.cfg["grow_rank"], self.env.device, self.gen))
                self.env.set_shared(self.slices)
                grew = True
        self.train(name, [p for s in self.slices for p in flat(s) if p.requires_grad])
        self.log.append({"domain": name, "grew": grew, "total_rank": sum(s[0][0].shape[1] for s in self.slices)})


class RouterMethod(Method):
    """Shared LoRA + stored energy blocks, routed by the frozen model's signature."""

    def __init__(self, env, cfg, gen):
        super().__init__(env, cfg, gen)
        self.blocks = []

    def bytes_used(self):
        return self.fixed_bytes() + sum(b.nbytes() for b in self.blocks)

    def proto(self, name):
        return self.env.sigs[name]["train"].mean(0, keepdim=True)

    def block_ppl(self, pairs, name):
        self.env.set_block(pairs)
        p = self.evaluate_plain(name)
        self.env.set_block(None)
        return p

    def evaluate_plain(self, name):
        return self.env.ppl(self.env.data[name]["eval"])

    def store(self, pairs, protos, labels, name):
        before = self.block_ppl(pairs, name)
        blk = StoredBlock(compress_pairs(pairs, self.cfg["rank"]), protos.half(), labels)
        after = self.block_ppl(rehydrate_pairs(blk.pairs, 0, self.env.device, self.gen, False), name)
        return blk, {"ppl_before_compress": round(before, 3), "ppl_after_rehydrate": round(after, 3)}

    def evaluate(self, name):
        ev = self.env.data[name]["eval"]
        owner = route(self.blocks, self.env.sigs[name]["eval"])
        tot = 0.0
        with torch.no_grad():
            for k in owner.unique().tolist():
                m = owner == k
                self.env.set_block(rehydrate_pairs(self.blocks[k].pairs, 0, self.env.device, self.gen, False))
                sub = ev[m]
                for i in range(0, len(sub), self.cfg["batch"]):
                    x = sub[i:i + self.cfg["batch"]]
                    tot += self.env.loss(x).item() * len(x)
        self.env.set_block(None)
        return math.exp(tot / len(ev))


class LoRARouter(RouterMethod):
    """Ablation baseline: one new block per domain; shared LoRA trained on domain 1 then frozen;
    no time dilation, no v/c growth, no decay; oldest block evicted if over budget."""

    def learn(self, t, name):
        pairs = new_pairs(self.env.shapes, self.cfg["rank"], self.env.device, self.gen)
        self.env.set_block(pairs)
        params = flat(pairs) + (flat(self.slices[0]) if t == 0 else [])
        self.train(name, params)
        self.env.set_block(None)
        if t == 0:
            for p in flat(self.slices[0]):
                p.requires_grad_(False)
        blk, fid = self.store(pairs, self.proto(name), [name], name)
        self.blocks.append(blk)
        ev = enforce_budget(self.blocks, self.fixed_bytes(), self.budget, "oldest")
        self.log.append({"domain": name, "blocks": len(self.blocks), "fidelity": fid, "events": ev})


class Relativistic(RouterMethod):
    """Same rules as Stage A. Main model: shared LoRA frozen after domain 1 (SmolLM itself is always frozen).
    v = loss with the closest stored block / loss of the frozen SmolLM, on the incoming batch, before updating."""

    frozen_base = True

    def __init__(self, env, cfg, gen):
        super().__init__(env, cfg, gen)
        self.clock = Clock(cfg["ema"], cfg["grow_at"], cfg["cap"])

    @torch.no_grad()
    def surprise(self, x, pairs):
        env = self.env
        env.set_on(False)
        frozen = env.loss(x).item()
        env.set_on(True)
        env.set_block(pairs)
        with_block = env.loss(x).item()
        return with_block / frozen

    def learn(self, t, name):
        cfg = self.cfg
        lr = cfg["lr"]
        env = self.env
        entry = {"domain": name}
        shared = flat(self.slices[0])

        if not self.blocks and self.clock.c is None:
            # warmup: shared LoRA + first block at full speed
            pairs = new_pairs(env.shapes, cfg["rank"], env.device, self.gen)
            env.set_block(pairs)
            opt = torch.optim.AdamW(flat(pairs) + shared, lr=lr, weight_decay=0.0)
            for _ in range(cfg["steps"]):
                loss = env.loss(self.batch(name))
                opt.zero_grad()
                loss.backward()
                opt.step()
                self.peak_mem = max(self.peak_mem, env.mem())
            # c = mean + 3 std of the finished block's v on its own domain
            warm = [self.surprise(self.batch(name), pairs) for _ in range(24)]
            env.set_block(None)
            entry["c"] = round(self.clock.calibrate(warm + warm), 5)
            if self.frozen_base:
                for p in shared:
                    p.requires_grad_(False)
            blk, entry["fidelity"] = self.store(pairs, self.proto(name), [name], name)
            self.blocks.append(blk)
            entry["event"] = "warmup"
            entry["blocks"] = [{"labels": b.labels, "rank": b.rank, "energy": round(b.energy, 3)} for b in self.blocks]
            entry["bytes"] = self.bytes_used()
            self.log.append(entry)
            return

        # 1. time passes
        self.blocks, entry["decay"] = decay_blocks(self.blocks, cfg["lam"], cfg["eps"], cfg["rank"])

        # 2. closest block + frozen snapshot to measure surprise against
        matched, snap = None, None
        if self.blocks:
            matched, score = match_block(self.blocks, env.sigs[name]["train"][: cfg["batch"]])
            entry["match_score"] = round(score, 4)
            mb = self.blocks[matched]
            snap = rehydrate_pairs(mb.pairs, 0, env.device, self.gen, False)
        entry["matched_block"] = matched

        if matched is not None:
            pairs = rehydrate_pairs(mb.pairs, cfg["rank"], env.device, self.gen, True)
            returning = name in mb.labels
            protos = mb.protos.float() if returning else torch.cat([mb.protos.float(), self.proto(name)])
            labels = mb.labels if returning else mb.labels + [name]
            entry["returning_domain_in_block"] = returning
        else:
            pairs = new_pairs(env.shapes, cfg["rank"], env.device, self.gen)
            protos = self.proto(name)
            labels = [name]
        grown = matched is None

        def make_opt():
            groups = [{"params": flat(pairs), "lr": lr}]
            if not self.frozen_base:
                groups.append({"params": shared, "lr": lr})
            return torch.optim.AdamW(groups, weight_decay=0.0)

        opt = make_opt()
        self.clock.reset()
        ratios, gammas = [], []

        # 3. train under time dilation
        for step in range(cfg["steps"]):
            x = self.batch(name)
            if snap is not None and step < cfg["v_steps"]:
                self.clock.update(self.surprise(x, snap))
                ratios.append(self.clock.ratio())
            if not grown and self.clock.should_grow():
                grown = True
                self.blocks[matched].touch()
                entry["grew_at_step"] = step + 1
                pairs = new_pairs(env.shapes, cfg["rank"], env.device, self.gen)
                protos = self.proto(name)
                labels = [name]
                opt = make_opt()
            env.set_block(pairs)
            loss = env.loss(x)
            g = self.clock.gamma() if snap is not None else 1.0
            gammas.append(g)
            opt.param_groups[0]["lr"] = lr if grown else lr * g
            if not self.frozen_base:
                opt.param_groups[1]["lr"] = lr * g
            opt.zero_grad()
            loss.backward()
            opt.step()
            self.peak_mem = max(self.peak_mem, env.mem())
        env.set_block(None)

        # 4. compress back to energy
        blk, entry["fidelity"] = self.store(pairs, protos, labels, name)
        if grown:
            self.blocks.append(blk)
            entry["event"] = "grew"
        else:
            self.blocks[matched] = blk
            entry["event"] = "rehydrated"
        entry["v_over_c_first"] = round(ratios[0], 4) if ratios else None
        entry["v_over_c_max"] = round(max(ratios), 4) if ratios else None
        entry["gamma_min"] = round(min(gammas), 4)
        entry["evicted"] = enforce_budget(self.blocks, self.fixed_bytes(), self.budget, "lowest_energy")
        entry["blocks"] = [{"labels": b.labels, "rank": b.rank, "energy": round(b.energy, 3)} for b in self.blocks]
        entry["bytes"] = self.bytes_used()
        self.log.append(entry)


class RelativisticTrainableBase(Relativistic):
    """Ablation: shared LoRA keeps learning after domain 1 with learning rate x gamma."""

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

def run_one(env, name, seed, cfg, domains, tag="", max_seconds=0):
    """Runs the stream (8 domains + returning domains). After every step: perplexity on each distinct
    domain seen so far; router methods pick a block per chunk (no domain label).
    With max_seconds > 0 the run pauses after a step once that time has passed (state saved to disk);
    the same command resumes it. Returns None while paused."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    order = [domains[i] for i in torch.randperm(len(domains), generator=torch.Generator().manual_seed(seed)).tolist()]
    stream = [order[k] for k in cfg["stream"] if k < len(order)]
    ckpt = os.path.join(RESULTS, f".pause_stage_b{tag}_seed{seed}_{name}.pt")
    if os.path.exists(ckpt):
        st = torch.load(ckpt, weights_only=False)
        method = st["method"]
        method.env = env
        gen.set_state(st["gen"])
        method.gen = gen
        torch.set_rng_state(st["rng"])
        R, first_seen, peak_bytes, done_steps, spent = st["R"], st["first_seen"], st["peak_bytes"], st["step"], st["seconds"]
        env.reset()
        env.set_shared(method.slices)
        print(f"    resuming {name} seed {seed} at step {done_steps + 1}")
    else:
        method = METHODS[name](env, cfg, gen)
        R, first_seen, peak_bytes, done_steps, spent = [], {}, 0, 0, 0.0
    start = time.time()
    for step in range(done_steps, len(stream)):
        dom = stream[step]
        first_seen.setdefault(dom, step)
        method.learn(step, dom)
        peak_bytes = max(peak_bytes, method.bytes_used())
        R.append({d: method.evaluate(d) for d in first_seen})
        print(f"    {name} seed {seed}: step {step+1}/{len(stream)} {dom:8s} {spent + time.time()-start:6.0f}s")
        if max_seconds and time.time() - start > max_seconds and step + 1 < len(stream):
            torch.save({"method": method, "gen": gen.get_state(), "rng": torch.get_rng_state(), "R": R,
                        "first_seen": first_seen, "peak_bytes": peak_bytes, "step": step + 1,
                        "seconds": spent + time.time() - start}, ckpt)
            env.reset()
            print(f"    paused {name} seed {seed} after step {step+1}; run the same command to continue")
            return None
    if os.path.exists(ckpt):
        os.remove(ckpt)
    spent += time.time() - start
    final = R[-1]
    avg = sum(final.values()) / len(final)
    increase = sum(final[d] - min(R[s][d] for s in range(first_seen[d], len(R))) for d in final) / len(final)
    env.reset()
    if env.device == "mps":
        torch.mps.empty_cache()
    return {
        "method": name, "seed": seed, "order": order, "stream": stream,
        "avg_ppl": avg, "ppl_increase": increase,
        "base_ppl": {d: env.base_ppl[d] for d in order},
        "final_bytes": method.bytes_used(), "peak_bytes": peak_bytes, "budget_bytes": method.budget,
        "within_budget": peak_bytes <= method.budget, "peak_gpu_mb": round(method.peak_mem / 2**20, 1),
        "seconds": round(spent, 1), "ppl_matrix": R, "log": method.log,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--steps", type=int, default=CFG["steps"])
    ap.add_argument("--domains", type=int, default=len(DOMAINS))
    ap.add_argument("--tag", default="")
    ap.add_argument("--max-seconds", type=float, default=0, help="pause after a step once this much time has passed")
    ap.add_argument("--summary", action="store_true", help="only print the table from saved results")
    args = ap.parse_args()
    cfg = dict(CFG, steps=args.steps)
    if args.summary:
        print_summary(args)
        return
    env = Env(cfg)
    domains = env.names[: args.domains]
    print("pretrained perplexity:", {d: round(env.base_ppl[d], 2) for d in domains})
    os.makedirs(RESULTS, exist_ok=True)
    rows = []
    for seed in args.seeds:
        for name in args.methods:
            res = run_one(env, name, seed, cfg, domains, args.tag, args.max_seconds)
            if res is None:
                return
            rows.append(res)
            print(f"seed {seed}  {name:26s} avg ppl {res['avg_ppl']:7.2f}  ppl increase {res['ppl_increase']:+6.2f}  "
                  f"peak bytes {res['peak_bytes']:>11,}  within budget {res['within_budget']}  "
                  f"GPU {res['peak_gpu_mb']} MB  ({res['seconds']}s)")
            with open(os.path.join(RESULTS, f"stage_b{args.tag}_seed{seed}_{name}.json"), "w") as f:
                json.dump({"config": cfg, **res}, f, indent=1)
    print_summary(args)


def print_summary(args):
    rows = []
    for seed in args.seeds:
        for name in args.methods:
            path = os.path.join(RESULTS, f"stage_b{args.tag}_seed{seed}_{name}.json")
            if os.path.exists(path):
                with open(path) as f:
                    rows.append(json.load(f))
    print("\nSummary (mean ± std over seeds; lower is better)")
    for name in args.methods:
        r = [x for x in rows if x["method"] == name]
        if not r:
            continue
        a = summarize([x["avg_ppl"] for x in r])
        fg = summarize([x["ppl_increase"] for x in r])
        print(f"  {name:28s} seeds {len(r)}  avg ppl {a[0]:7.2f} ± {a[1]:5.2f}   ppl increase {fg[0]:+6.2f} ± {fg[1]:5.2f}   "
              f"peak bytes {max(x['peak_bytes'] for x in r):>11,} / {r[0]['budget_bytes']:,}   "
              f"GPU {max(x['peak_gpu_mb'] for x in r)} MB")


if __name__ == "__main__":
    main()
