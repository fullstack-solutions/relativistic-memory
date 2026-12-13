"""Shared parts of the relativistic memory model, used by Stage A (vision) and Stage B (LLM).

Words used in this code:
  mass (m)      = the model's weights. Energy blocks are rehydrated into mass when needed.
  energy (E)    = an old block stored small: low-rank SVD factors in float16, plus its signature.
  v             = surprise: EMA of the cross-entropy loss, divided by ln(number of choices).
  c             = speed limit: mean + 3 * std of v during the first task (warmup).
  gamma         = time dilation sqrt(1 - (v/c)^2), with v capped at 0.99c. Scales learning rates.
  E(t)          = E0 * exp(-lambda * t). t counts tasks since the block was last used.
"""
import math

import torch
import torch.nn.functional as F

FP32 = 4
FP16 = 2


class Clock:
    """Holds v and c, and turns them into gamma and the grow signal."""

    def __init__(self, ema=0.9, grow_at=0.85, cap=0.99):
        self.ema = ema
        self.grow_at = grow_at
        self.cap = cap
        self.c = None
        self.v = None

    def calibrate(self, warmup_values):
        # Uses only the second half of warmup: the first steps reflect the untrained model and
        # would inflate c.
        settled = warmup_values[len(warmup_values) // 2:]
        n = len(settled)
        mean = sum(settled) / n
        var = sum((x - mean) ** 2 for x in settled) / n
        self.c = mean + 3.0 * math.sqrt(var)
        return self.c

    def reset(self):
        self.v = None

    def update(self, value):
        if self.v is None:
            self.v = value
        else:
            self.v = self.ema * self.v + (1.0 - self.ema) * value

    def ratio(self):
        return self.v / self.c

    def gamma(self):
        r = min(self.ratio(), self.cap)
        return math.sqrt(1.0 - r * r)

    def should_grow(self):
        return self.ratio() >= self.grow_at


# ---------- low-rank blocks: a list of (B, A) pairs, delta W = B @ A ----------

def new_pairs(shapes, rank, device, gen):
    """LoRA-style start: B is zero, A is small random. shapes = [(out, in), ...]."""
    pairs = []
    for out_f, in_f in shapes:
        B = torch.zeros(out_f, rank)
        A = torch.randn(rank, in_f, generator=gen) / math.sqrt(in_f)
        pairs.append((B.to(device).requires_grad_(), A.to(device).requires_grad_()))
    return pairs


def compress_pairs(pairs, rank):
    """Mass -> energy: SVD of each B @ A, keep `rank` singular directions, store float16 on CPU."""
    out = []
    for B, A in pairs:
        W = (B.detach().float() @ A.detach().float()).cpu()
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        sq = S[:rank].sqrt()
        out.append(((U[:, :rank] * sq).half(), (sq[:, None] * Vh[:rank]).half()))
    return out


def truncate_pairs(pairs, rank):
    """Drop the weakest singular directions. Columns are already in SVD order, strongest first."""
    return [(B[:, :rank].clone(), A[:rank].clone()) for B, A in pairs]


def rehydrate_pairs(pairs, rank0, device, gen, trainable):
    """Energy -> mass: float16 factors back to float32. Pads back up to rank0 with fresh
    directions (B zero, so the output is unchanged) when the block is going to be trained."""
    out = []
    for B, A in pairs:
        B = B.float()
        A = A.float()
        r = B.shape[1]
        if trainable and r < rank0:
            B = torch.cat([B, torch.zeros(B.shape[0], rank0 - r)], 1)
            A = torch.cat([A, torch.randn(rank0 - r, A.shape[1], generator=gen) / math.sqrt(A.shape[1])], 0)
        B = B.to(device)
        A = A.to(device)
        if trainable:
            B.requires_grad_()
            A.requires_grad_()
        out.append((B, A))
    return out


def pairs_numel(pairs):
    return sum(B.numel() + A.numel() for B, A in pairs)


def flat(pairs):
    out = []
    for B, A in pairs:
        out.append(B)
        out.append(A)
    return out


class StoredBlock:
    """One energy block. labels = the classes (Stage A) or domains (Stage B) it holds.
    protos = one signature vector per label, used for routing. extra = head rows (Stage A)."""

    def __init__(self, pairs, protos, labels, extra=None):
        self.pairs = pairs
        self.protos = protos
        self.labels = list(labels)
        self.extra = extra
        self.age = 0
        self.energy = 1.0
        self.rank = pairs[0][0].shape[1]

    def nbytes(self):
        n = pairs_numel(self.pairs) * FP16 + self.protos.numel() * FP16
        if self.extra is not None:
            n += self.extra.numel() * FP16
        return n

    def touch(self):
        """Triggered or reused: time resets, energy is full again."""
        self.age = 0
        self.energy = 1.0


def decay_blocks(blocks, lam, eps, rank0):
    """One task of time passes. Returns (kept blocks, events)."""
    kept = []
    events = []
    for i, b in enumerate(blocks):
        b.age += 1
        b.energy = math.exp(-lam * b.age)
        if b.energy < eps:
            events.append({"block": i, "event": "purged", "labels": b.labels, "energy": round(b.energy, 4)})
            continue
        r = max(1, math.ceil(rank0 * b.energy - 1e-9))
        if r < b.rank:
            b.pairs = truncate_pairs(b.pairs, r)
            events.append({"block": i, "event": "rank", "from": b.rank, "to": r, "energy": round(b.energy, 4)})
            b.rank = r
        kept.append(b)
    return kept, events


def enforce_budget(blocks, fixed_bytes, budget, policy):
    """Remove blocks until the total fits. policy: 'lowest_energy' or 'oldest'."""
    events = []
    while blocks and fixed_bytes + sum(b.nbytes() for b in blocks) > budget:
        if policy == "oldest":
            i = 0
        else:
            i = min(range(len(blocks)), key=lambda k: blocks[k].energy)
        events.append({"event": "evicted", "labels": blocks[i].labels, "energy": round(blocks[i].energy, 4)})
        blocks.pop(i)
    return events


def route(blocks, feats):
    """Pick a block for each row of feats: the block owning the closest signature (cosine)."""
    protos = torch.cat([b.protos.float() for b in blocks])
    owner = torch.cat([torch.full((len(b.protos),), i, dtype=torch.long) for i, b in enumerate(blocks)])
    sim = F.normalize(feats.float(), dim=1) @ F.normalize(protos, dim=1).T
    return owner[sim.argmax(1).cpu()]


def match_block(blocks, feats):
    """For a batch of new data: the block whose signatures it is closest to, and that score."""
    best, best_score = None, -2.0
    f = F.normalize(feats.float(), dim=1)
    for i, b in enumerate(blocks):
        score = (f @ F.normalize(b.protos.float(), dim=1).T).max(1).values.mean().item()
        if score > best_score:
            best, best_score = i, score
    return best, best_score


def summarize(values):
    n = len(values)
    mean = sum(values) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in values) / n) if n > 1 else 0.0
    return mean, std
