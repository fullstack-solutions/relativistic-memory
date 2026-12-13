# Relativistic memory (E = mc²) — continual learning test

Idea: old knowledge becomes compact "energy" (low-rank float16 SVD blocks) instead of being overwritten.
New data is trained under "time dilation" γ = √(1 − (v/c)²). Very surprising data (v ≥ 0.85c; Stage A now 1.0c) gets new mass
(a new block) from a fixed memory budget E_total. Old blocks are rehydrated (E → m) when new data matches them,
and unused blocks decay, E(t) = E₀·e^(−λt), shrinking rank until purged.

## Files
- `common.py` — clock (v, c, γ, grow signal), energy blocks (compress / rehydrate / decay / purge), router.
- `stage_a_vision.py` — Stage A: Split CIFAR-100 (20 tasks of 5 classes), class-incremental, 3 seeds.
  Stream of 25 steps: the 20 tasks plus 5 returning tasks (1, 4, 7, 0, 10 come back at steps 11, 15, 19, 22, 24).
- `stage_b_llm.py` — Stage B: SmolLM-135M, 8 text domains in sequence, 3 seeds.
- `results/` — one JSON per seed and method (accuracy/perplexity matrix + full mechanism log).

## Settings agreed with the user
| | Stage A | Stage B |
|---|---|---|
| Frozen part | ResNet-18, ImageNet weights | SmolLM-135M |
| Trainable base | layer 512→256 (ReLU) | shared LoRA rank 16 on q, v of all 30 layers |
| Energy block | rank-8 delta on base layer + head rows + class signatures | rank-8 LoRA on q, v + domain signature |
| Budget E_total | 725,000 bytes = base + 10 rank-8 blocks, so LoRA + router hits the wall at step 11 | 3 × shared LoRA float32 = 11,059,200 bytes |
| Decay | λ = 0.18 per task, purge below ε = 0.1·E₀ | same |
| v | EMA (0.9) of the closest stored block's uncertainty on the new batch (normalized entropy, before new class rows are added) | EMA (0.9) of LM loss / ln(vocab) |
| c | A: mean + 3·std of the finished first block's uncertainty on its own data. B: mean + 3·std of v over the second half of task 1 | |
| Growth | A: v ≥ 1.0c (at 0.85c familiar data also grew). B: v ≥ 0.85c | |
| Cap | v ≤ 0.99c → γ ≥ 0.14 | same |
| Matched block | fine-tuned, learning rate × γ | same |
| Base | A: frozen after task 1 (main); ablation: learning rate × γ. B: learning rate × γ (ablation: frozen) | |

## Choices filled in by Claude (change if wanted)
- Stage B budget: the user's 500k-parameter budget was for Stage A. For Stage B it is 3 × shared LoRA so EWC fits.
- Cosine head (scale 16) for all Stage A methods; new class rows start at the class mean.
- Signatures: Stage A = mean frozen ResNet feature per class. Stage B = mean last hidden state of frozen SmolLM per domain.
  Routing at test time = nearest signature (cosine).
- Training: Stage A 5 epochs, batch 128, Adam 1e-3. Stage B 150 steps, batch 8 × 256 tokens, AdamW 3e-4.
- EWC λ = 5000 in both stages, **not tuned**. Capped growth adds 64 hidden units (A) / rank 8 (B) per task until full.
- Replay buffer: Stage A counts raw images (3,073 bytes each, ~446 images); Stage B counts raw UTF-8 text bytes.
- Class order (A) and domain order (B) are shuffled per seed.
- Stored blocks are counted in float16; the trainable base is counted in float32.

## Run
```
python3 stage_a_vision.py            # all 7 methods, seeds 0 1 2
python3 stage_b_llm.py               # all 7 methods, seeds 0 1 2
```
Stage A methods: finetune, ewc, replay, growth, lora_router, relativistic (frozen base), relativistic_trainable_base.
Stage B methods: finetune, ewc, replay, growth, lora_router, relativistic, relativistic_frozen_base.

## Final results 2026-12-13
Full tables: `results/stage_a_final_summary.txt`, `results/stage_b_final_summary.txt` (per-seed JSON files next to them).

Stage A (Split CIFAR-100, 25-step stream with 5 returning tasks, cap 725,000 bytes, 5 epochs, 3 seeds): accuracy, higher is better.
relativistic 37.0 ± 1.8% | trainable base 36.5 ± 2.7% | LoRA + router 32.0 ± 0.5% | fine-tune / growth / replay / EWC 4-5%.

Stage B (SmolLM-135M, 11-step stream with 3 returning domains, cap 8,300,200 bytes, 3 seeds): perplexity, lower is better.
replay 16.20 ± 0.03 | trainable base 17.00 ± 0.21 | relativistic 17.13 ± 0.23 | EWC 17.47 (over cap) | LoRA + router 17.91 ± 0.05 | growth 18.46 | fine-tune 18.48.

Stage B v = loss with closest stored block / frozen SmolLM loss (loss / ln(vocab) failed when the first domain was hard).
Under the caps EWC does not fit in either stage. Replay fits only 31 images in Stage A but 4.6 MB of text in Stage B.
