# Relativistic Memory: Energy-Based Low-Rank Storage with Time Dilation for Continual Learning under a Fixed Memory Cap

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25192467.svg)](https://doi.org/10.5281/zenodo.25192467) · [Paper (PDF)](paper/main.pdf)

A continual-learning method where old knowledge is not overwritten but stored as compact "energy":

- **Mass (m)**: the model's active weights.
- **Energy (E)**: an old low-rank block, stored small (float16 SVD factors plus a signature used for routing).
- **Surprise (v)** and **speed limit (c)**: v measures how unfamiliar new data is to the closest stored block.
  c = mean + 3·std of v measured on the finished first block.
- **Growth**: when v ≥ c the data is new, and a fresh block is allocated from a fixed memory cap E_total.
  Otherwise the closest block is **rehydrated** (E → m), fine-tuned, and compressed back (m → E).
- **Time dilation**: the matched block's learning rate is scaled by γ = √(1 − (v/c)²), with v capped at 0.99c.
- **Decay**: unused blocks lose energy, E(t) = E₀·e^(−λt), with λ = 0.18 per step. Their rank shrinks as energy
  drops, and they are purged below ε = 0.1·E₀. Reusing a block resets its energy.
- If the cap is still exceeded, the block with the lowest energy is evicted.

The method is compared with six others under the **same memory cap in bytes**, on two benchmarks:

| | Stage A: vision | Stage B: language model |
|---|---|---|
| Data | Split CIFAR-100: 20 tasks of 5 classes | 8 text domains: code, medical, legal, math, news, finance, science, fiction |
| Stream | 25 steps: 20 tasks + 5 returning tasks | 11 steps: 8 domains + 3 returning domains |
| Frozen model | ResNet-18 (ImageNet weights) | SmolLM-135M |
| Trainable base | linear layer 512 → 256 (ReLU) | shared LoRA, rank 16, on q and v of all 30 layers |
| Energy block | rank-8 delta on the base layer + head rows + one signature per class | rank-8 LoRA on q and v + one signature per domain |
| Memory cap | 725,000 bytes | 8,300,200 bytes |
| Metric | class-incremental accuracy (no task label at test time) | perplexity on every domain seen so far |

## Results (3 seeds, mean ± std)

**Stage A** (higher accuracy is better)

| Method | Avg accuracy | Forgetting | Peak bytes / cap |
|---|---|---|---|
| relativistic (frozen base) | **37.0 ± 1.8%** | **31.9 ± 1.8%** | 724,992 / 725,000 |
| relativistic_trainable_base | 36.5 ± 2.7% | 32.7 ± 2.5% | 724,992 / 725,000 |
| lora_router | 32.0 ± 0.5% | 39.2 ± 0.6% | 724,992 / 725,000 |
| finetune | 4.7 ± 0.3% | 87.5 ± 0.5% | 627,712 / 725,000 |
| growth | 4.7 ± 0.3% | 87.5 ± 0.5% | 627,712 / 725,000 |
| replay | 4.6 ± 0.2% | 88.3 ± 0.4% | 719,902 / 725,000 |
| ewc | 4.2 ± 0.5% | 84.8 ± 0.2% | 1,883,136 / 725,000 (over the cap) |

**Stage B** (lower perplexity is better)

| Method | Avg perplexity | Perplexity increase (forgetting) | Peak bytes / cap |
|---|---|---|---|
| replay | **16.20 ± 0.03** | **+0.30 ± 0.03** | 8,297,688 / 8,300,200 |
| relativistic_trainable_base | 17.00 ± 0.21 | +1.12 ± 0.19 | 8,187,264 / 8,300,200 |
| relativistic (frozen base) | 17.13 ± 0.23 | +1.17 ± 0.21 | 8,187,264 / 8,300,200 |
| ewc | 17.47 ± 0.08 | +1.46 ± 0.04 | 11,059,200 / 8,300,200 (over the cap) |
| lora_router | 17.91 ± 0.05 | +1.95 ± 0.02 | 8,300,160 / 8,300,200 |
| growth | 18.46 ± 0.34 | +2.54 ± 0.30 | 7,372,800 / 8,300,200 |
| finetune | 18.48 ± 0.30 | +2.79 ± 0.28 | 3,686,400 / 8,300,200 |

What the results show:
- The relativistic model beats LoRA + router, its closest comparison (same blocks and routing, no relativistic
  rules), on every seed in both stages.
- Replay is best in Stage B. Under the byte cap it can store about 4.6 MB of raw text to rehearse, but only
  31 images in Stage A.
- Unlike replay, which in Stage B stores about 4.6 MB of raw text and peaks at 9,427 MB of GPU memory,
  the relativistic model keeps no raw data (only low-rank blocks and one mean-feature signature per class
  or domain) and peaks at 6,315–7,363 MB across seeds. This matters where past data cannot be stored
  (privacy or retention limits) or is high-dimensional: under the same byte cap, replay fits only 31 images
  in Stage A.
- EWC needs 3× the base size (weights + Fisher + anchor), so it does not fit either cap. Its numbers are not
  a fair comparison.
- Growth cannot add any units under the Stage A cap, so there it equals fine-tune.

## Setup

Tested with Python 3.15.2 on a Mac with Apple silicon (MPS GPU, 36 GB memory). Stage B runs on CPU if no
MPS is available, but much more slowly.

```
pip install torch==2.15.0 transformers==5.22.1 huggingface_hub==2.4.0 pyarrow==26.0.1 numpy==2.5.4
```

torchvision and the `datasets` library are **not** needed: ResNet-18 is defined in `stage_a_vision.py`, and
the text data is read straight from parquet files.

### Data (downloaded automatically on first run)

| Stage | Source | Cached as |
|---|---|---|
| A | CIFAR-100 binary version (~161 MB) from cs.toronto.edu | `data/cifar-100-binary.tar.gz` |
| A | ResNet-18 ImageNet weights from download.pytorch.org | `data/resnet18-f37072fd.pth` |
| A | Frozen ResNet-18 features of all 60,000 images (computed once) | `data/cifar100_resnet18_features.pt` |
| B | `HuggingFaceTB/SmolLM-135M` and 8 parquet files from Hugging Face (no login needed) | Hugging Face cache |
| B | Tokenized 256-token chunks and frozen-model signatures | `data/llm_chunks_256.pt`, `data/llm_sigs_256.pt` |

Stage B datasets: `iamtarun/python_code_instructions_18k_alpaca`, `qiaojin/PubMedQA` (pqa_labeled),
`coastalcph/lex_glue` (ecthr_a), `openai/gsm8k`, `abisee/cnn_dailymail`, `virattt/financial-qa-10K`,
`allenai/sciq`, `euclaise/writingprompts`. Each domain gives 1,200 training chunks and 32 held-out eval chunks.

The CIFAR download resumes if it is interrupted. `data/` is not in Git; delete it to force a fresh download.

## Reproduce the results

### Stage A (about 1 minute after the one-time download and feature extraction)

```
python3 stage_a_vision.py --tag _final | tee results/stage_a_final_summary.txt
```

This runs all 7 methods × seeds 0, 1, 2 for 5 epochs per step, then prints the summary table. Stage A trains
on CPU (on top of the cached features), and its results are deterministic.

### Stage B (about 3.5 hours)

In one go:

```
python3 stage_b_llm.py --tag _final
```

Or in parts, which is useful when a session cannot stay open that long. `--max-seconds` pauses a run after the
current stream step once that much time has passed. Running the same command again resumes it exactly where it
stopped (tested: identical results to an unpaused run). Results are saved after each method and seed.

```
python3 stage_b_llm.py --tag _final --seeds 0 --methods replay --max-seconds 420   # repeat until it reports a result
```

Print the table from the saved results:

```
python3 stage_b_llm.py --summary --tag _final | tee results/stage_b_final_summary.txt
```

Time per method and seed is about 8–9 minutes. Replay takes about 15 minutes because each step also trains on
a replay batch. Peak GPU memory is about 5–9 GB.

Stage B runs on the GPU. On the same machine, reruns gave identical numbers. Other hardware or library
versions may give small differences.

### Command options

| Option | Stage A | Stage B |
|---|---|---|
| `--seeds 0 1 2` | seeds to run | seeds to run |
| `--methods ...` | subset of methods | subset of methods |
| `--epochs N` | epochs per step (default 5) | – |
| `--tasks N` | number of tasks (default 20) | – |
| `--steps N` | – | training steps per domain (default 150) |
| `--domains N` | – | use only the first N domains |
| `--tag NAME` | added to the result file names | added to the result file names |
| `--max-seconds S` | – | pause after a step once S seconds have passed |
| `--summary` | – | print the table from saved results only |

Method names: `finetune`, `ewc`, `replay`, `growth`, `lora_router`, `relativistic`, `relativistic_trainable_base`.

Quick check that everything works (seconds to a few minutes):

```
python3 stage_a_vision.py --seeds 0 --epochs 1 --tag _check
python3 stage_b_llm.py --seeds 0 --steps 2 --domains 3 --tag _check
```

## Output files

`results/stage_{a,b}{tag}_seed{seed}_{method}.json`, one per method and seed:

| Key | Meaning |
|---|---|
| `avg_acc` / `avg_ppl` | final average over all distinct tasks or domains |
| `forgetting` / `ppl_increase` | best value seen after first learning a task or domain, minus the final value, averaged |
| `acc_matrix` / `ppl_matrix` | result on every task or domain after every stream step |
| `peak_bytes`, `budget_bytes`, `within_budget` | memory used against the cap |
| `peak_gpu_mb` | Stage B: peak GPU memory |
| `log` | per-step mechanism log (see below) |
| `config` | every setting used |

For the relativistic models, `log` records each step: `event` (warmup, grew or rehydrated), `matched_block`,
`v_over_c_first` / `v_over_c_max`, `gamma_min`, `decay` (rank cuts and purges), `evicted`, the block list with
rank and energy, and `fidelity`. Fidelity is the block's accuracy or perplexity before compression and after
rehydration.

## Code layout

| File | Contents |
|---|---|
| `common.py` | `Clock` (v, c, γ, growth signal); low-rank blocks: create, compress (SVD → float16), truncate, rehydrate; `StoredBlock`; decay, purge and eviction; routing by nearest signature |
| `stage_a_vision.py` | data, frozen ResNet-18, the 7 methods, the experiment loop (`CFG` holds all settings) |
| `stage_b_llm.py` | data, LoRA wrapper around SmolLM-135M, the 7 methods, the experiment loop with pause/resume (`CFG` holds all settings) |

## Reusing the code

- **Change the cap, stream or decay:** edit `CFG` at the top of each stage file. Examples: `budget_bytes`,
  `stream` (a list of task or domain indices; repeated indices are returning tasks), `lam`, `eps`, `rank`,
  `grow_at`.
- **Add a method to Stage A:** write a class with `learn_task(t, X, Y, classes, Xte, Yte)`, `predict(X)`,
  `bytes_used()` and a `log` list, then add it to `METHODS`. `X` holds frozen 512-number features; `Xte`/`Yte`
  are test data for logging only.
- **Add a method to Stage B:** subclass `Method` and implement `learn(t, domain)`. Override `evaluate(domain)`
  and `bytes_used()` if needed. Then add it to `METHODS`.
- **Use the relativistic memory elsewhere:** `common.py` has no dependency on either benchmark. A block is a list
  of `(B, A)` pairs, one per adapted weight matrix, with ΔW = B @ A. `Relativistic.learn_task` (Stage A) and
  `Relativistic.learn` (Stage B) show the full cycle: decay → match → measure v → grow or rehydrate → train
  with γ → compress.

## Rules and choices worth knowing

Each of these was measured before it was adopted:

- **c** is taken from the finished first block on its own data. Measuring it during training gave values too
  high for new data to reach.
- **Growth at v ≥ 1.0c**, not 0.85c. With c = mean + 3·std, familiar data sits near 0.9c, so 0.85c also grew
  new blocks for returning data.
- **v in Stage A** is the closest block's prediction uncertainty: normalized entropy over its own classes,
  measured before new classes are added.
- **v in Stage B** is the loss with the closest block divided by the frozen SmolLM's loss on the same batch.
  Loss divided by ln(vocab) failed when the first domain was a hard one, because it measured domain difficulty
  rather than novelty.
- **Base frozen after the first step** in the main relativistic model. The ablation keeps training it with
  learning rate × γ.
- Settings that were not tuned: EWC λ = 5000 in both stages. Training is Adam 1e-3, batch 128, 5 epochs
  (Stage A) and AdamW 3e-4, batch 8 × 256 tokens, 150 steps per domain (Stage B). Capped growth adds 64 hidden
  units (Stage A) or rank 8 (Stage B) per step until the cap is full.
- Byte accounting: the trainable base and active weights count as float32, stored blocks as float16.
  The replay buffer counts raw data: 3,073 bytes per CIFAR image, and the UTF-8 bytes of each text chunk.
- Class order (Stage A) and domain order (Stage B) are shuffled per seed.

## Citation

```bibtex
@misc{azeem2026relativistic,
  author    = {Azeem, Ibraheem},
  title     = {Relativistic Memory: Energy-Based Low-Rank Storage with Time Dilation for Continual Learning under a Fixed Memory Cap},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25192467},
  url       = {https://doi.org/10.5281/zenodo.25192467},
  howpublished = {\url{https://github.com/fullstack-solutions/relativistic-memory}}
}
```
