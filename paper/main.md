# Relativistic Memory: Energy-Based Low-Rank Storage with Time Dilation for Continual Learning under a Fixed Memory Cap

**Ibraheem Azeem**  
Oslo, Norway  
ibrahim.malik4u@gmail.com

## Abstract

We study continual learning when every method must fit the same fixed memory cap in bytes. We propose *relativistic memory*, which borrows the vocabulary of special relativity as an organizing analogy. Active weights are *mass*. Past knowledge is stored as *energy*: rank-8 low-rank blocks kept as float16 SVD factors, each with a signature for routing. A surprise signal $v$, measured against the closest stored block before any update, is compared with a calibrated limit $c$. New data ($v \ge c$) receives a fresh block from the cap. Familiar data rehydrates the closest block, which is fine-tuned with learning rate scaled by $\gamma=\sqrt{1-(v/c)^2}$. Unused blocks decay as $E(t)=E_0 e^{-\lambda t}$, losing rank until they are purged. We compare against fine-tuning, online EWC, experience replay, capped dynamic growth, and a LoRA-plus-router baseline that shares our blocks and routing but none of the relativistic rules, on Split CIFAR-100 (25-step stream with returning tasks, 725 KB cap) and on SmolLM-135M over eight text domains (11-step stream, 8.3 MB cap). Across three seeds, relativistic memory reaches 37.0 ± 1.8% class-incremental accuracy against 32.0 ± 0.5% for LoRA plus router, and 17.13 ± 0.23 average perplexity against 17.91 ± 0.05, beating it on every seed. Experience replay remains best in the language-model setting (16.20 ± 0.03), where the cap admits about 4.6 MB of raw text. Relativistic memory stores no raw data.

## 1 Introduction

Neural networks trained on a sequence of tasks tend to lose earlier skills when they learn new ones (catastrophic forgetting) [McCloskey & Cohen 1989; Kirkpatrick et al. 2017]. Practical systems also face a second constraint: a fixed memory budget for whatever is kept besides the frozen pretrained model. Under such a budget, approaches that store raw past data [Rolnick et al. 2019; Chaudhry et al. 2019], add parameters per task [Rusu et al. 2016; Yoon et al. 2018], or keep per-parameter importance estimates [Kirkpatrick et al. 2017; Schwarz et al. 2018] must all compete for the same bytes.

We ask whether a single rule can decide, for each new piece of data, whether to (i) reuse and refine stored knowledge, (ii) allocate new capacity, or (iii) let old knowledge fade, while never exceeding a hard cap. Our method, *relativistic memory*, frames these decisions with the terms of special relativity. The physics is an analogy, not a derivation. No quantity in the method is a physical energy, and $E=mc^2$ is never evaluated numerically. The analogy supplies three concrete mechanisms:

- **Mass and energy.** Active weights (mass) are compressed into small stored blocks (energy) and rehydrated when needed.
- **A speed limit.** A surprise value $v$ is compared with a calibrated limit $c$. Crossing it triggers growth, and below it the Lorentz-style factor $\gamma$ slows updates.
- **Decay over time.** Unused energy decays exponentially. This shrinks block rank and eventually frees memory.

**Contributions.**
1. A continual-learning method combining low-rank energy blocks, a surprise-versus-limit growth rule, time-dilated fine-tuning, and rank-shrinking decay, all under an explicit byte cap.
2. A byte-level comparison protocol in which every method (including replay buffers and EWC statistics) is charged against the same cap.
3. Experiments on a vision benchmark and a small language model, both with returning tasks. Results include per-step mechanism logs showing when blocks grow, rehydrate, decay, and are evicted.
4. An open, reproducible implementation with all results and figures.

## 2 Related Work

**Regularization and replay under memory and privacy limits.** EWC [Kirkpatrick et al. 2017] protects parameters in proportion to a Fisher information estimate, and online EWC keeps one running Fisher and one anchor [Schwarz et al. 2018]. Synaptic intelligence [Zenke et al. 2017] accumulates a similar importance measure during training. All of these store statistics as large as the trainable weights; under our caps, EWC needs three copies and exceeds both budgets. Experience replay [Rolnick et al. 2019], exemplar memories [Rebuffi et al. 2017] and tiny episodic memories [Chaudhry et al. 2019] rehearse stored examples. They are strong when raw data may be kept, but they spend the budget on raw inputs and are ruled out where data cannot be retained. Generative replay [Shin et al. 2017] avoids raw data but adds a generator that must itself be learned and stored. Relativistic memory keeps neither importance statistics nor examples: only compressed low-rank blocks and one mean-feature signature per class or domain, all charged against the same byte cap.

**Low-rank adapters and dynamic rank.** LoRA [Hu et al. 2021] learns low-rank updates $\Delta W=BA$ on a frozen model. In continual learning, adapters or prompts are often kept per task and selected by key matching [Wang et al. 2022], or trained in orthogonal subspaces [Wang et al. 2023]; architectural methods grow capacity per task [Rusu et al. 2016; Yoon et al. 2018]. Several methods choose rank during training. AdaLoRA [Zhang et al. 2023] reallocates rank by importance within one fine-tuning run. CoDyRA [Lu et al. 2026] trains each continual LoRA update with sparsity-promoting rank minimization on per-component importance weights. PEARL [Bhat et al. 2026] sets the rank of each task's LoRA component from the task's proximity to reference task weights in parameter space. FLAME [Han et al. 2026] keeps a fixed-capacity mixture of experts by compressing accumulated expert knowledge into low-rank memory subspaces. On the theory side, Marchetta et al. [2026] derive an exact dynamical description of LoRA forgetting in a solvable two-task teacher–student model. In these methods, rank or capacity is set by a training objective or by task similarity, at training time. Our method differs in three ways, all under a hard byte cap. (i) Whether new data gets a new block is decided by a *calibrated novelty threshold*, $v \ge c$ with $c=\mu_v+3\sigma_v$ measured on the finished first block, rather than by task boundaries. (ii) Rank shrinks with *time since last use*, through $E(t)=E_0e^{-\lambda t}$ and $r(t)=\max(1,\lceil r_0 E(t)/E_0\rceil)$, rather than with an importance score. (iii) A reused block is *rehydrated*: cast back to float32 and padded to full rank before fine-tuning, so decayed capacity can be regained.

**Physics-inspired and multi-timescale updates.** Energy-based networks [Hopfield 1982] use a physical energy as an objective, and fast-weight models [Hinton & Plaut 1987; Ba et al. 2016] combine weights that change at different speeds. Models of synaptic consolidation [Benna & Fusi 2016] and their use in continual learning [Kaplanis et al. 2018] let memories move across several timescales. Nested Learning [Behrouz et al. 2025] represents a model as nested, multi-level optimization problems and proposes a continuum memory system that generalizes long- and short-term memory, with levels updated at different frequencies. Relativistic memory uses physics only as an analogy: no physical energy is optimized. Its update speed is not a fixed schedule. The time-dilation factor $\gamma=\sqrt{1-(v/c)^2}$ (with $v$ clamped at $0.99c$) is set at each stream step by the measured novelty $v$, and slows learning on a reused block as $v$ approaches $c$. Its decay $E(t)=E_0e^{-\lambda t}$ acts on the *rank* of stored blocks, not on weight magnitudes, and ends in removal, which frees bytes for new blocks.

## 3 Method

### 3.1 Energy blocks

A block adapts a set of weight matrices $W_j$ through low-rank deltas $\Delta W_j = B_j A_j$, with $B_j\in\mathbb{R}^{d_{out}\times r}$ and $A_j\in\mathbb{R}^{r\times d_{in}}$, and $r_0=8$. It also holds one signature vector per label (class or domain), and in the vision setting the classifier rows of its classes.

- **Compression** (mass → energy) computes the SVD $\Delta W_j = U\Sigma V^\top$ and stores $B'_j = U_r\Sigma_r^{1/2}$ and $A'_j = \Sigma_r^{1/2}V_r^\top$ in float16.
- **Rehydration** (energy → mass) casts the stored rank-$r$ factors back to float32. When the block is to be trained, rank lost to decay is padded back to $r_0$ with fresh directions that leave the output unchanged:

$$B_j = \big[\,B'_j \;\; \mathbf{0}_{d_{out}\times(r_0-r)}\big],\qquad A_j = \begin{bmatrix} A'_j \\ R/\sqrt{d_{in}}\end{bmatrix},\quad R_{ik}\sim\mathcal{N}(0,1).$$

- **Routing** sends each input to the block that owns the signature with the highest cosine similarity.

### 3.2 Surprise $v$ and the limit $c$

When new data arrives, the closest stored block (by signature) is found and frozen as a snapshot. Surprise is measured against that snapshot on the incoming batch, before any update, and smoothed with an exponential moving average, $v_t = \alpha v_{t-1} + (1-\alpha)\hat v_t$ with $\alpha = 0.9$, where $\hat v_t$ is the batch value defined below.

In the vision setting, $v$ is the normalized prediction entropy of the snapshot over its own $K$ classes:

$$v = \frac{1}{\ln K}\,\mathbb{E}_x\Big[-\sum_{k} p_k(x)\ln p_k(x)\Big].$$

In the language setting, $v$ is the loss with the snapshot divided by the frozen model's loss on the same batch, which cancels differences in domain difficulty:

$$v = \mathcal{L}_{block}(x)\,/\,\mathcal{L}_{frozen}(x).$$

The limit $c$ is calibrated once, on the finished first block evaluated on its own training data: $c = \mu_v + 3\sigma_v$, where $\mu_v$ and $\sigma_v$ are the mean and standard deviation of the batch values $\hat v$.

### 3.3 Growth and time dilation

Data is treated as new when $v \ge 1.0\,c$: the snapshot is left untouched and its energy is refreshed, and a fresh block (new mass) is allocated. Otherwise the closest block is rehydrated and fine-tuned with its learning rate scaled by

$$\gamma = \sqrt{1-\big(\min(v,\,0.99c)/c\big)^2},$$

so that data near the limit changes stored knowledge slowly ($\gamma \ge 0.14$). In the main model, the shared base is frozen after the first step. An ablation instead trains it with learning rate $\gamma\eta$.

### 3.4 Decay, purge and the cap

Every step, each stored block ages by one and its energy becomes

$$E(t) = E_0\,e^{-\lambda t}, \qquad r(t)=\max\big(1,\lceil r_0\,E(t)/E_0\rceil\big),$$

with $\lambda = 0.18$. Its weakest singular directions are truncated to rank $r(t)$, and it is purged when $E(t) < \varepsilon E_0$ with $\varepsilon = 0.1$. Reuse resets $t$ to 0. After each step, if the trainable base plus all stored blocks exceed the cap $E_{total}$, the block with the lowest energy is evicted.

**Algorithm 1: One stream step of relativistic memory**
1. Age all stored blocks; shrink rank; purge if $E<\varepsilon E_0$.
2. $b \leftarrow$ block with the closest signature; snapshot $b$.
3. $v \leftarrow$ EMA of surprise against the snapshot.
4. If $v \ge c$: refresh $E(b)$; create a fresh block $b'$; train $b'$ at rate $\eta$.
5. Else: rehydrate $b$; train it at rate $\gamma\eta$.
6. Compress the trained block to float16 SVD factors.
7. Evict lowest-energy blocks while bytes $> E_{total}$.

## 4 Experimental Setup

### 4.1 Stage A: Split CIFAR-100

CIFAR-100 [Krizhevsky 2009] is split into 20 tasks of 5 classes, in a class order shuffled per seed. The stream has 25 steps: the 20 tasks plus five earlier tasks that return, at steps 11, 15, 19, 22 and 24. Images are resized to 224×224 and passed once through a frozen ImageNet ResNet-18 [He et al. 2016], giving 512-dimensional features. Every method has a trainable base layer $h=\mathrm{ReLU}(Wx+b)$ with $W\in\mathbb{R}^{256\times512}$, and a cosine classifier (scale 16) whose new rows start at the class mean. Training uses Adam ($10^{-3}$), batch 128, and 5 epochs per step. Evaluation is class-incremental [van de Ven & Tolias 2019]: a prediction is made among all classes seen so far.

The cap is $E_{total}$ = 725,000 bytes: the float32 base (525,312 bytes) plus ten 5-class blocks (19,968 bytes each). A block holds the rank-8 delta on $W$, five classifier rows and five signatures, all in float16.

### 4.2 Stage B: SmolLM-135M on eight text domains

The frozen model is SmolLM-135M [Ben Allal et al. 2024]. The domains are code (Python instructions, from the Hugging Face dataset `iamtarun/python_code_instructions_18k_alpaca`), medical (PubMedQA [Jin et al. 2019]), legal (ECtHR from LexGLUE [Chalkidis et al. 2022]), math (GSM8K [Cobbe et al. 2021]), news (CNN/DailyMail [Hermann et al. 2015]), finance (10-K question answering, `virattt/financial-qa-10K`), science (SciQ [Welbl et al. 2017]) and fiction (WritingPrompts [Fan et al. 2018]). Each domain gives 1,200 training chunks and 32 held-out evaluation chunks of 256 tokens. The stream has 11 steps (the 8 domains in a seed-shuffled order, with three returning at steps 7, 9 and 11).

All methods train LoRA weights (scale 2) on the query and value projections of all 30 layers. The trainable base is a shared rank-16 LoRA (3,686,400 bytes in float32). An energy block is a rank-8 LoRA plus a 576-dimensional signature (922,752 bytes in float16). The cap is $E_{total}$ = 8,300,200 bytes, which is the shared LoRA plus five blocks. Training uses AdamW ($3\times10^{-4}$), batch 8, and 150 steps per stream step. Surprise is measured on the first 10 steps of each stream step. Signatures are mean last-layer hidden states of the frozen model. Metrics are perplexity on every domain seen so far.

### 4.3 Baselines and accounting

All methods are charged in bytes against the same cap: trainable weights in float32, stored blocks in float16, and replay buffers at their raw size (3,073 bytes per CIFAR image, UTF-8 bytes per text chunk).

- **Fine-tune** trains the base and head (Stage A) or the shared LoRA (Stage B) sequentially.
- **EWC** is online EWC with a single anchor and λ = 5000 (not tuned); it needs three copies of the trainable weights.
- **Replay** fills the remaining bytes with raw data, class-balanced (Stage A) or byte-balanced per domain (Stage B), and concatenates one replay batch per step.
- **Growth** adds 64 hidden units (Stage A) or a rank-8 LoRA slice (Stage B) per step, freezing old ones, until the cap is full.
- **LoRA + router** adds one block per step, trains the base only on step 1, routes by the nearest signature, and evicts its oldest block when over the cap.

All experiments use seeds 0, 1 and 2 on a single Apple-silicon machine. Stage A trains on CPU over cached features, and Stage B uses the MPS GPU.

## 5 Results

**Table 1. Stage A, Split CIFAR-100 (mean ± std over 3 seeds; cap 725,000 bytes).** Accuracy is the final class-incremental average over 20 tasks. Forgetting is the best accuracy on a task after first learning it, minus its final accuracy, averaged.

| Method | Acc. (%) ↑ | Forget. (%) ↓ | Peak bytes |
|---|---|---|---|
| Relativistic | **37.0 ± 1.8** | **31.9 ± 1.8** | 724,992 |
| — trainable base | 36.5 ± 2.7 | 32.7 ± 2.5 | 724,992 |
| LoRA + router | 32.0 ± 0.5 | 39.2 ± 0.6 | 724,992 |
| Fine-tune | 4.7 ± 0.3 | 87.5 ± 0.5 | 627,712 |
| Growth | 4.7 ± 0.3 | 87.5 ± 0.5 | 627,712 |
| Replay | 4.6 ± 0.2 | 88.3 ± 0.4 | 719,902 |
| EWC † | 4.2 ± 0.5 | 84.8 ± 0.2 | 1,883,136 |

† Exceeds the cap.

**Table 2. Stage B, SmolLM-135M (mean ± std over 3 seeds; cap 8,300,200 bytes).** Perplexity is the final average over 8 domains. The increase is the final perplexity minus the best perplexity after first learning a domain, averaged. GPU is the peak MPS driver allocation (range over seeds).

| Method | PPL ↓ | Increase ↓ | GPU (MB) |
|---|---|---|---|
| Replay | **16.20 ± 0.03** | **+0.30 ± 0.03** | 9,427 |
| Relativistic | 17.13 ± 0.23 | +1.17 ± 0.21 | 6,315–7,363 |
| — trainable base | 17.00 ± 0.21 | +1.12 ± 0.19 | 6,339–7,379 |
| EWC † | 17.47 ± 0.08 | +1.46 ± 0.04 | 5,403 |
| LoRA + router | 17.91 ± 0.05 | +1.95 ± 0.02 | 6,339–7,371 |
| Growth | 18.46 ± 0.34 | +2.54 ± 0.30 | 5,259 |
| Fine-tune | 18.48 ± 0.30 | +2.79 ± 0.28 | 5,259 |

† Exceeds the cap (11,059,200 bytes).

![Figure 1](../figures/fig1_stage_a_accuracy.png)
**Figure 1.** Stage A: average accuracy over the tasks seen so far (mean ± std over 3 seeds). The dashed line marks the first eviction by LoRA + router at the cap (step 11); ↺ marks returning tasks.

![Figure 2](../figures/fig2_stage_b_perplexity.png)
**Figure 2.** Stage B: average perplexity over the domains seen so far (lower is better). Early bands are wide because each seed learns the domains in a different order.

![Figure 3](../figures/fig3_memory_lifecycle.png)
**Figure 3.** Memory in use against the cap (y-axis broken above the cap). EWC exceeds the cap by 2.6× (Stage A) and 1.3× (Stage B); LoRA + router stays on the cap after filling it; relativistic memory stays at or below it.

### 5.1 Main comparison

Tables 1 and 2 give the final results. Against LoRA plus router, which uses the same block type, rank, signatures and routing, relativistic memory improves Stage A accuracy by 5.0 points (37.0% vs. 32.0%) and lowers Stage B perplexity by 0.78 (17.13 vs. 17.91). It does better on every seed: 36.0/39.6/35.5% against 32.7/31.6/31.6% in Stage A, and 17.04/17.45/16.91 against 17.85/17.92/17.96 in Stage B. Forgetting falls from 39.2% to 31.9% (Stage A) and from +1.95 to +1.17 perplexity (Stage B). Figure 1 shows that both methods are identical until LoRA plus router fills the cap. After its first eviction at step 11, it falls behind.

Experience replay is the best method in Stage B (16.20). There the cap leaves about 4.6 MB for raw text, which is a large rehearsal set relative to the 1,200 chunks per domain. In Stage A the same rule leaves room for only 31 images. Our class-balanced quota $\lfloor 31/|seen|\rfloor$ falls to zero once more than 31 classes have been seen, which explains the collapse at step 8 in Figure 1. Fine-tuning and growth are identical in Stage A, because growth cannot add a single unit within the cap. EWC does not fit either cap (Figure 3), so its numbers are reported for completeness only.

### 5.2 Mechanism analysis

**Table 3. Relativistic memory events, summed over 3 seeds.**

| Event | Stage A | Stage B |
|---|---|---|
| New task/domain → new block | 57/57 | 21/21 |
| Returning → rehydrated own block | 2/15 | 4/9 |
| Rank reductions by decay | 369 | 96 |
| Purges ($E<0.1E_0$) | 4 | 0 |
| Lowest-energy evictions | 27 | 9 |
| Blocks at end (per seed) | 14 | 6–7 |
| Max. change from compression | 0.2 pts | 0.000 PPL |
| LoRA + router: first eviction | step 11 | step 6 |
| LoRA + router: evictions | 45 | 18 |

Table 3 summarizes the logged events. The growth rule assigned a new block to every new task and domain (78 of 78). Compression to float16 SVD factors at rank 8 changed accuracy by at most 0.2 points and perplexity by less than 0.001. Rehydration of returning data was frequent in Stage B (4 of 9), with time-dilation factors γ between 0.18 and 0.66. It was rare in Stage A (2 of 15, γ ≈ 0.57). With five epochs per step, the first block becomes confident, so $c$ is low (0.11–0.16). A returning task whose block has lost rank to decay then exceeds $c$ and receives a new block instead.

Because of this, the Stage A gain does not come mainly from rehydration. A plausible contributor is the memory policy. Decay shrinks old blocks, so relativistic memory ends with 14 blocks against 10 for LoRA plus router within the same bytes, and eviction removes the lowest-energy block rather than the oldest. We did not run an ablation isolating these factors. Figure 3 shows that relativistic memory approaches the cap more slowly than LoRA plus router and never exceeds it. In Stage A its peak is 724,992 bytes, 8 bytes below the cap. In Stage B it holds 7.8–8.1 MB against the 8.3 MB cap.

### 5.3 Frozen versus trainable base

Freezing the base after the first step was chosen because stored blocks are trained against a specific base. The trainable-base ablation is slightly better in Stage B (17.00 vs. 17.13) and slightly worse in Stage A (36.5% vs. 37.0%). Both differences are smaller than the spread across seeds.

### 5.4 Cost

In Stage B, relativistic memory adds two extra forward passes per training step on the first 10 steps of each stream step (surprise measurement), plus SVD compression after each stream step. On seed 0 of Stage B it took 555 s, against 526 s for LoRA plus router and 935 s for replay. Its peak GPU memory (6,315–7,363 MB) was similar to LoRA plus router and below replay (9,427 MB).

## 6 Discussion and Limitations

- **Design choices made on the benchmarks.** Three rules were fixed after short diagnostic runs on the same benchmarks: calibrating $c$ on the finished first block, growing at $v\ge c$ rather than $0.85c$, and the Stage B ratio form of $v$. The original loss-over-$\ln|\mathcal{V}|$ form measured domain difficulty rather than novelty. Each choice was made before the final runs and documented, but no separate validation stream was held out.
- **Benchmark regime.** The caps were set so that LoRA plus router runs out of memory midway through each stream, and returning tasks were added to test rehydration. This is the regime the method targets. Without a binding cap, LoRA plus router keeps every block, and decay can only remove information.
- **Baselines.** EWC's λ was not tuned, and EWC does not fit the caps. The Stage A replay buffer degenerates under our class-balanced quota; a reservoir buffer would keep 31 images. Stronger rehearsal-free methods were not compared.
- **Scale.** Stage A trains a single layer on frozen features, and Stage B uses a 135M-parameter model with 150 steps per domain. Three seeds give limited statistical power.
- **Privacy.** Relativistic memory stores no raw examples, only low-rank weights and one mean feature vector per class or domain. Mean features are not raw data, but we make no formal privacy claim.

## 7 Conclusion

Relativistic memory treats past knowledge as compressible energy governed by a surprise-versus-limit rule, time-dilated updates and exponential decay, all within a hard byte cap. On two benchmarks with returning tasks and a binding cap, it outperforms a matched LoRA-plus-router baseline on every seed, and the other rehearsal-free baselines on average, while storing no raw data. Replay remains stronger when the cap admits enough raw data. Future work should ablate decay against eviction, calibrate $c$ on held-out data, and test larger models and longer streams.

**Reproducibility.** Code, per-seed result logs, figure scripts and exact commands are available at https://github.com/fullstack-solutions/relativistic-memory. Stage A reruns in about one minute after feature extraction, and Stage B in about 3.5 hours on one Apple-silicon machine.

**Acknowledgments.** LLMs assisted with implementation and prose editing. All ideas, experimental designs and verification are the author's own.

## References

- J. Ba, G. Hinton, V. Mnih, J. Z. Leibo, C. Ionescu. Using fast weights to attend to the recent past. *NeurIPS*, 2016.
- A. Behrouz, M. Razaviyayn, P. Zhong, V. Mirrokni. Nested learning: The illusion of deep learning architectures. *NeurIPS*, 2025; *arXiv:2512.24695*.
- M. K. Benna, S. Fusi. Computational principles of synaptic memory consolidation. *Nature Neuroscience*, 19, 2016.
- P. S. Bhat, S. Yazdani, E. Arani, B. Zonooz. Parameter efficient continual learning with dynamic low-rank adaptation. *TMLR*, 2026; *arXiv:2505.11998*.
- I. Chalkidis et al. LexGLUE: A benchmark dataset for legal language understanding in English. *ACL*, 2022.
- A. Chaudhry et al. On tiny episodic memories in continual learning. *arXiv:1902.10486*, 2019.
- K. Cobbe et al. Training verifiers to solve math word problems. *arXiv:2110.14168*, 2021.
- A. Fan, M. Lewis, Y. Dauphin. Hierarchical neural story generation. *ACL*, 2018.
- X. Han, S. Chaudhari, T. Ranade, R. Chellappa, S. Saria. FLAME: Adaptive mixture-of-experts for continual multimodal multi-task learning. *NeurIPS*, 2026; *arXiv:2605.09355*.
- K. He, X. Zhang, S. Ren, J. Sun. Deep residual learning for image recognition. *CVPR*, 2016.
- K. M. Hermann et al. Teaching machines to read and comprehend. *NeurIPS*, 2015.
- G. E. Hinton, D. C. Plaut. Using fast weights to deblur old memories. *Proc. Annual Conference of the Cognitive Science Society*, 1987.
- J. J. Hopfield. Neural networks and physical systems with emergent collective computational abilities. *PNAS*, 79(8), 1982.
- E. J. Hu et al. LoRA: Low-rank adaptation of large language models. *arXiv:2106.09685*, 2021; *ICLR*, 2022.
- Q. Jin et al. PubMedQA: A dataset for biomedical research question answering. *EMNLP*, 2019.
- C. Kaplanis, M. Shanahan, C. Clopath. Continual reinforcement learning with complex synapses. *ICML*, 2018.
- J. Kirkpatrick et al. Overcoming catastrophic forgetting in neural networks. *PNAS*, 114(13), 2017.
- A. Krizhevsky. Learning multiple layers of features from tiny images. Technical report, University of Toronto, 2009.
- H. Lu, C. Zhao, M. Xue, L. Yao, K. Moore, D. Gong. Take only what you need: Rank minimization as an implicit forgetting regularizer in continual learning. *Findings of EMNLP*, 2026; *arXiv:2412.01004*.
- T. Marchetta, F. Alessandroni, A. Breccia, A. Ingrosso, F. Gerace. A dynamical theory of LoRA in continual learning. *arXiv:2609.39367*, 2026.
- M. McCloskey, N. J. Cohen. Catastrophic interference in connectionist networks: The sequential learning problem. *Psychology of Learning and Motivation*, 24, 1989.
- S.-A. Rebuffi, A. Kolesnikov, G. Sperl, C. H. Lampert. iCaRL: Incremental classifier and representation learning. *CVPR*, 2017.
- D. Rolnick et al. Experience replay for continual learning. *NeurIPS*, 2019.
- A. A. Rusu et al. Progressive neural networks. *arXiv:1606.04671*, 2016.
- J. Schwarz et al. Progress & compress: A scalable framework for continual learning. *ICML*, 2018.
- H. Shin, J. K. Lee, J. Kim, J. Kim. Continual learning with deep generative replay. *NeurIPS*, 2017.
- L. Ben Allal et al. SmolLM: blazingly fast and remarkably powerful. Hugging Face blog, 2024.
- G. M. van de Ven, A. S. Tolias. Three scenarios for continual learning. *arXiv:1904.07734*, 2019.
- X. Wang et al. Orthogonal subspace learning for language model continual learning. *Findings of EMNLP*, 2023.
- Z. Wang et al. Learning to prompt for continual learning. *CVPR*, 2022.
- J. Welbl, N. F. Liu, M. Gardner. Crowdsourcing multiple choice science questions. *W-NUT Workshop*, 2017.
- Q. Zhang et al. Adaptive budget allocation for parameter-efficient fine-tuning. *ICLR*, 2023.
- J. Yoon, E. Yang, J. Lee, S. J. Hwang. Lifelong learning with dynamically expandable networks. *ICLR*, 2018.
- F. Zenke, B. Poole, S. Ganguli. Continual learning through synaptic intelligence. *ICML*, 2017.
