# Phase 3 Research & Implementation Handoff — Asymmetric PPO Fine-Tuning

**Target:** Final push before December 4, 2026 report/presentation deadline.  
**Repository:** `~/Desktop/SemLTL/jaxolotl` (branch: `research/belief-semltl`)  
**Hardware Target:** Apple M5 Pro (macOS) — **use `JAX_PLATFORMS=cpu`** (do not spend time debugging `jax-metal`).  
**Timebox:** 24–36 hours max. Preserve all existing checkpoints, scripts, and results in `experiments/belief_semltl/results/`.

---

## 1. Project Context & Problem Formulation

We study **Learning Under Uncertain Propositions** in `SemLTL` (LetterWorld, Jaxolotl).  
LetterWorld has 12 singleton letter propositions (`a`–`l`) plus the empty proposition (13 categorical assignments). At each step, the task monitor receives a corrupted proposition label $y_t$ from true assignment $a_t$:

$$P(y_t \mid a_t) = \begin{cases} 1 - p, & y_t = a_t, \\ p/12, & y_t \neq a_t. \end{cases}$$

### Critical Architectural & Methodological Rules
1. **Ground Truth vs. Perceived State:** `ldba_state` (ground truth, advanced with $a_t$) **always** determines task acceptance, rewards, sink violations, and episode termination. `perceived_ldba_state` (or a learned estimate) is what conditions the deployable policy.
2. **Sensing Boundary (No Leakage):** In `LetterWorld._compute_obs`, the center cell of the $7 \times 7 \times 13$ egocentric grid contains the true letter at the agent's position. **Deployable actors/trackers must never read ground-truth propositions or `ldba_state` at test time.** Ground truth *is* permitted during training (e.g., as supervision or as input to a **privileged critic** that is discarded at test time).
3. **Evaluation Standard:** 9 epsilon-free LTL formulas `[0, 1, 2, 3, 4, 6, 7, 8, 9]`, 16 episodes per seed/formula/noise, noise levels $p \in \{0.00, 0.10, 0.30\}$. (Formula 5 is excluded from main comparisons due to an earlier epsilon-transition issue.)

---

## 2. Summary of Completed Work (Phases 1 & 2)

Read `experiments/belief_semltl/EXPERIMENT_LOG.md` for full details. All Phase 1 and Phase 2 experiments kept the pretrained `SemLTLModel` actor **frozen**:

| Phase | Method | $p=0.10$ Success | $p=0.30$ Success | $\Delta$ vs. Hard ($p=0.30$) | Key Finding |
| :--- | :--- |---:|---:|---:| :--- |
| **1** | Hard baseline (Phase 1 schedule) | `72.36%` | `57.08%` | — | Severe degradation from `84.58%` at $p=0$. |
| **1** | Uniform-prior Bayes (MAP / Weighted) | `71.88%` / `63.96%` | `52.15%` / `47.15%` | `-4.93` / `-9.93 pp` | Uniform prior causes inferential deficit (`34.35%` vs `37.88%` hard acc on shared trajectories); weighted embeddings are OOD. |
| **1** | Policy-output mixtures (`mix_0.25`–`1.00`) | `70.56%`–`66.39%` | `55.00%`–`51.53%` | `-2.08` to `-5.55 pp` | Avoiding embedding interpolation does not rescue the filter. |
| **1** | **Oracle (Privileged Ref.)** | **`84.58%`** | **`84.58%`** | **`+27.50 pp`** | Noise-free ceiling of the frozen policy (`95% CI [+22.93, +32.07]`). |
| **2** | Hard baseline (Phase 2 schedule) | `75.93%` | `56.02%` | — | Matched evaluation control for Phase 2. |
| **2** | Empirical-prior Bayes (Stage 2a) | `76.16%` | `51.62%` | `-4.40 pp` | Static marginal prior ($P(\text{empty}) \approx 0.4745$) still fails under recursive filtering. |
| **2** | Learned `GRU-MAP` | `78.01%` | `63.66%` | `+7.64 pp` | Staying on the discrete valid-embedding manifold with a learned tracker works. |
| **2** | `GRU` + Belief Action Aggregation | `76.62%` | `63.89%` | `+7.87 pp` | Averaging conflicting discrete navigation modes fails even with a learned belief. |
| **2** | **`GRU-MAP` + 1-Round DAgger** | **`78.70%`** | **`66.20%`** | **`+10.19 pp`** | **Current best** (~36% of noise drop recovered). Incremental `+2.55 pp` over GRU-MAP has wide 95% CI `[-6.95, +12.05]`. |
| **2** | `GRU` + Residual Oracle Distillation | `73.38%` | `63.89%` | `+7.87 pp` | Forward KL induces mode-averaging; continuous residual $\Delta z_t$ pushes inputs off the discrete embedding manifold. |

### Why We Hit a Frozen-Policy Ceiling
Every intervention so far kept the SemLTL actor frozen. A frozen policy trained under noise-free assumptions acts with **certainty equivalence**: it commits to aggressive paths as if its estimated automaton state were 100% certain, never hedges around sink-triggering letters, and never adapts its navigation to tracker uncertainty.

---

## 3. Proposed Phase 3 Intervention: Asymmetric PPO Fine-Tuning

**Core Idea:** Unfreeze and fine-tune pretrained `SemLTLModel` checkpoints using Jaxolotl's existing PPO loop under proposition noise, using an **Asymmetric Actor-Critic**:
* **Actor (Deployable):** Conditioned on the noisy/tracked automaton state embedding—either from `NoisySemanticLDBAWrapper` (hard monitor) or from the frozen `DAgger GRU-MAP` tracker.
* **Critic (Privileged during training):** Conditioned on the **ground-truth** automaton state embedding $e(q_t^{\text{true}})$.

### Why This Is the Highest-Leverage Final Push
1. **Breaks the Frozen-Policy Ceiling:** It is the *only* intervention that allows the policy to change its physical navigation behavior under uncertainty (e.g., steering wider around forbidden letters when task progress is uncertain).
2. **Stabilizes POMDP RL:** Standard RL under noisy observations suffers from high-variance value estimates because the critic cannot tell whether a reward drop came from bad actions or a misestimated automaton state. Giving the critic $e(q_t^{\text{true}})$ during training yields clean, low-variance GAE advantages while keeping the actor 100% deployable at test time.
3. **Minimal Code Diff:** Reuses ~95% of Jaxolotl's existing `SemLTLModel` and PPO training loop—no new attention layers, no variable-length LDBA token masking, and no BPTT through symbolic matrices.

---

## 4. Exact Implementation Plan

### Step 0: Environment & Speed Sanity Check (First 30 min)
1. **Force CPU JAX on M5 Pro:**
   ```bash
   export JAX_PLATFORMS=cpu
   ```
   Do **not** waste time installing or debugging `jax-metal`. The M5 Pro's 15–18 CPU cores and unified memory are fast enough for fine-tuning LetterWorld MLPs.
2. **Locate existing PPO & model files:**
   Inspect `src/jaxolotl/alg/sem_ltl/` (specifically `model/model.py`, the PPO learner/runner, and `experiments/belief_semltl/results/dagger/full/finetuned` for the DAgger GRU checkpoint).
3. **Smoke-test stock PPO:** Verify you can load one pretrained SemLTL checkpoint (e.g., seed `0`), run 5 PPO update steps on CPU, and confirm wall-clock time per update.

### Step 1: Wrapper & Observation Routing
Create a new wrapper (e.g., `src/jaxolotl/alg/sem_ltl/wrappers/asymmetric_noisy_ldba_wrapper.py`)—do **not** modify existing Phase 1/2 wrappers in place:
* Wrap the noisy environment (or the `DAgger GRU-MAP` wrapper) so that each step's observation carries:
  * `obs.embedding`: the **deployable** estimated state embedding (from `DAgger GRU-MAP` if fast enough inside `jax.vmap`/`jax.lax.scan`, otherwise start with `perceived_ldba_state` from `NoisySemanticLDBAWrapper` to validate the pipeline first).
  * `obs.critic_embedding` (or an auxiliary field in `EnvTransition` / `info`): the **privileged** ground-truth embedding $e(q_t^{\text{true}})$.
* **Strict Leakage Check:** Verify with a unit test that the actor forward pass **never** touches `critic_embedding`, and that at evaluation time `critic_embedding` is completely unused.

### Step 2: Asymmetric Forward Pass in PPO
In `SemLTLModel` (or a thin subclass `AsymmetricSemLTLModel` initialized directly from a pretrained `SemLTLModel` checkpoint):
* **Actor call:** `pi = actor(concat([env_net(obs.features), projection(obs.embedding)]))`
* **Critic call:** `v = critic(concat([env_net(obs.features), projection(obs.critic_embedding)]))`
* Keep `env_net` and `projection` shared (or optionally freeze `env_net` for the first experiment to prevent catastrophic forgetting of spatial features).

### Step 3: Fine-Tuning Protocol (Preventing Catastrophic Forgetting)
Pretrained RL policies can collapse immediately if hit with a large learning rate or uncalibrated critic gradients:
1. **Load pretrained weights** for seed `0` (and seed `1` if time permits).
2. **Training noise:** Train at $p = 0.30$ (or uniformly sample $p \in \{0.0, 0.10, 0.30\}$ per episode so zero-noise performance does not degrade).
3. **Critic Warmup:** For the first 10–20% of updates, **freeze the actor** (or set actor LR to `0`) so the critic adapts to the noisy-rollout value distribution before shifting the actor's weights.
4. **Conservative Hyperparameters:**
   * Learning rate: `3e-5` to `1e-4` (much lower than from-scratch PPO).
   * Clip epsilon: `0.1`–`0.2`.
   * Optional KL penalty to the frozen pretrained actor ($\beta \cdot D_{\mathrm{KL}}(\pi_{\text{pretrained}} \parallel \pi_\theta)$, $\beta \approx 0.01$–$0.05$) if the policy drifts too fast.
5. **Frequent Checkpointing & Eval:** Evaluate every ~50k–100k environment steps on the 9 epsilon-free formulas at $p \in \{0.00, 0.10, 0.30\}$.

### Step 4: Validation Gates & Evaluation
Save all outputs to a new directory: `experiments/belief_semltl/results/asymmetric_ppo/`.
* **Gate 1 (Unit Test):** Verify actor logits are bit-for-bit identical when `critic_embedding` is randomized or zeroed out.
* **Gate 2 (Zero-Noise Sanity Check):** Ensure fine-tuning does not destroy $p=0.00$ performance (should remain near `84.5%`).
* **Gate 3 (Matched-Seed Comparison):** Compare the fine-tuned checkpoint(s) against **the exact same seed(s)** of:
  1. Hard baseline
  2. `DAgger GRU-MAP` (`66.20%` 10-seed mean at $p=0.30$)
  3. Oracle (`84.58%`)
* **Scaling Rule:** Only scale from 1–2 seeds to more seeds if seed 0 clearly beats `DAgger GRU-MAP` on matched seeds at $p=0.30$.

---

## 5. Bailout & Documentation Rules

* **Hard 36-hour cap:** If PPO fine-tuning destabilizes, runs too slowly on CPU, or fails to beat `DAgger GRU-MAP` on seed 0 within 24–36 hours, **stop and log the result cleanly**. A well-documented negative result (or 2-seed pilot) is far more valuable than a broken late-night run.
* **Update `EXPERIMENT_LOG.md`:** Append a concise Phase 3 entry with exact seed-matched numbers, hyperparameters, and whether the policy improved over `DAgger GRU-MAP`.
* **Do not overwrite** any existing Phase 1 or Phase 2 artifacts.