# Phase 3 — asymmetric PPO fine-tuning of the SemLTL actor

**Question:** Phase 1–2 kept the pretrained actor frozen. Can PPO fine-tuning under proposition noise teach the actor to act better on the same deployable monitor input?

## Method

- **Actor (deployable):** the pretrained `SemLTLModel` actor. It sees the ordinary LetterWorld grid plus the embedding of the *monitor's* automaton-state estimate: the hard noisy monitor (`NoisySemanticLDBAWrapper`), or the Phase 2 DAgger GRU-MAP tracker (`models/dagger/full/learned_estimator.eqx`).
- **Critic (training only):** the pretrained critic MLP, fed the embedding of the **true** automaton state (`AsymmetricNoisyLDBAWrapper.critic_embedding`). Critic gradients stop at the critic MLP. They do not reach the grid encoder or the embedding projection, which the actor shares.
- **Leakage checks:** `src/jaxolotl/alg/sem_ltl/wrappers/asymmetric_noisy_ldba_wrapper_test.py`.
  - Actor logits are bit-identical when `critic_embedding` is zeroed or randomized (handoff Gate 1).
  - The value loss gives zero gradient to every actor-side parameter.
  - At evaluation the fine-tuned weights load into a plain `SemLTLModel`. The plain monitor's observation has no `critic_embedding` field.
- **Training data:** the 9 epsilon-free evaluation formulas `[0,1,2,3,4,6,7,8,9]`, sampled uniformly per episode. Layouts come from the **train** pool; evaluation uses the **test** pool. The Phase 2 GRU and DAgger trackers were trained on these same formulas, so this matches their protocol. It says nothing about other formulas.
- **Noise:** each training episode draws p uniformly from {0, 0.1, 0.3}. Rewards and termination always come from the true automaton state.
- **PPO:** stock Jaxolotl PPO loop. Only the optimizer differs (`asymmetric_ppo.py`):
  - critic lr `3e-4`, actor lr `5e-5`, clip `0.1`;
  - actor-side lr is 0 for the first 15% of updates (critic warmup);
  - grid encoder frozen;
  - everything else uses the pretraining values: 16 envs × 128 steps, 8 minibatches, 8 epochs, γ 0.94, λ 0.95, entropy 0.05.
- **Seeds:** pretrained policy seeds **7, 8, 9**, one single-threaded process per seed (folders `<run>_s<seed>`). On this machine 7 single-threaded processes ran at ~385–440 steps/s per seed, versus ~260 for 4 multi-threaded 3-seed processes. Memory limited us to 7 processes at once. These are the Phase 2 evaluation seeds, the only seeds with a DAgger result.
- **Budget:** 3M environment steps per seed. Checkpoints every 250k steps.

### Controls

| run | actor input | training noise | critic input | purpose |
|---|---|---|---|---|
| `asym_hard` | hard monitor | {0, .1, .3} | true state | main method |
| `clean_hard` | hard monitor | {0} | true state (= perceived at p=0) | gain from extra training on these 9 formulas alone |
| `sym_hard` | hard monitor | {0, .1, .3} | perceived state | is the privileged critic needed? |
| `asym_dagger` | DAgger GRU-MAP (`models/dagger/full`) | {0, .1, .3} | true state | fine-tuning on top of the best Phase 2 tracker |

`clean_hard` is the key control. In an 82k-step pilot, fine-tuning raised p=0 success from 0.84 to 0.91. Training on these formulas helps even without noise, so a gain at p=0.3 is only evidence of noise robustness if it beats `clean_hard`.

## Evaluation protocol

`run_asymmetric_ppo_eval.py` reuses the Phase 2 rollout functions and run keys (`key(200)` folded with seed, formula and noise): 16 episodes per seed, formula and noise level.

On 2026-11-30 the Phase 2 runner on our machine reproduced Dylan's `results/learned_estimator/full/episodes.csv` **bit-exactly**: all 1,296 episodes, every column (`results/asymmetric_ppo/phase2_repro/`). So key-200 numbers here can be compared directly with the Phase 2 tables, including the DAgger result (0.6620 at p=0.30). The DAgger checkpoint itself was never pushed and was not re-evaluated.

- **Primary result:** final checkpoint, key base 200. Pre-specified before any key-200 evaluation of fine-tuned models.
- **Checkpoint curves:** key base 300 only, so the curves never choose the reported checkpoint.
- Paired differences are fine-tuned minus pretrained, per seed. 95% t intervals use n=3 seeds, so they are wide.

## Commands

```bash
# Long jobs run under the lid guard (pauses while the laptop lid is closed); see local/launch_phase3.sh
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
S=experiments/belief_semltl/train_asymmetric_ppo.py
for seed in 7 8 9; do
  pixi run python $S --name asym_hard_s$seed  --model-seeds $seed --monitor hard
  pixi run python $S --name clean_hard_s$seed --model-seeds $seed --monitor hard --noise-levels 0.0
  pixi run python $S --name sym_hard_s$seed   --model-seeds $seed --monitor hard --symmetric-critic
  pixi run python $S --name asym_dagger_s$seed --model-seeds $seed --monitor gru \
      --tracker-path experiments/belief_semltl/models/dagger/full/learned_estimator.eqx
done   # (run these in parallel, one process each)

E=experiments/belief_semltl/run_asymmetric_ppo_eval.py
R=experiments/belief_semltl/results/asymmetric_ppo
pixi run python $E --run asym_hard_s7 asym_hard_s8 asym_hard_s9 --steps final \
    --output-dir $R/eval/asym_hard_final_key200
pixi run python $E --run asym_hard_s7 asym_hard_s8 asym_hard_s9 --key-base 300 \
    --steps <checkpoint steps...> --output-dir $R/eval/asym_hard_curve_key300
```

## Results

All numbers: success rate, mean over seeds 7–9, 9 formulas × 16 episodes per seed, Phase 2 run keys (key 200), final checkpoint (3.02M steps per seed). "Frozen" rows are Dylan's Phase 2 episodes; every evaluation re-derived them bit-exactly. Files: `results/asymmetric_ppo/eval/*_final_key200/`, `summary_final_key200.csv` (from `summarize_asymmetric_ppo.py`).

| actor | tracker at test time | p=0 | p=0.10 | p=0.30 | violations p=0.30 |
|---|---|---:|---:|---:|---:|
| frozen (Phase 2) | hard | 0.8449 | 0.7593 | 0.5602 | 0.215 |
| frozen (Phase 2) | DAgger GRU-MAP | 0.8449 | 0.7870 | 0.6620 | 0.146 |
| `clean_hard` (no-noise control) | hard | 0.9792 | 0.8495 | 0.6644 | 0.169 |
| `asym_hard` (main) | hard | 0.9792 | 0.8819 | 0.6968 | 0.137 |
| `sym_hard` (noisy-state critic) | hard | 0.9537 | 0.8565 | 0.7014 | 0.118 |
| `asym_dagger` | DAgger | 0.9514 | 0.8912 | 0.7407 | 0.090 |
| `clean_hard`, deployed with DAgger | DAgger | 0.9792 | 0.8773 | 0.7477 | 0.067 |
| `asym_hard`, deployed with DAgger | DAgger | 0.9792 | 0.8912 | 0.7685 | 0.056 |

Paired differences (percentage points, 95% t interval over the 3 seeds, per-seed values in brackets):

| contrast | p=0 | p=0.10 | p=0.30 |
|---|---|---|---|
| `asym_hard` − frozen hard | +13.4 [+10.8, +16.1] | +12.3 [+8.7, +15.9] | +13.7 [+3.6, +23.8] |
| `clean_hard` − frozen hard | +13.4 [+7.9, +19.0] | +9.0 [+3.9, +14.2] | +10.4 [+5.9, +15.0] |
| **`asym_hard` − `clean_hard`** (effect of noise in training) | +0.0 [−3.0, +3.0] | **+3.2 [+1.3, +5.2]** (+2.8 +4.2 +2.8) | +3.2 [−3.9, +10.4] (+4.2 +5.6 +0.0) |
| `asym_hard` − `sym_hard` (effect of true-state critic) | +2.6 [−4.0, +9.1] | +2.6 [−0.1, +5.2] | −0.5 [−7.4, +6.5] |
| `asym_hard` − frozen DAgger | +13.4 [+10.8, +16.1] | +9.5 [+4.2, +14.8] | +3.5 [−11.6, +18.5] (+7.6 +6.2 −3.5) |
| `asym_dagger` − frozen DAgger | +10.6 [+6.3, +15.0] | +10.4 [+1.3, +19.6] | +7.9 [+1.3, +14.4] |
| `asym_dagger` − `clean_hard` deployed with DAgger | −2.8 [−5.8, +0.2] | +1.4 [−3.2, +6.0] | −0.7 [−10.3, +8.9] |

Checkpoint curves on the separate validation keys (key 300): `figures/success_vs_steps.png`. At p=0.30 the main run rises from 0.604 to 0.722 and is still rising at 3M steps; the no-noise control levels off near 0.67 (0.671 at 3M). Gap at 3M: +5.1 pp (key 300) vs +3.2 pp (key 200), same direction.

### What the evidence supports

1. **Most of the gain is extra training on the 9 evaluation formulas, not noise robustness.** The no-noise control gains +13.4 pp at p=0 and +10.4 pp at p=0.30. Fine-tuning mainly raises the noise-free level (0.845 → 0.979).
2. **Training with noise adds a small extra gain:** +3.2 pp at p=0.10 (interval excludes 0, all 3 seeds positive) and +3.2 pp at p=0.30 (interval includes 0; seeds +4.2, +5.6, 0.0). Violations at p=0.30 fall from 0.169 to 0.137.
3. **The true-state (privileged) critic showed no measurable benefit** over a critic on the noisy state at p=0.30 (−0.5 pp). We cannot claim it helps.
4. **The noise penalty itself barely shrinks.** Success drop from p=0 to p=0.30: frozen hard −28.5 pp, `clean_hard` −31.5 pp, `asym_hard` −28.2 pp. Fine-tuning shifts the curve up; it does not make the actor much less sensitive to noise.
5. **Fine-tuned actor and DAgger tracker combine.** Any fine-tuned actor deployed with the DAgger tracker reaches 0.74–0.77 at p=0.30, versus 0.662 for the frozen actor with DAgger. Fine-tuning *on* DAgger input adds nothing over a no-noise fine-tuned actor that uses DAgger at test time (−0.7 pp, [−10.3, +8.9]).
6. **Against the handoff's bar:** with hard input, fine-tuning beats frozen DAgger at p=0.30 by +3.5 pp, but the interval is [−11.6, +18.5]; not a clear win. The handoff's scaling rule ("scale only if it clearly beats DAgger") is not met for the hard-input variant.

### Limitations

- **Only 3 policy seeds** (7–9). Intervals are wide; differences of 3–5 pp at p=0.30 are not resolved.
- **Training formulas = evaluation formulas.** Held out are only the map layouts (train vs test pool) and the episode keys. The 13 pp gain at p=0 shows strong formula-specific improvement. Performance on other formulas was not measured and could have dropped (forgetting).
- The checkpoint curves use key 300 only; the reported checkpoint (final) was fixed in advance. The `asym_dagger` arm replaced an earlier original-GRU arm when the DAgger checkpoint arrived (the GRU arm never finished; partial folders kept locally, not committed).
- As in Phase 1–2, the actor sees the ordinary LetterWorld grid, which on this 7×7 torus shows the whole map including the agent's current cell. A memoryless actor still cannot read the automaton state from it.
- Asymmetric-critic bias: the critic sees the true state but not the actor's perceived state (V(s), not V(h, s)). This may explain why it did not beat the symmetric critic.
