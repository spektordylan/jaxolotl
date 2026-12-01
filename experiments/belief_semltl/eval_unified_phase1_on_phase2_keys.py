"""Unified evaluation of Phase 1 training-free methods on Phase 2 evaluation keys.

Evaluates all Phase 1 training-free methods on the exact Phase 2 held-out
evaluation RNG schedule (`key(200)` folded with `(model_seed, formula_idx,
round(p * 1_000_000))`, 9 epsilon-free formulas `[0,1,2,3,4,6,7,8,9]`, 16
episodes per seed/formula/noise, `p in {0.0, 0.1, 0.3}`, `deterministic=False`).

Outputs two matched cohorts without modifying any existing Phase 1 or Phase 2
files:
  1. `heldout_3seeds` (seeds 7-9, df=2, t_crit=4.3027): combines newly run
     Phase 1 methods with the existing Phase 2 result CSVs on the single matched
     Hard baseline (`84.49% / 75.93% / 56.02%`).
  2. `all_10seeds` (seeds 0-9, df=9, t_crit=2.2622): compares all Phase 1
     training-free methods across all 10 pretrained seeds on the Phase 2 key
     schedule.

Usage:
    JAX_PLATFORMS=cpu pixi run python experiments/belief_semltl/eval_unified_phase1_on_phase2_keys.py
    JAX_PLATFORMS=cpu pixi run python experiments/belief_semltl/eval_unified_phase1_on_phase2_keys.py --summary-only
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import equinox as eqx
import hydra
import jax
import numpy as np
import pandas as pd
from hydra import compose, initialize
from scipy.stats import t as student_t

import jaxolotl
from experiments.belief_semltl.pilot_stats import (
    assert_zero_noise_parity,
    check_evaluation_arrays,
)
from experiments.belief_semltl.policy_mixture_agent import PolicyMixtureAgent
from jaxolotl.alg.sem_ltl.batching import preprocess_formulas
from jaxolotl.alg.sem_ltl.wrappers.belief_semantic_ldba_wrapper import (
    BeliefSemanticLDBAWrapper,
)
from jaxolotl.alg.sem_ltl.wrappers.noisy_semantic_ldba_wrapper import (
    NoisySemanticLDBAWrapper,
)
from jaxolotl.alg.sem_ltl.wrappers.oracle_semantic_ldba_wrapper import (
    OracleSemanticLDBAWrapper,
)
from jaxolotl.alg.sem_ltl.wrappers.policy_mixture_wrapper import PolicyMixtureWrapper
from jaxolotl.environments.wrappers.time_limit_wrapper import TimeLimitWrapper
from jaxolotl.environments.wrappers.vectorize_wrapper import VectorizeWrapper
from jaxolotl.eval.eval import Evaluator
from jaxolotl.eval.utils import load_batched_actor_critic

LOG = logging.getLogger("unified_phase1_eval")
RESULTS_DIR = REPO_ROOT / "experiments" / "belief_semltl" / "results"
DEFAULT_FORMULAS = (0, 1, 2, 3, 4, 6, 7, 8, 9)
DEFAULT_NOISE = (0.0, 0.1, 0.3)
DEFAULT_SEEDS = tuple(range(10))
HELDOUT_SEEDS = (7, 8, 9)
KEYS = ["noise_prob", "model_seed", "formula_idx", "episode"]

PHASE1_METHODS: tuple[tuple[str, str, float | None], ...] = (
    ("Hard baseline", "hard", None),
    ("Oracle monitor", "oracle", None),
    ("Uniform-Prior Bayes (MAP)", "bayes_map", None),
    ("Uniform-Prior Bayes (Weighted)", "bayes_weighted", None),
    ("Policy Mixture (alpha=0.25)", "mixture", 0.25),
    ("Policy Mixture (alpha=0.50)", "mixture", 0.50),
    ("Policy Mixture (alpha=1.00)", "mixture", 1.00),
)

PHASE2_SOURCES: tuple[tuple[str, Path, str, str], ...] = (
    (
        "Empirical-Prior Bayes",
        RESULTS_DIR / "structured_filter" / "empirical" / "full" / "episodes.csv",
        "structured_success",
        "structured_violation",
    ),
    (
        "GRU-MAP",
        RESULTS_DIR / "learned_estimator" / "full" / "episodes.csv",
        "learned_success",
        "learned_violation",
    ),
    (
        "GRU+Agg",
        RESULTS_DIR / "learned_aggregation" / "full" / "episodes.csv",
        "aggregation_success",
        "aggregation_violation",
    ),
    (
        "GRU+DAgger",
        RESULTS_DIR / "dagger" / "full" / "finetuned" / "episodes.csv",
        "learned_success",
        "learned_violation",
    ),
    (
        "Residual Distillation",
        RESULTS_DIR / "distillation" / "full" / "episodes.csv",
        "distilled_success",
        "distilled_violation",
    ),
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--num-episodes", type=int, default=16)
    p.add_argument("--key-base", type=int, default=200)
    p.add_argument("--noise-levels", type=float, nargs="+", default=list(DEFAULT_NOISE))
    p.add_argument(
        "--formula-indices", type=int, nargs="+", default=list(DEFAULT_FORMULAS)
    )
    p.add_argument("--model-seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    p.add_argument(
        "--episodes-out",
        type=Path,
        default=RESULTS_DIR / "unified_phase1_on_phase2_keys_episodes.csv",
    )
    p.add_argument(
        "--summary-out",
        type=Path,
        default=RESULTS_DIR / "unified_phase1_phase2_summary.csv",
    )
    p.add_argument(
        "--summary-only",
        action="store_true",
        help="Recompute summary CSV and Markdown tables from existing --episodes-out",
    )
    args = p.parse_args()
    if 5 in args.formula_indices:
        p.error("Formula 5 contains epsilon transitions and is excluded.")
    args.noise_levels = sorted(set(args.noise_levels))
    if 0.0 not in args.noise_levels:
        p.error("Include p=0.0 for the zero-noise parity gate.")
    return args


def build_env_and_agent(kind: str, alpha: float | None, base_env, base_agent, p: float):
    if kind == "hard":
        env = VectorizeWrapper(
            NoisySemanticLDBAWrapper(base_env, noise_prob=p, overwrite_finite=True)
        )
        agent = base_agent
    elif kind == "oracle":
        env = VectorizeWrapper(
            OracleSemanticLDBAWrapper(base_env, noise_prob=p, overwrite_finite=True)
        )
        agent = base_agent
    elif kind == "bayes_map":
        env = VectorizeWrapper(
            BeliefSemanticLDBAWrapper(
                base_env, noise_prob=p, belief_mode="map", overwrite_finite=True
            )
        )
        agent = base_agent
    elif kind == "bayes_weighted":
        env = VectorizeWrapper(
            BeliefSemanticLDBAWrapper(
                base_env, noise_prob=p, belief_mode="weighted", overwrite_finite=True
            )
        )
        agent = base_agent
    elif kind == "mixture":
        assert alpha is not None
        env = VectorizeWrapper(
            PolicyMixtureWrapper(base_env, noise_prob=p, overwrite_finite=True)
        )
        agent = PolicyMixtureAgent(base_agent, alpha=alpha)
    else:
        raise ValueError(f"Unknown Phase 1 method kind: {kind}")
    return env, agent


def phase2_run_key(key_base: int, seed: int, formula_idx: int, p: float) -> jax.Array:
    key = jax.random.fold_in(jax.random.key(key_base), int(seed))
    key = jax.random.fold_in(key, int(formula_idx))
    return jax.random.fold_in(key, int(round(p * 1_000_000)))


def _load_agents(
    cfg, base_env, env_params, model_seeds: list[int]
) -> dict[int, object]:
    _, model_key = jax.random.split(jax.random.key(0))
    models, all_seeds = load_batched_actor_critic(
        cfg, base_env, env_params, key=model_key
    )
    all_seeds = [int(s) for s in all_seeds]
    if set(model_seeds) - set(all_seeds):
        raise ValueError(f"Requested seeds {model_seeds} missing from {all_seeds}")

    params_all, static = eqx.partition(models, eqx.is_array)
    return {
        seed: hydra.utils.instantiate(
            cfg.alg.agent,
            eqx.combine(
                jax.tree.map(lambda x, i=all_seeds.index(seed): x[i], params_all),
                static,
            ),
        )
        for seed in model_seeds
    }


def evaluate_phase1(args: argparse.Namespace) -> pd.DataFrame:
    with initialize(version_base="1.3", config_path="../../conf"):
        cfg = compose(
            config_name="eval",
            overrides=[
                "alg=sem_ltl",
                "env=letter_world",
                "task_set=finite",
                "run=pretrained",
                f"eval.num_episodes={args.num_episodes}",
            ],
        )

    all_formulas = list(cfg.formulas)
    formula_strings = [str(all_formulas[i]) for i in args.formula_indices]

    base_env, env_params = jaxolotl.make(cfg.env.name, reset_source="test")
    base_env = TimeLimitWrapper(base_env)
    formulas = preprocess_formulas(formula_strings, base_env)
    if np.any(np.asarray(formulas.epsilon_transitions) >= 0):
        raise ValueError("Selected formulas unexpectedly contain epsilon transitions.")

    deterministic = bool(cfg.eval.deterministic)
    evaluator = Evaluator(
        num_episodes=args.num_episodes,
        discount=float(cfg.eval.discount),
        return_trajs=False,
        return_disagreement=True,
    )
    agents_by_seed = _load_agents(cfg, base_env, env_params, args.model_seeds)

    shape = (len(args.model_seeds), len(args.formula_indices), args.num_episodes)
    episode_rows: list[dict] = []
    p0_arrays: dict[str, dict[str, np.ndarray]] = {}

    for method_name, kind, alpha in PHASE1_METHODS:
        t_method = time.monotonic()
        p0_store = (
            {
                k: np.zeros(shape, dtype=np.float64)
                for k in (
                    "success",
                    "returns",
                    "violations",
                    "lengths",
                    "disagreements",
                )
            }
            if 0.0 in args.noise_levels
            else None
        )

        for p in args.noise_levels:
            t_p = time.monotonic()
            p_succ = []
            for s_idx, seed in enumerate(args.model_seeds):
                env, agent = build_env_and_agent(
                    kind, alpha, base_env, agents_by_seed[seed], p
                )
                for f_idx, formula_idx in enumerate(args.formula_indices):
                    task = jax.tree.map(lambda x, j=f_idx: x[j], formulas)
                    key = phase2_run_key(args.key_base, seed, formula_idx, p)
                    returns, _, lengths, violations, disagreements, _ = evaluator.eval(
                        agent, deterministic, env, env_params, task, key
                    )
                    jax.block_until_ready(returns)

                    ret_np = np.asarray(returns, dtype=np.float64)
                    succ_np = (ret_np > 0).astype(np.float64)
                    viol_np = np.asarray(violations, dtype=np.float64)
                    len_np = np.asarray(lengths, dtype=np.float64)
                    dis_np = np.asarray(disagreements, dtype=np.float64)
                    p_succ.append(float(succ_np.mean()))

                    if p == 0.0 and p0_store is not None:
                        p0_store["success"][s_idx, f_idx] = succ_np
                        p0_store["returns"][s_idx, f_idx] = ret_np
                        p0_store["violations"][s_idx, f_idx] = viol_np
                        p0_store["lengths"][s_idx, f_idx] = len_np
                        p0_store["disagreements"][s_idx, f_idx] = dis_np

                    for ep in range(args.num_episodes):
                        episode_rows.append(
                            {
                                "method": method_name,
                                "noise_prob": float(p),
                                "model_seed": int(seed),
                                "formula_idx": int(formula_idx),
                                "episode": int(ep),
                                "success": int(succ_np[ep]),
                                "violation": int(viol_np[ep]),
                                "length": int(len_np[ep]),
                                "disagreement": int(dis_np[ep]),
                                "return": float(ret_np[ep]),
                            }
                        )
            LOG.info(
                "%-32s p=%.2f success=%.4f [%.1fs]",
                method_name,
                p,
                float(np.mean(p_succ)),
                time.monotonic() - t_p,
            )

        if p0_store is not None:
            check_evaluation_arrays(
                p0_store["returns"],
                p0_store["violations"],
                p0_store["lengths"],
                p0_store["disagreements"],
                shape,
            )
            p0_arrays[method_name] = p0_store
            if method_name != "Hard baseline":
                # Oracle masks perceived disagreement to 0 at p=0 (also 0 for Hard),
                # so all observable fields match Hard bit-exactly at p=0.
                assert_zero_noise_parity(
                    p0_arrays["Hard baseline"], p0_store, method_name
                )
                LOG.info("PASS p=0 parity: %-32s == Hard baseline", method_name)
        LOG.info("Finished %-32s in %.1fs", method_name, time.monotonic() - t_method)

    df = pd.DataFrame(episode_rows)
    args.episodes_out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.episodes_out, index=False)
    LOG.info("Saved Phase 1 unified episodes to %s", args.episodes_out)
    return df


def verify_phase2_hard_parity(phase1_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Load Phase 2 CSVs and verify exact episode-level match with Hard on seeds 7-9."""
    hard_79 = phase1_df[
        (phase1_df["method"] == "Hard baseline")
        & (phase1_df["model_seed"].isin(HELDOUT_SEEDS))
    ][KEYS + ["success", "violation", "length"]].copy()

    # Check exact hard baseline means reported in Phase 2 (0.8449, 0.7593, 0.5602).
    means = hard_79.groupby("noise_prob")["success"].mean()
    expected = {
        0.0: 0.8449074074074074,
        0.1: 0.7592592592592593,
        0.3: 0.5601851851851852,
    }
    for p, exp in expected.items():
        got = float(means[p])
        if abs(got - exp) > 1e-12:
            raise AssertionError(
                f"Hard baseline on seeds 7-9 at p={p} is {got:.6f}, expected {exp:.6f}"
            )
    LOG.info(
        "PASS Hard baseline reproduction on seeds 7-9: p=0.0=%.4f, p=0.10=%.4f, p=0.30=%.4f",
        means[0.0],
        means[0.1],
        means[0.3],
    )

    phase2_dfs: dict[str, pd.DataFrame] = {}
    for method_name, path, s_col, v_col in PHASE2_SOURCES:
        raw = pd.read_csv(path)
        if "hard_success" in raw.columns:
            merged = hard_79.merge(raw, on=KEYS)
            if (
                len(merged) != len(hard_79)
                or not (merged["success"] == merged["hard_success"]).all()
            ):
                raise AssertionError(
                    f"Phase 2 hard_success mismatch against newly run Hard in {path}"
                )
        if method_name == "Residual Distillation":
            dagger_df = phase2_dfs["GRU+DAgger"]
            m = dagger_df.merge(raw, on=KEYS)
            if len(m) != len(raw) or not (m["success"] == m["baseline_success"]).all():
                raise AssertionError(
                    f"Residual Distillation baseline_success mismatch vs GRU+DAgger in {path}"
                )
        phase2_dfs[method_name] = raw[KEYS + [s_col, v_col]].rename(
            columns={s_col: "success", v_col: "violation"}
        )

    LOG.info("PASS Phase 2 episode-level hard parity across all 5 Phase 2 datasets.")
    return phase2_dfs


def compute_cohort_rows(
    cohort: str,
    seeds: tuple[int, ...],
    methods: list[tuple[str, str, pd.DataFrame]],
    hard_df: pd.DataFrame,
    noise_levels: list[float],
) -> list[dict]:
    n_seeds = len(seeds)
    df_t = n_seeds - 1
    t_crit = float(student_t.ppf(0.975, df_t))

    hard_sub = hard_df[hard_df["model_seed"].isin(seeds)]
    hard_seed_means = hard_sub.groupby(["noise_prob", "model_seed"])["success"].mean()

    rows: list[dict] = []
    for phase, method_name, df in methods:
        sub = df[df["model_seed"].isin(seeds)]
        if sorted(sub["model_seed"].unique().tolist()) != list(seeds):
            raise ValueError(
                f"{method_name} seeds {sorted(sub['model_seed'].unique())} != expected {list(seeds)}"
            )
        merged = sub.merge(
            hard_sub[KEYS + ["success"]].rename(columns={"success": "hard_success"}),
            on=KEYS,
        )
        if len(merged) != len(hard_sub):
            raise AssertionError(
                f"Episode key mismatch for {method_name} in {cohort}: {len(merged)} vs {len(hard_sub)}"
            )

        for p in noise_levels:
            mp = merged[merged["noise_prob"] == p]
            seed_succ = (
                mp.groupby("model_seed")["success"].mean().reindex(seeds).to_numpy()
            )
            seed_viol = (
                mp.groupby("model_seed")["violation"].mean().reindex(seeds).to_numpy()
            )
            hard_s = hard_seed_means.loc[p].reindex(seeds).to_numpy()
            deltas = (seed_succ - hard_s) * 100.0  # percentage points

            mean_succ_pct = float(seed_succ.mean() * 100.0)
            mean_viol_pct = float(seed_viol.mean() * 100.0)
            hard_pct = float(hard_s.mean() * 100.0)
            delta_mean = float(deltas.mean())
            delta_se = (
                float(deltas.std(ddof=1) / math.sqrt(n_seeds)) if n_seeds > 1 else 0.0
            )
            half_width = t_crit * delta_se
            rows.append(
                {
                    "cohort": cohort,
                    "phase": phase,
                    "method": method_name,
                    "noise_prob": float(p),
                    "n_seeds": n_seeds,
                    "df": df_t,
                    "t_crit": round(t_crit, 4),
                    "success_mean": float(seed_succ.mean()),
                    "success_pct": mean_succ_pct,
                    "violation_mean": float(seed_viol.mean()),
                    "violation_pct": mean_viol_pct,
                    "hard_baseline_pct": hard_pct,
                    "delta_pp": delta_mean,
                    "delta_se_pp": delta_se,
                    "ci_low_pp": delta_mean - half_width,
                    "ci_high_pp": delta_mean + half_width,
                    "per_seed_deltas_pp": " ".join(f"{d:+.2f}" for d in deltas),
                }
            )
    return rows


def print_markdown_table(summary_df: pd.DataFrame, cohort: str, title: str) -> None:
    sub = summary_df[summary_df["cohort"] == cohort]
    n_seeds = int(sub["n_seeds"].iloc[0])
    df_t = int(sub["df"].iloc[0])
    t_crit = float(sub["t_crit"].iloc[0])
    print(f"\n### {title} (`n={n_seeds}` seeds, `df={df_t}`, `t_crit={t_crit:.3f}`)\n")
    print(
        "| Phase | Method | p=0.00 Success | p=0.10 Success | p=0.10 Δ vs Hard (95% CI) | p=0.30 Success | p=0.30 Δ vs Hard (95% CI) |"
    )
    print("|---|---|---:|---:|---:|---:|---:|")

    # Preserve method insertion order within cohort
    methods = list(dict.fromkeys(zip(sub["phase"], sub["method"], strict=True)))
    for phase, method in methods:
        m = sub[sub["method"] == method].set_index("noise_prob")
        s0 = f"{m.loc[0.0, 'success_pct']:.2f}%"
        s1 = f"{m.loc[0.1, 'success_pct']:.2f}%"
        s3 = f"{m.loc[0.3, 'success_pct']:.2f}%"
        if method == "Hard baseline":
            d1 = "0.00 (ref)"
            d3 = "0.00 (ref)"
        else:
            d1 = f"{m.loc[0.1, 'delta_pp']:+.2f} pp [{m.loc[0.1, 'ci_low_pp']:+.2f}, {m.loc[0.1, 'ci_high_pp']:+.2f}]"
            d3 = f"{m.loc[0.3, 'delta_pp']:+.2f} pp [{m.loc[0.3, 'ci_low_pp']:+.2f}, {m.loc[0.3, 'ci_high_pp']:+.2f}]"
        print(f"| {phase} | {method} | {s0} | {s1} | {d1} | {s3} | {d3} |")


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO, format="[%(asctime)s %(levelname)s] %(message)s"
    )

    if args.summary_only:
        phase1_df = pd.read_csv(args.episodes_out)
    else:
        phase1_df = evaluate_phase1(args)

    phase2_dfs = verify_phase2_hard_parity(phase1_df)

    hard_df = phase1_df[phase1_df["method"] == "Hard baseline"][
        KEYS + ["success", "violation"]
    ]
    phase1_entries = [
        (
            "Phase 1",
            name,
            phase1_df[phase1_df["method"] == name][KEYS + ["success", "violation"]],
        )
        for name, _, _ in PHASE1_METHODS
    ]
    phase2_entries = [("Phase 2", name, df) for name, df in phase2_dfs.items()]

    rows_3 = compute_cohort_rows(
        "heldout_3seeds",
        HELDOUT_SEEDS,
        phase1_entries + phase2_entries,
        hard_df,
        args.noise_levels,
    )
    rows_10 = compute_cohort_rows(
        "all_10seeds",
        tuple(args.model_seeds),
        phase1_entries,
        hard_df,
        args.noise_levels,
    )

    summary_df = pd.DataFrame(rows_3 + rows_10)
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(args.summary_out, index=False)
    LOG.info("Saved unified summary CSV to %s", args.summary_out)

    print_markdown_table(
        summary_df,
        "heldout_3seeds",
        "Unified Phase 1 + Phase 2 Comparison (Held-out Seeds 7–9, Phase 2 key(200) schedule)",
    )
    print_markdown_table(
        summary_df,
        "all_10seeds",
        "Phase 1 Training-Free Methods (All 10 Seeds 0–9, Phase 2 key(200) schedule)",
    )


if __name__ == "__main__":
    main()
