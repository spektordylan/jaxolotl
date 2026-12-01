"""Evaluate Phase 3 fine-tuned SemLTL actors against their pretrained versions.

Uses the Phase 2 evaluator unchanged (``rollout_hard`` / ``rollout_learned`` from
``run_learned_estimator.py``): test layout pool, 9 epsilon-free formulas, 16 episodes,
run keys ``key(key_base)`` folded with (model seed, formula, noise). With
``--key-base 200`` (default) the pretrained rows reproduce Phase 2's hard / GRU-MAP
episodes exactly, so the fine-tuned rows are directly comparable to Phase 2 tables.

The fine-tuned actor gets exactly the observation the pretrained actor gets: the
plain monitor's output. There is no critic embedding at evaluation time.

Several checkpoints of one run can be evaluated in one process (``--steps``).
Use a different ``--key-base`` (e.g. 300) for checkpoint curves, and keep 200 for
the final, pre-specified checkpoint only.

    JAX_PLATFORMS=cpu pixi run python experiments/belief_semltl/run_asymmetric_ppo_eval.py \
        --run asym_hard --steps final --output-dir .../eval_final
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import equinox as eqx
import hydra
import jax
import numpy as np
from hydra import compose, initialize
from scipy import stats

import jaxolotl
from experiments.belief_semltl.learned_tracker_wrapper import LearnedTrackerWrapper
from experiments.belief_semltl.run_learned_estimator import (
    load_estimator,
    rollout_hard,
    rollout_learned,
)
from jaxolotl import eqx_utils
from jaxolotl.alg.sem_ltl.batching import preprocess_formulas
from jaxolotl.alg.sem_ltl.wrappers.noisy_semantic_ldba_wrapper import (
    NoisySemanticLDBAWrapper,
)
from jaxolotl.environments.wrappers.time_limit_wrapper import TimeLimitWrapper
from jaxolotl.environments.wrappers.vectorize_wrapper import VectorizeWrapper
from jaxolotl.eval.utils import load_batched_actor_critic

LOG = logging.getLogger("asymmetric_ppo_eval")
RUNS_ROOT = REPO_ROOT / "experiments/belief_semltl/results/asymmetric_ppo/training_runs"
GRU_PATH = REPO_ROOT / "experiments/belief_semltl/models/full/learned_estimator.eqx"
DEFAULT_FORMULAS = (0, 1, 2, 3, 4, 6, 7, 8, 9)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run",
        nargs="+",
        required=True,
        help="run folder name(s) under training_runs/; one folder may hold one or more seeds",
    )
    p.add_argument("--steps", nargs="+", default=["final"])
    p.add_argument(
        "--monitor",
        choices=["hard", "gru"],
        default=None,
        help="default: the monitor the run was trained with",
    )
    p.add_argument("--tracker-path", type=Path, default=None)
    p.add_argument("--model-seeds", type=int, nargs="+", default=None)
    p.add_argument("--key-base", type=int, default=200)
    p.add_argument("--num-episodes", type=int, default=16)
    p.add_argument("--noise-levels", type=float, nargs="+", default=[0.0, 0.1, 0.3])
    p.add_argument(
        "--formula-indices", type=int, nargs="+", default=list(DEFAULT_FORMULAS)
    )
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    metas = [
        json.loads((RUNS_ROOT / r / "metadata.json").read_text())["args"]
        for r in args.run
    ]
    for key in (
        "monitor",
        "noise_levels",
        "symmetric_critic",
        "total_timesteps",
        "actor_lr",
    ):
        if len({json.dumps(m[key]) for m in metas}) != 1:
            p.error(f"runs disagree on {key}; evaluate them separately")
    args.seed_to_run = {
        s: r for r, m in zip(args.run, metas, strict=True) for s in m["model_seeds"]
    }
    meta = metas[0]
    args.monitor = args.monitor or meta["monitor"]
    args.tracker_path = args.tracker_path or Path(meta.get("tracker_path") or GRU_PATH)
    args.model_seeds = args.model_seeds or sorted(args.seed_to_run)
    if 5 in args.formula_indices:
        p.error("formula 5 is excluded")
    return args


def seed_ci(values: list[float]) -> tuple[float, float, float]:
    """Mean and 95% t interval across seeds."""
    v = np.asarray(values, dtype=float)
    mean = float(v.mean())
    if len(v) < 2:
        return mean, float("nan"), float("nan")
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))
    return mean, mean - half, mean + half


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO, format="[%(asctime)s %(levelname)s] %(message)s"
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)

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
    max_steps = int(env_params.max_steps_in_episode)
    deterministic = bool(cfg.eval.deterministic)

    models, all_seeds = load_batched_actor_critic(
        cfg, base_env, env_params, key=jax.random.split(jax.random.key(0))[1]
    )
    all_seeds = [int(s) for s in all_seeds]
    params_all, static = eqx.partition(models, eqx.is_array)

    def pretrained(seed: int):
        i = all_seeds.index(seed)
        return eqx.combine(jax.tree.map(lambda x: x[i], params_all), static)

    template = jax.tree.map(lambda x: x[0], params_all)

    def finetuned(seed: int, step: str):
        path = (
            RUNS_ROOT
            / args.seed_to_run[seed]
            / "checkpoints"
            / f"model_seed{seed}_step{step}.eqx"
        )
        if step == "final":
            path = path.with_name(f"model_seed{seed}_final.eqx")
        return eqx.combine(eqx_utils.load(path, template), static)

    if args.monitor == "hard":
        rollout = rollout_hard
        make_env = lambda p: VectorizeWrapper(  # noqa: E731
            NoisySemanticLDBAWrapper(base_env, noise_prob=p, overwrite_finite=True)
        )
        state_field = "hard_correct_steps"
    else:
        estimator = load_estimator(args.tracker_path)
        rollout = rollout_learned
        make_env = lambda p: VectorizeWrapper(  # noqa: E731
            LearnedTrackerWrapper(
                base_env, estimator=estimator, noise_prob=p, overwrite_finite=True
            )
        )
        state_field = "learned_correct_steps"

    def run(model, seed, f, formula_idx, p):
        agent = hydra.utils.instantiate(cfg.alg.agent, model)
        key = jax.random.fold_in(
            jax.random.fold_in(jax.random.key(args.key_base), seed), formula_idx
        )
        key = jax.random.fold_in(key, int(round(p * 1_000_000)))
        task = jax.tree.map(lambda x: x[f], formulas)
        ep, _ = rollout(
            agent,
            make_env(p),
            env_params,
            task,
            key,
            args.num_episodes,
            max_steps,
            deterministic,
        )
        ep = jax.tree.map(np.asarray, ep)
        if not np.all(ep.completed):
            raise RuntimeError("episode exceeded max_steps")
        return ep

    rows = []
    for seed in args.model_seeds:
        base_model = pretrained(seed)
        tuned = {step: finetuned(seed, step) for step in args.steps}
        for f, formula_idx in enumerate(args.formula_indices):
            for p in args.noise_levels:
                base_ep = run(base_model, seed, f, formula_idx, p)
                for step, model in tuned.items():
                    ft_ep = run(model, seed, f, formula_idx, p)
                    for e in range(args.num_episodes):
                        rows.append(
                            {
                                "step": step,
                                "noise_prob": p,
                                "model_seed": seed,
                                "formula_idx": formula_idx,
                                "episode": e,
                                "base_success": int(base_ep.returns[e] > 0),
                                "ft_success": int(ft_ep.returns[e] > 0),
                                "base_violation": int(base_ep.violations[e]),
                                "ft_violation": int(ft_ep.violations[e]),
                                "base_steps": int(base_ep.steps[e]),
                                "ft_steps": int(ft_ep.steps[e]),
                                "base_state_accuracy": float(
                                    getattr(base_ep, state_field)[e]
                                    / max(base_ep.steps[e], 1)
                                ),
                                "ft_state_accuracy": float(
                                    getattr(ft_ep, state_field)[e]
                                    / max(ft_ep.steps[e], 1)
                                ),
                            }
                        )
                LOG.info(
                    "seed=%d formula=%d p=%.2f base=%.3f %s",
                    seed,
                    formula_idx,
                    p,
                    float(np.mean(base_ep.returns > 0)),
                    " ".join(
                        f"{s}:{np.mean([r['ft_success'] for r in rows[-args.num_episodes :]]):.3f}"
                        for s in args.steps[-1:]
                    ),
                )

    with (args.output_dir / "episodes.csv").open("x", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for step in args.steps:
        for p in args.noise_levels:
            sel = [r for r in rows if r["step"] == step and r["noise_prob"] == p]
            for metric in ("success", "violation", "state_accuracy"):
                base_seed = [
                    np.mean([r[f"base_{metric}"] for r in sel if r["model_seed"] == s])
                    for s in args.model_seeds
                ]
                ft_seed = [
                    np.mean([r[f"ft_{metric}"] for r in sel if r["model_seed"] == s])
                    for s in args.model_seeds
                ]
                diff = [b - a for a, b in zip(base_seed, ft_seed, strict=True)]
                d_mean, d_lo, d_hi = seed_ci(diff)
                summary.append(
                    {
                        "step": step,
                        "noise_prob": p,
                        "metric": metric,
                        "pretrained": float(np.mean(base_seed)),
                        "finetuned": float(np.mean(ft_seed)),
                        "diff": d_mean,
                        "diff_ci_low": d_lo,
                        "diff_ci_high": d_hi,
                        "n_seeds": len(args.model_seeds),
                        "per_seed_diff": " ".join(f"{d:+.4f}" for d in diff),
                    }
                )
    with (args.output_dir / "summary.csv").open("x", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    meta = {
        "run": args.run,
        "steps": args.steps,
        "monitor": args.monitor,
        "tracker_path": str(args.tracker_path) if args.monitor == "gru" else None,
        "model_seeds": args.model_seeds,
        "key_base": args.key_base,
        "num_episodes": args.num_episodes,
        "noise_levels": args.noise_levels,
        "formula_indices": args.formula_indices,
        "layout_pool": "test",
        "deterministic_policy": deterministic,
        "pairing": "pretrained and fine-tuned share run keys; trajectories diverge once actions differ",
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(
        f"\n{' '.join(args.run)} vs pretrained ({args.monitor} monitor, key base {args.key_base}, seeds {args.model_seeds})"
    )
    print(
        f"{'step':>10} {'p':>5} {'pretrained':>11} {'finetuned':>10} {'diff':>8}  95% seed CI"
    )
    for r in summary:
        if r["metric"] == "success":
            print(
                f"{r['step']:>10} {r['noise_prob']:5.2f} {r['pretrained']:11.4f} {r['finetuned']:10.4f} "
                f"{r['diff']:+8.4f}  [{r['diff_ci_low']:+.4f}, {r['diff_ci_high']:+.4f}]  ({r['per_seed_diff']})"
            )
    print(f"\nSaved to {args.output_dir}")


if __name__ == "__main__":
    main()
