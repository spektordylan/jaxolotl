"""Phase 3: fine-tune pretrained SemLTL actors with PPO under proposition noise.

Asymmetric actor-critic:
  * actor  - the pretrained SemLTL actor, conditioned on the deployable monitor's
             state estimate (hard noisy monitor, or the learned GRU-MAP tracker);
  * critic - the pretrained critic MLP, conditioned on the TRUE automaton state
             (training only; ``--symmetric-critic`` gives the ablation).

Training uses the 9 epsilon-free evaluation formulas (the same formulas the Phase 2
GRU trackers were trained on) and the *train* layout pool. Evaluation
(``run_asymmetric_ppo_eval.py``) uses the *test* layout pool.

Run under the lid guard, e.g.:
    local/guarded.sh <name> pixi run python experiments/belief_semltl/train_asymmetric_ppo.py ...

Smoke test:
    JAX_PLATFORMS=cpu pixi run python experiments/belief_semltl/train_asymmetric_ppo.py --smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hydra import compose, initialize

import jaxolotl
from experiments.belief_semltl.asymmetric_ppo import AsymmetricFineTunePPO
from experiments.belief_semltl.learned_tracker_wrapper import LearnedTrackerWrapper
from experiments.belief_semltl.run_learned_estimator import load_estimator
from jaxolotl import eqx_utils
from jaxolotl.alg.curriculum.curriculum import (
    Curriculum,
    RandomCurriculumStage,
    Sampler,
)
from jaxolotl.alg.curriculum.curriculum_manager import CurriculumManager
from jaxolotl.alg.curriculum.wrapper import CurriculumWrapper
from jaxolotl.alg.sem_ltl.batching import SemanticLDBABatcher
from jaxolotl.alg.sem_ltl.model.asymmetric_model import AsymmetricSemLTLModel
from jaxolotl.alg.sem_ltl.wrappers.asymmetric_noisy_ldba_wrapper import (
    AsymmetricNoisyLDBAWrapper,
)
from jaxolotl.alg.sem_ltl.wrappers.noisy_semantic_ldba_wrapper import (
    NoisySemanticLDBAWrapper,
)
from jaxolotl.environments.wrappers import (
    AutoResetWrapper,
    LogWrapper,
    VectorizeWrapper,
)
from jaxolotl.environments.wrappers.auto_reset_wrapper import ResetStrategy
from jaxolotl.environments.wrappers.normalize_reward_wrapper import (
    NormalizeRewardWrapper,
)
from jaxolotl.environments.wrappers.time_limit_wrapper import TimeLimitWrapper
from jaxolotl.eval.utils import load_batched_actor_critic

LOG = logging.getLogger("asymmetric_ppo")
DEFAULT_FORMULAS = (0, 1, 2, 3, 4, 6, 7, 8, 9)
GRU_PATH = REPO_ROOT / "experiments/belief_semltl/models/full/learned_estimator.eqx"
RUNS_ROOT = REPO_ROOT / "experiments/belief_semltl/results/asymmetric_ppo/training_runs"


class CyclingFormulaSampler(Sampler[str]):
    """Returns the formulas in order, so a curriculum of len(formulas) samples
    holds each formula exactly once (uniform sampling at reset)."""

    def __init__(self, formulas: list[str]):
        self.formulas = list(formulas)
        self.index = 0

    def sample(self, rng) -> str:
        del rng
        formula = self.formulas[self.index % len(self.formulas)]
        self.index += 1
        return formula


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=False, help="run folder name under training_runs/")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--model-seeds", type=int, nargs="+", default=[7, 8, 9])
    p.add_argument("--monitor", choices=["hard", "gru"], default="hard")
    p.add_argument("--tracker-path", type=Path, default=GRU_PATH)
    p.add_argument("--noise-levels", type=float, nargs="+", default=[0.0, 0.1, 0.3])
    p.add_argument("--symmetric-critic", action="store_true")
    p.add_argument(
        "--formula-indices", type=int, nargs="+", default=list(DEFAULT_FORMULAS)
    )
    p.add_argument("--total-timesteps", type=float, default=3e6)
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--num-steps", type=int, default=128)
    p.add_argument("--num-minibatches", type=int, default=8)
    p.add_argument("--update-epochs", type=int, default=8)
    p.add_argument("--actor-lr", type=float, default=5e-5)
    p.add_argument("--critic-lr", type=float, default=3e-4)
    p.add_argument("--clip-eps", type=float, default=0.1)
    p.add_argument(
        "--ent-coef", type=float, default=None, help="default: pretraining value"
    )
    p.add_argument("--warmup-frac", type=float, default=0.15)
    p.add_argument(
        "--train-env-net", action="store_true", help="unfreeze the grid encoder"
    )
    p.add_argument("--save-freq", type=float, default=2.5e5)
    p.add_argument("--train-seed-offset", type=int, default=1000)
    args = p.parse_args()

    if args.smoke:
        args.model_seeds = args.model_seeds[:1]
        args.total_timesteps = 4 * args.num_envs * args.num_steps
        args.save_freq = 2 * args.num_envs * args.num_steps
        args.name = args.name or "smoke"
    if not args.name:
        p.error("--name is required (except with --smoke)")
    if 5 in args.formula_indices:
        p.error("formula 5 contains epsilon transitions and is excluded")
    args.output_dir = RUNS_ROOT / args.name
    return args


def current_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build_env(args, cfg, formulas: list[str]):
    base_env, env_params = jaxolotl.make(cfg.env.name, reset_source="train")
    base_env = TimeLimitWrapper(base_env)
    if args.monitor == "hard":
        monitor = NoisySemanticLDBAWrapper(
            base_env, noise_prob=0.0, overwrite_finite=True
        )
    else:
        estimator = load_estimator(args.tracker_path)
        monitor = LearnedTrackerWrapper(
            base_env, estimator=estimator, noise_prob=0.0, overwrite_finite=True
        )
    env = AsymmetricNoisyLDBAWrapper(
        monitor, args.noise_levels, privileged_critic=not args.symmetric_critic
    )
    curriculum = Curriculum(
        stages=[RandomCurriculumStage(CyclingFormulaSampler(formulas), threshold=None)],
        batcher=SemanticLDBABatcher(),
        env=base_env,
        num_samples=len(formulas),
    )
    env = CurriculumWrapper(env, curriculum)
    env = NormalizeRewardWrapper(env, gamma=cfg.rl_alg.gamma)
    env = AutoResetWrapper(env, reset_strategy=ResetStrategy.FULL)
    env = LogWrapper(env)
    env = VectorizeWrapper(env)
    return env, env_params, curriculum


def make_callback(noise_levels: list[float], log_path: Path, ckpt_dir: Path):
    start = time.time()

    def callback(metric, params, seed, step):
        seed, step = int(seed), int(step)
        done = np.asarray(metric["done"]).astype(bool)
        success = np.asarray(metric["success"])[done] > 0
        noise = np.asarray(metric["noise_prob"])[done]
        row = {
            "seed": seed,
            "step": step,
            "seconds": round(time.time() - start, 1),
            "episodes": int(done.sum()),
            "success": float(success.mean()) if done.any() else float("nan"),
        }
        for level in noise_levels:
            sel = np.isclose(noise, level)
            row[f"success_p{level:.2f}"] = (
                float(success[sel].mean()) if sel.any() else float("nan")
            )
        LOG.info(
            "seed %d | step %d | sps %.0f | %s",
            seed,
            step,
            step / max(row["seconds"], 1e-6),
            " ".join(f"{k}={v:.3f}" for k, v in row.items() if k.startswith("success")),
        )
        with log_path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        eqx_utils.save(
            ckpt_dir / f"model_seed{seed}_step{step}.eqx",
            params.base,
            metadata={"seed": seed, "step": step},
        )

    return callback


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO, format="[%(asctime)s %(levelname)s] %(message)s"
    )
    ckpt_dir = args.output_dir / "checkpoints"
    if args.output_dir.exists() and not args.smoke:
        if ckpt_dir.exists() and any(ckpt_dir.iterdir()):
            raise FileExistsError(
                f"Refusing to overwrite checkpoints in {args.output_dir}"
            )
        # A previous attempt died before its first checkpoint: nothing to lose.
        LOG.warning(
            "Reusing %s (no checkpoints from an earlier attempt)", args.output_dir
        )
        (args.output_dir / "train_log.csv").unlink(missing_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "train_log.csv"
    if args.smoke and log_path.exists():
        log_path.unlink()

    with initialize(version_base="1.3", config_path="../../conf"):
        cfg = compose(
            config_name="eval",
            overrides=[
                "alg=sem_ltl",
                "env=letter_world",
                "task_set=finite",
                "run=pretrained",
            ],
        )
    all_formulas = list(cfg.formulas)
    formulas = [str(all_formulas[i]) for i in args.formula_indices]

    env, env_params, curriculum = build_env(args, cfg, formulas)
    if np.any(np.asarray(curriculum.samples.epsilon_transitions) >= 0):
        raise ValueError("training formulas unexpectedly contain epsilon transitions")

    # Pretrained models, selected seeds, batched along axis 0.
    models, all_seeds = load_batched_actor_critic(
        cfg, env, env_params, key=jax.random.key(0)
    )
    all_seeds = [int(s) for s in all_seeds]
    idx = jnp.asarray([all_seeds.index(s) for s in args.model_seeds])
    n_all = len(all_seeds)
    models = jax.tree.map(
        lambda x: (
            x[idx] if eqx.is_array(x) and x.ndim >= 1 and x.shape[0] == n_all else x
        ),
        models,
    )
    models = AsymmetricSemLTLModel(base=models)

    rl = cfg.rl_alg
    steps_per_update = args.num_envs * args.num_steps
    num_updates = int(args.total_timesteps) // steps_per_update
    warmup_updates = int(round(args.warmup_frac * num_updates))
    ppo_kwargs = {
        "total_timesteps": int(args.total_timesteps),
        "num_envs": args.num_envs,
        "num_steps": args.num_steps,
        "num_minibatches": args.num_minibatches,
        "update_epochs": args.update_epochs,
        "gamma": float(rl.gamma),
        "gae_lambda": float(rl.gae_lambda),
        "clip_eps": args.clip_eps,
        "ent_coef": float(rl.ent_coef if args.ent_coef is None else args.ent_coef),
        "vf_coef": float(rl.vf_coef),
        "lr": args.actor_lr,  # unused by make_optimizer; kept for PPOConfig
        "max_grad_norm": float(rl.max_grad_norm),
        "adam_eps": float(rl.adam_eps),
    }
    manager = CurriculumManager(
        thresholds=curriculum.thresholds,
        num_envs=args.num_envs,
        window=int(cfg.curriculum.window),
        adopt_prob=float(cfg.curriculum.adopt_prob),
        min_coverage=float(cfg.curriculum.min_coverage),
    )
    algo = AsymmetricFineTunePPO(
        manager,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        warmup_updates=warmup_updates,
        freeze_env_net=not args.train_env_net,
        **ppo_kwargs,
    )

    metadata = {
        "git_revision_at_start": current_commit(),
        "args": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
        },
        "formulas": formulas,
        "ppo": ppo_kwargs,
        "num_updates": num_updates,
        "warmup_updates": warmup_updates,
        "layout_pool": "train (evaluation uses test)",
        "critic_input": "embedding of perceived state"
        if args.symmetric_critic
        else "embedding of TRUE automaton state (training only)",
        "actor_input": f"{args.monitor} monitor estimate (deployable)",
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    LOG.info("Run: %s", json.dumps(metadata["args"]))
    LOG.info(
        "updates=%d (warmup %d), steps/update=%d",
        num_updates,
        warmup_updates,
        steps_per_update,
    )

    seeds = jnp.asarray(args.model_seeds)
    keys = jax.vmap(lambda s: jax.random.key(s + args.train_seed_offset))(seeds)
    train = eqx.filter_jit(
        eqx.filter_vmap(
            algo.train, in_axes=(eqx.if_array(0), None, None, 0, None, None, 0)
        )
    )
    callback = make_callback(args.noise_levels, log_path, ckpt_dir)
    t0 = time.time()
    trained = jax.block_until_ready(
        train(models, env, env_params, keys, callback, int(args.save_freq), seeds)
    )
    LOG.info("Training finished in %.1f s", time.time() - t0)

    params, _ = eqx.partition(trained.base, eqx.is_array)
    for i, seed in enumerate(args.model_seeds):
        eqx_utils.save(
            ckpt_dir / f"model_seed{seed}_final.eqx",
            jax.tree.map(lambda x, i=i: x[i], params),
            metadata={"seed": seed, "step": "final"},
        )
    LOG.info("Saved final checkpoints to %s", ckpt_dir)


if __name__ == "__main__":
    main()
