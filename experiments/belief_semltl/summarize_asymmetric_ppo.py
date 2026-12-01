"""Summarize Phase 3 (asymmetric PPO fine-tuning) against Phase 2 references.

All inputs are key-200 evaluations on seeds 7-9, so episodes pair exactly by
(noise, seed, formula, episode) initial key. Pairs share the start state only;
trajectories diverge once the policies act differently.

Inputs:
  results/asymmetric_ppo/eval/<arm>_final_key200/episodes.csv   (this phase)
  results/dagger/full/finetuned/episodes.csv                     (Dylan, Phase 2)

    pixi run python experiments/belief_semltl/summarize_asymmetric_ppo.py
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent / "results"
EVAL = ROOT / "asymmetric_ppo" / "eval"
KEYS = ["noise_prob", "model_seed", "formula_idx", "episode"]
ARMS = {
    "asym_hard": "Fine-tuned, hard input, true-state critic (main)",
    "clean_hard": "Fine-tuned, hard input, no-noise training (control)",
    "sym_hard": "Fine-tuned, hard input, noisy-state critic (ablation)",
    "asym_dagger": "Fine-tuned, DAgger input, true-state critic",
    # Same fine-tuned actors as above, deployed with the DAgger tracker instead.
    "clean_hard_with_dagger": "No-noise fine-tuned actor, deployed with DAgger input (control for asym_dagger)",
    "asym_hard_with_dagger": "Hard-input fine-tuned actor, deployed with DAgger input",
}


def load_methods() -> dict[str, pd.DataFrame]:
    """Return {method: DataFrame[KEYS + success, violation]}."""
    out: dict[str, pd.DataFrame] = {}

    def take(df, s_col, v_col):
        return df[KEYS + [s_col, v_col]].rename(
            columns={s_col: "success", v_col: "violation"}
        )

    dagger = pd.read_csv(ROOT / "dagger/full/finetuned/episodes.csv")
    out["hard (frozen)"] = take(dagger, "hard_success", "hard_violation")
    out["DAgger GRU-MAP (frozen)"] = take(
        dagger, "learned_success", "learned_violation"
    )
    for arm in ARMS:
        path = EVAL / f"{arm}_final_key200" / "episodes.csv"
        if not path.exists():
            print(f"[missing] {path}")
            continue
        df = pd.read_csv(path)
        if (df["step"].astype(str) != "final").any():
            raise ValueError(f"{path}: expected only the final checkpoint")
        out[arm] = take(df, "ft_success", "ft_violation")
        # Sanity: the pretrained rows of this eval must equal Phase 2's references.
        ref = "DAgger GRU-MAP (frozen)" if "dagger" in arm else "hard (frozen)"
        base = take(df, "base_success", "base_violation").merge(
            out[ref], on=KEYS, suffixes=("", "_ref")
        )
        if len(base) != len(df) or not (base.success == base.success_ref).all():
            raise AssertionError(
                f"{arm}: pretrained rows differ from Phase 2 {ref} episodes"
            )
    return out


def seed_means(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df.groupby(["noise_prob", "model_seed"])[col].mean().unstack()


def paired(
    a: pd.DataFrame, b: pd.DataFrame, col: str, p: float
) -> tuple[float, float, float, list[float]]:
    """Mean over seeds of (a - b) and a 95% t interval (n = seeds)."""
    m = a.merge(b, on=KEYS, suffixes=("_a", "_b"))
    m = m[m.noise_prob == p]
    d = m.groupby("model_seed").apply(
        lambda g: (g[f"{col}_a"] - g[f"{col}_b"]).mean(), include_groups=False
    )
    v = d.to_numpy()
    mean = float(v.mean())
    half = (
        stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))
        if len(v) > 1
        else float("nan")
    )
    return mean, mean - half, mean + half, [float(x) for x in v]


def main() -> None:
    methods = load_methods()
    noise = sorted(next(iter(methods.values())).noise_prob.unique())

    print("Success rate (mean over seeds 7-9; 9 formulas x 16 episodes per seed)\n")
    print(f"{'method':<28}" + "".join(f"{f'p={p:.2f}':>10}" for p in noise))
    for name, df in methods.items():
        sm = seed_means(df, "success").mean(axis=1)
        print(f"{name:<28}" + "".join(f"{sm[p]:>10.4f}" for p in noise))

    contrasts = [
        ("asym_hard", "hard (frozen)"),
        ("asym_hard", "clean_hard"),
        ("asym_hard", "sym_hard"),
        ("asym_hard", "DAgger GRU-MAP (frozen)"),
        ("clean_hard", "hard (frozen)"),
        ("asym_dagger", "DAgger GRU-MAP (frozen)"),
        ("asym_dagger", "asym_hard"),
        ("asym_dagger", "clean_hard_with_dagger"),
        ("asym_dagger", "asym_hard_with_dagger"),
        ("clean_hard_with_dagger", "DAgger GRU-MAP (frozen)"),
    ]
    rows = []
    print(
        "\nPaired success differences, percentage points (95% t CI over 3 seeds; per-seed values)\n"
    )
    for a, b in contrasts:
        if a not in methods or b not in methods:
            continue
        for p in noise:
            for col in ("success", "violation"):
                mean, lo, hi, per = paired(methods[a], methods[b], col, p)
                rows.append(
                    {
                        "a": a,
                        "b": b,
                        "noise_prob": p,
                        "metric": col,
                        "diff": mean,
                        "ci_low": lo,
                        "ci_high": hi,
                        "per_seed": " ".join(f"{x:+.4f}" for x in per),
                    }
                )
                if col == "success":
                    print(
                        f"{a:>12} - {b:<26} p={p:.2f}: {100 * mean:+6.2f} pp  [{100 * lo:+6.2f}, {100 * hi:+6.2f}]  "
                        f"({' '.join(f'{100 * x:+.1f}' for x in per)})"
                    )
    out = EVAL / "summary_final_key200.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
