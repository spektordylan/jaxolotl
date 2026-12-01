"""Phase 3 figure: success vs fine-tuning steps (validation keys, key base 300).

pixi run python experiments/belief_semltl/plot_asymmetric_ppo.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent / "results" / "asymmetric_ppo"
ARMS = [  # fixed categorical order (validated palette, light surface)
    ("asym_hard", "Hard input, trained with noise", "#257de0"),
    ("clean_hard", "Hard input, no-noise control", "#f47230"),
    ("sym_hard", "Hard input, noisy-state critic", "#00b894"),
    ("asym_dagger", "DAgger input, trained with noise", "#f2a600"),
]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def curve(arm: str, p: float) -> tuple[list[float], list[float], float]:
    s = pd.read_csv(ROOT / "eval" / f"{arm}_curve_key300" / "summary.csv")
    s = s[(s.metric == "success") & (s.noise_prob == p)]
    base = float(s.pretrained.iloc[0])
    steps = [0.0] + [int(x) / 1e6 for x in s.step]
    return steps, [base] + list(s.finetuned), base


def main() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, p in zip(axes, (0.0, 0.3), strict=True):
        refs = {}
        for arm, label, color in ARMS:
            x, y, base = curve(arm, p)
            refs[
                "DAgger GRU-MAP, frozen" if "dagger" in arm else "Hard monitor, frozen"
            ] = base
            ax.plot(
                x,
                y,
                color=color,
                lw=2,
                marker="o",
                ms=5,
                mec="white",
                mew=1.5,
                label=label,
                zorder=3,
            )
        for name, value in refs.items():
            if p == 0.0 and name.startswith("DAgger"):
                continue  # identical to hard at p=0 (tracker bypass)
            ax.hlines(value, 0, 3.02, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
            ax.text(
                3.1,
                value,
                f"{name}\n{value:.2f}",
                color=MUTED,
                fontsize=7.5,
                va="center",
            )
        ax.set_title(f"Noise p = {p:.1f}", color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("Fine-tuning steps per seed (millions)", color=MUTED, fontsize=9)
        ax.set_xlim(-0.1, 4.3)
        ax.set_xticks([0, 0.5, 1, 1.5, 2, 2.5, 3])
        ax.grid(axis="y", color=GRID, lw=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8)
    axes[0].set_ylabel("Task success (seeds 7–9, mean)", color=MUTED, fontsize=9)
    axes[0].set_ylim(0.55, 1.0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=8.5,
        labelcolor=TEXT,
    )
    fig.suptitle(
        "Phase 3: PPO fine-tuning of the SemLTL actor (validation keys)",
        color=TEXT,
        fontsize=12,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    out = ROOT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"success_vs_steps.{ext}", dpi=200)
    print(f"Saved {out}/success_vs_steps.png/.pdf")


if __name__ == "__main__":
    main()
