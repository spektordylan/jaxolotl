"""Phase 3 figure: success vs fine-tuning steps (validation keys, key base 300).

pixi run python experiments/belief_semltl/plot_asymmetric_ppo.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent / "results" / "asymmetric_ppo"
ARMS = [  # Okabe-Ito colorblind-safe palette & distinct markers
    ("asym_dagger", "GRU+DAgger (asymmetric)", "#E69F00", "o", "-"),
    ("asym_hard", "Hard (asymmetric)", "#0072B2", "s", "-"),
    ("sym_hard", "Hard (symmetric)", "#009E73", "^", "-"),
    ("clean_hard", "Hard (exact-trained)", "#D55E00", "D", "--"),
]
SPINE_COLOR = "#333333"
GRID_COLOR = "#dddddd"
REF_COLOR = "#666666"
REF_TEXT_COLOR = "#555555"


def curve(
    arm: str, p: float
) -> tuple[list[float], list[float], list[float], float]:
    ep = pd.read_csv(ROOT / "eval" / f"{arm}_curve_key300" / "episodes.csv")
    sub = ep[ep.noise_prob == p]

    # Step 0 (pretrained): compute per-seed means and SEM across seeds [7, 8, 9]
    first_step = sub["step"].iloc[0]
    base_seeds = (
        sub[sub["step"] == first_step]
        .groupby("model_seed")["base_success"]
        .mean()
        .to_numpy(dtype=float)
        * 100.0
    )
    base_mean = float(base_seeds.mean())
    base_sem = float(base_seeds.std(ddof=1) / np.sqrt(len(base_seeds)))

    # Fine-tuning checkpoints: per-seed means and SEM at each step
    ft_by_seed = (
        sub.groupby(["step", "model_seed"])["ft_success"].mean().unstack() * 100.0
    )
    ft_by_seed = ft_by_seed.sort_index()
    ft_mean = ft_by_seed.mean(axis=1).to_numpy(dtype=float)
    ft_sem = (
        ft_by_seed.std(axis=1, ddof=1) / np.sqrt(ft_by_seed.shape[1])
    ).to_numpy(dtype=float)

    steps = [0.0] + [int(x) / 1e6 for x in ft_by_seed.index]
    means = [base_mean] + ft_mean.tolist()
    sems = [base_sem] + ft_sem.tolist()
    return steps, means, sems, base_mean


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.labelsize": 9,
            "axes.titlesize": 9.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.75), sharey=True)
    panels = [(0.0, "(a) Exact ($p = 0.00$)"), (0.3, "(b) Noisy ($p = 0.30$)")]

    for ax, (p, title) in zip(axes, panels, strict=True):
        ax.set_axisbelow(True)
        refs: dict[str, float] = {}
        for arm, label, color, marker, ls in ARMS:
            x, y, sem, base = curve(arm, p)
            y_arr = np.asarray(y, dtype=float)
            sem_arr = np.asarray(sem, dtype=float)
            print(
                f"p={p:.2f} | {arm:11s} | min_sem={sem_arr.min():.3f}% "
                f"| max_sem={sem_arr.max():.3f}% | steps_sem={[round(float(s), 2) for s in sem_arr]}"
            )

            key = "Frozen GRU+DAgger" if "dagger" in arm else "Frozen Hard"
            refs[key] = base

            ax.fill_between(
                x,
                y_arr - sem_arr,
                y_arr + sem_arr,
                color=color,
                alpha=0.15,
                linewidth=0,
                zorder=2,
            )
            ax.plot(
                x,
                y,
                color=color,
                linestyle=ls,
                linewidth=1.8,
                marker=marker,
                markersize=4.5,
                markeredgecolor="white",
                markeredgewidth=0.7,
                label=label,
                zorder=3,
            )

        for name, value in refs.items():
            if p == 0.0 and name == "Frozen GRU+DAgger":
                continue  # identical to Frozen Hard at p = 0.00
            ax.hlines(
                value,
                0.0,
                3.02,
                color=REF_COLOR,
                linewidth=0.9,
                linestyle="--",
                alpha=0.8,
                zorder=1,
            )
            if name == "Frozen Hard":
                ax.text(
                    3.02,
                    value - 0.7,
                    f"{name} ({value:.1f}%)",
                    color=REF_TEXT_COLOR,
                    fontsize=7.0,
                    ha="right",
                    va="top",
                    zorder=4,
                )
            else:
                ax.annotate(
                    f"{name} ({value:.1f}%)",
                    xy=(0.02, value),
                    xytext=(0.15, 85.5),
                    color=REF_TEXT_COLOR,
                    fontsize=7.0,
                    ha="left",
                    va="center",
                    arrowprops={
                        "arrowstyle": "-",
                        "color": "#777777",
                        "lw": 0.7,
                        "shrinkA": 2,
                        "shrinkB": 1,
                    },
                    zorder=4,
                )

        ax.set_title(title, pad=6, loc="center")
        ax.set_xlim(-0.1, 3.18)
        ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
        ax.set_ylim(55, 100)
        ax.set_yticks([55, 60, 65, 70, 75, 80, 85, 90, 95, 100])
        ax.grid(
            axis="y",
            color=GRID_COLOR,
            linewidth=0.5,
            alpha=0.7,
            zorder=0,
        )

        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_linewidth(0.8)
            ax.spines[side].set_color(SPINE_COLOR)
        ax.tick_params(colors=SPINE_COLOR, width=0.8, length=3)

    axes[0].set_ylabel("Task Success (%)", labelpad=4)

    fig.tight_layout(w_pad=1.6)
    pos = axes[0].get_position()
    fig.supxlabel(
        "Fine-tuning steps per seed (M)",
        fontsize=9,
        y=pos.y0 - 0.125,
        va="top",
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, pos.y0 - 0.21),
        ncol=2,
        frameon=False,
        columnspacing=1.6,
        handlelength=2.2,
    )
    out = ROOT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out / "success_vs_steps.pdf",
        bbox_inches="tight",
        pad_inches=0.03,
    )
    fig.savefig(
        out / "success_vs_steps.png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.03,
    )
    plt.close(fig)
    print(f"Saved {out}/success_vs_steps.png/.pdf")


if __name__ == "__main__":
    main()
