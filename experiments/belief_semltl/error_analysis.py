"""Error analysis (report Section 5): every number and both figures, from logged CSVs only.

    pixi run python experiments/belief_semltl/error_analysis.py

Nothing is re-run. Inputs are the committed results under ``results/``:

* ``shared_trajectory/full/{steps,episodes}.csv``  hard-policy rollouts, seeds 0-9, true and
  perceived LDBA state at every step (step-level diagnostics).
* ``unified_phase1_on_phase2_keys_episodes.csv``   Hard / Oracle / Bayes / mixture outcomes on the
  Phase 2 key(200) schedule, seeds 0-9 (Table 1 uses seeds 7-9).
* ``asymmetric_ppo/eval/*_final_key200/episodes.csv``  frozen and fine-tuned actors, seeds 7-9.

Outputs (overwritten on each run):

* ``results/error_analysis/numbers.json``      every quoted number, keyed by report statement
* ``results/error_analysis/per_formula_p03.csv`` per-formula success/violation table (Figure 4)
* ``figures/terminal_trap_p03.pdf``             outcomes by worst monitor error (Figure 3)
* ``figures/per_formula_p03.pdf``               per-formula success by method (Figure 4)

Definitions
-----------
Terminal states are the accepting state ("done") and, where one exists, the rejecting sink
("failed"). They are read off the logs: the true state on the last step of a successful episode is
the accepting state, and on the last step of a violation episode the sink. A *false terminal state*
is a step where the hard monitor is in a terminal state while the true monitor is not.
Confidence intervals are two-sided 95% Student t intervals over pretrained seeds (paired).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy import stats  # noqa: E402

HERE = Path(__file__).resolve().parent
P = 0.3
EVAL_SEEDS = [7, 8, 9]
ALL_SEEDS = list(range(10))
KEY = ["noise_prob", "model_seed", "formula_idx", "episode"]

# Number of forbidden letters k that can send each formula to its sink in one step
# (the letters guarded by G! or !...U at the stage where the sink is reachable).
FORBIDDEN_K = {
    1: 1,  # (F d) & (!f U (d & F b))                    -> f
    3: 1,  # !a U (b & (!c U (d & (!e U f))))            -> a, then c, then e (one at a time)
    4: 2,  # G !(k | l) & F (a & F (e & F (i & F d)))    -> k, l
    8: 1,  # G !l & F (i & F (e & F (a & F (k & F ...))))-> l
    9: 5,  # !(b | d | f | h | j) U (l & ...)            -> b, d, f, h, j
}
ALWAYS_AVOID = [4, 8]
NAMES = {
    8: "always avoid l + 6 letters",
    4: "always avoid k, l + 4 letters",
    7: "8-letter sequence",
    9: "avoid 5 letters until l",
    1: "avoid f until d, then b",
    3: "nested until (b, d, f)",
    0: "a (c before b), and d",
    2: "3 parallel sequences",
    6: "branch on a or l",
}

HARD, TRK, TUN, ORC = "#B42828", "#2E6DB4", "#1F8A4C", "#B8963E"
INK, MUTE, LIGHT = "#1A1A1A", "#555555", "#C9CDD3"


def t_ci(values) -> list[float]:
    v = np.asarray(values, dtype=float)
    m = v.mean()
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return [round(float(m), 2), round(float(m - h), 2), round(float(m + h), 2)]


def pct(x) -> float:
    return round(float(x) * 100, 2)


# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------
def load(results: Path):
    steps = pd.read_csv(results / "shared_trajectory" / "full" / "steps.csv")
    eps = pd.read_csv(results / "shared_trajectory" / "full" / "episodes.csv")
    unified = pd.read_csv(results / "unified_phase1_on_phase2_keys_episodes.csv")
    unified["timeout"] = 1 - unified.success - unified.violation
    ev = results / "asymmetric_ppo" / "eval"
    hard = pd.read_csv(ev / "asym_hard_final_key200" / "episodes.csv")
    dagger = pd.read_csv(ev / "asym_hard_with_dagger_final_key200" / "episodes.csv")
    for d in (hard, dagger):
        d["base_timeout"] = 1 - d.base_success - d.base_violation
        d["ft_timeout"] = 1 - d.ft_success - d.ft_violation
    return steps, eps, unified, hard, dagger


def terminal_states(steps: pd.DataFrame, eps: pd.DataFrame) -> tuple[dict, dict]:
    last = steps.sort_values("timestep").groupby(KEY).tail(1)
    last = last.merge(eps[KEY + ["steps", "success", "violation"]], on=KEY)
    assert (last.timestep == last.steps).all(), (
        "last logged step must be the episode's last step"
    )
    acc = last[last.success == 1].groupby("formula_idx").true_state.unique()
    snk = last[last.violation == 1].groupby("formula_idx").true_state.unique()
    assert all(len(v) == 1 for v in acc) and all(len(v) == 1 for v in snk)
    return {int(f): int(v[0]) for f, v in acc.items()}, {
        int(f): int(v[0]) for f, v in snk.items()
    }


def annotate_steps(steps, eps, acc, snk) -> pd.DataFrame:
    s = steps.merge(eps[KEY + ["steps"]], on=KEY).sort_values(KEY + ["timestep"]).copy()
    s["acc"] = s.formula_idx.map(acc)
    s["snk"] = s.formula_idx.map(snk)  # NaN where the formula has no sink
    true_term = (s.true_state == s.acc) | (s.true_state == s.snk)
    s["h_term"] = (s.hard_state == s.acc) | (s.hard_state == s.snk)
    s["ft_done"] = (s.hard_state == s.acc) & ~true_term
    s["ft_failed"] = (s.hard_state == s.snk) & ~true_term
    s["ft"] = s.ft_done | s.ft_failed
    s["wrong"] = s.hard_correct == 0
    s["map_sink"] = s.map_state == s.snk
    s["map_ft_failed"] = s.map_sink & (s.true_state != s.snk)
    return s


def episode_table(s, eps) -> pd.DataFrame:
    e = (
        s.groupby(KEY)
        .agg(
            ft_done=("ft_done", "any"),
            ft_failed=("ft_failed", "any"),
            ft=("ft", "any"),
            wrong=("wrong", "any"),
        )
        .reset_index()
        .merge(eps[KEY + ["steps", "success", "violation"]], on=KEY)
    )
    e["timeout"] = 1 - e.success - e.violation
    e["failed"] = 1 - e.success
    # worst error per episode; a false "done" counts before a false "failed" (Figure 3)
    e["category"] = np.select(
        [e.ft_done, e.ft_failed, e.wrong],
        ["false_done", "false_failed", "nonterminal_error"],
        "never_wrong",
    )
    return e


# --------------------------------------------------------------------------------------------
# Analyses
# --------------------------------------------------------------------------------------------
def gap_split(unified) -> dict:
    x = unified[(unified.noise_prob == P) & unified.model_seed.isin(EVAL_SEEDS)]
    h, o = x[x.method == "Hard baseline"], x[x.method == "Oracle monitor"]
    cols = ["success", "violation", "timeout"]
    out = {
        "hard": {k: pct(h[k].mean()) for k in cols},
        "oracle": {k: pct(o[k].mean()) for k in cols},
    }
    out["gap_pp"] = pct(o.success.mean() - h.success.mean())
    out["gap_from_timeouts_pp"] = pct(h.timeout.mean() - o.timeout.mean())
    out["gap_from_violations_pp"] = pct(h.violation.mean() - o.violation.mean())
    return out


def false_terminal(s, e, unified) -> dict:
    out = {}
    entered = s.groupby(KEY).h_term.cummax()
    out["steps_after_first_terminal_entry"] = int(entered.sum())
    out["exits_after_entry"] = int((entered & ~s.h_term).sum())
    for seeds, tag in [(ALL_SEEDS, "10_seeds"), (EVAL_SEEDS, "seeds_7_9")]:
        x = e[(e.noise_prob == P) & e.model_seed.isin(seeds)]
        no = x[~x.ft]
        out[tag] = {
            "episodes": int(len(x)),
            "share_episodes_with_false_terminal": pct(x.ft.mean()),
            "share_of_failed_episodes": pct(x[x.failed == 1].ft.mean()),
            "share_of_timeouts": pct(x[x.timeout == 1].ft.mean()),
            "share_of_violations": pct(x[x.violation == 1].ft.mean()),
            "success_without_false_terminal": pct(no.success.mean()),
            "without_false_terminal_but_some_error": pct(no.wrong.mean()),
        }
        o = unified[
            (unified.noise_prob == P)
            & unified.model_seed.isin(seeds)
            & (unified.method == "Oracle monitor")
        ]
        out[tag]["oracle_success_same_seeds"] = pct(o.success.mean())
    x = e[e.noise_prob == P]
    cat = x.groupby("category").agg(
        n=("success", "size"),
        success=("success", "mean"),
        violation=("violation", "mean"),
        timeout=("timeout", "mean"),
    )
    cat["share"] = cat.n / len(x)
    out["figure3_categories_10_seeds"] = {
        c: {k: pct(cat.loc[c, k]) for k in ["share", "success", "violation", "timeout"]}
        for c in cat.index
    }
    # share of wrong steps (episode still running) that are false terminal states
    out["false_terminal_share_of_wrong_running_steps"] = {}
    for p in [0.1, P]:
        w = s[(s.noise_prob == p) & (s.timestep < s.steps) & s.wrong]
        out["false_terminal_share_of_wrong_running_steps"][str(p)] = pct(w.ft.mean())
    out["nonterminal_error_streaks"] = streak_outcomes(s[s.noise_prob == P])
    return out


def streak_outcomes(s) -> dict:
    """How runs of consecutive non-terminal monitor errors end."""
    counts = {"recovered": 0, "false_terminal": 0, "other_wrong": 0, "episode_end": 0}
    for _, g in s.groupby(KEY[1:], sort=False):
        ntw = (g.wrong & ~g.ft).to_numpy()
        correct = (~g.wrong).to_numpy()
        ft = g.ft.to_numpy()
        i, n = 0, len(ntw)
        while i < n:
            if not ntw[i]:
                i += 1
                continue
            j = i
            while j < n and ntw[j]:
                j += 1
            if j == n:
                counts["episode_end"] += 1
            elif correct[j]:
                counts["recovered"] += 1
            elif ft[j]:
                counts["false_terminal"] += 1
            else:
                counts["other_wrong"] += 1
            i = j
    total = sum(counts.values())
    return {k: pct(v / total) for k, v in counts.items()} | {"streaks": total}


def failure_mode_1(s, unified, snk) -> dict:
    sink_f = sorted(snk)
    nosink_f = sorted(set(NAMES) - set(snk))
    x = unified[unified.noise_prob == P]
    g = x.groupby(["method", "model_seed", "formula_idx"]).success.mean().mul(100)
    out = {"sink_formulas": sink_f, "no_sink_formulas": nosink_f}
    for fs, tag in [
        (sink_f, "map_minus_hard_sink_formulas_pp"),
        (nosink_f, "map_minus_hard_no_sink_formulas_pp"),
    ]:
        m = g.loc["Uniform-Prior Bayes (MAP)"].loc[:, fs].groupby("model_seed").mean()
        h = g.loc["Hard baseline"].loc[:, fs].groupby("model_seed").mean()
        out[tag] = t_ci(m - h)
    z = s[(s.noise_prob == P) & s.formula_idx.isin(FORBIDDEN_K)]
    entry = (
        z[z.map_sink & (z.hard_state != z.snk) & (z.true_state != z.snk)]
        .groupby(KEY)
        .timestep.min()
        .reset_index()
    )
    out["sink_drift"] = {}
    for f, k in FORBIDDEN_K.items():
        fe = entry[entry.formula_idx == f]
        out["sink_drift"][str(f)] = {
            "k": k,
            "predicted_n_star": round(np.log(2) / -np.log(1 - k * P / 12), 1),
            "observed_median_entry_step": float(fe.timestep.median())
            if len(fe)
            else None,
            "episodes_with_entry": int(len(fe)),
        }
    out["false_sink_rate_always_avoid"] = {}
    for f in ALWAYS_AVOID:
        zf = z[z.formula_idx == f].groupby(["model_seed", "episode"])
        out["false_sink_rate_always_avoid"][str(f)] = {
            "map": pct(zf.map_ft_failed.any().mean()),
            "hard": pct(zf.ft_failed.any().mean()),
        }
    return out


def per_formula(unified, hard, dagger, e) -> tuple[pd.DataFrame, dict]:
    u = unified[(unified.noise_prob == P) & unified.model_seed.isin(EVAL_SEEDS)]
    hd = hard[hard.noise_prob == P]
    dg = dagger[dagger.noise_prob == P]
    t = (
        pd.DataFrame(
            {
                "hard": hd.groupby("formula_idx").base_success.mean(),
                "gru_dagger": dg.groupby("formula_idx").base_success.mean(),
                "finetuned_gru_dagger": dg.groupby("formula_idx").ft_success.mean(),
                "oracle": u[u.method == "Oracle monitor"]
                .groupby("formula_idx")
                .success.mean(),
                "hard_violation": hd.groupby("formula_idx").base_violation.mean(),
                "finetuned_gru_dagger_violation": dg.groupby(
                    "formula_idx"
                ).ft_violation.mean(),
                "oracle_violation": u[u.method == "Oracle monitor"]
                .groupby("formula_idx")
                .violation.mean(),
            }
        )
        * 100
    )
    t["episodes"] = hd.groupby("formula_idx").size()
    t["tracker_share_of_gap_closed"] = (
        (t.gru_dagger - t.hard) / (t.oracle - t.hard) * 100
    )
    x10 = e[(e.noise_prob == P)]
    t["false_done_rate_10_seeds"] = x10.groupby("formula_idx").ft_done.mean() * 100
    t["formula"] = pd.Series(NAMES)
    t = t.round(2)
    allrow = {
        "hard": pct(hd.base_success.mean()),
        "gru_dagger": pct(dg.base_success.mean()),
        "finetuned_gru_dagger": pct(dg.ft_success.mean()),
        "oracle": pct(u[u.method == "Oracle monitor"].success.mean()),
    }
    # speed of frozen vs fine-tuned actor on the 8-letter sequence (successful episodes, p = 0)
    h0 = hard[(hard.noise_prob == 0.0) & (hard.formula_idx == 7)]
    speed = {
        "frozen_mean_steps": round(h0[h0.base_success == 1].base_steps.mean(), 1),
        "finetuned_mean_steps": round(h0[h0.ft_success == 1].ft_steps.mean(), 1),
    }
    return t, {"all_formulas": allrow, "sequence_8_letter_speed_p0": speed}


def remaining(hard, dagger) -> dict:
    def split(d, c):
        return {
            k: pct(d[f"{c}_{k}"].mean()) for k in ["success", "violation", "timeout"]
        }

    out = {
        "finetuned_gru_dagger_p0": split(dagger[dagger.noise_prob == 0.0], "ft"),
        "finetuned_gru_dagger_p03": split(dagger[dagger.noise_prob == P], "ft"),
        "frozen_hard_p03": split(hard[hard.noise_prob == P], "base"),
        "frozen_gru_dagger_p03": split(dagger[dagger.noise_prob == P], "base"),
    }
    d0, d3 = dagger[dagger.noise_prob == 0.0], dagger[dagger.noise_prob == P]
    out["drop_pp"] = pct(d0.ft_success.mean() - d3.ft_success.mean())
    out["drop_from_timeouts_pp"] = pct(d3.ft_timeout.mean() - d0.ft_timeout.mean())
    out["drop_from_violations_pp"] = pct(
        d3.ft_violation.mean() - d0.ft_violation.mean()
    )
    for col, tag in [
        ("base_timeout", "gru_dagger_minus_hard_timeout_pp"),
        ("base_violation", "gru_dagger_minus_hard_violation_pp"),
    ]:
        d = dagger[dagger.noise_prob == P].groupby("model_seed")[col].mean()
        h = hard[hard.noise_prob == P].groupby("model_seed")[col].mean()
        out[tag] = t_ci((d - h) * 100)
    return out


# --------------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------------
def style():
    for f in ["lmsans10-regular.otf", "lmsans10-bold.otf"]:
        p = Path("/usr/share/texmf/fonts/opentype/public/lm") / f
        if p.exists():
            font_manager.fontManager.addfont(str(p))
    plt.rcParams.update(
        {
            "font.family": ["Latin Modern Sans", "DejaVu Sans"],
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.edgecolor": "#BFBFBF",
            "axes.linewidth": 0.6,
            "xtick.color": MUTE,
            "ytick.color": INK,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
        }
    )


def plot_terminal_trap(cat: dict, path: Path):
    rows = [
        ("never_wrong", "Never wrong"),
        ("nonterminal_error", "Wrong, not an end state"),
        ("false_done", "Fake “task done”"),
        ("false_failed", "Fake “task failed”"),
    ]
    segs = [
        ("success", "Success", LIGHT, INK),
        ("violation", "Violation", HARD, "white"),
        ("timeout", "Timeout", TRK, "white"),
    ]
    fig, ax = plt.subplots(figsize=(3.34, 1.96))
    for i, (key, _label) in enumerate(rows):
        y, left = len(rows) - 1 - i, 0.0
        for k, _, color, tc in segs:
            v = cat[key][k]
            ax.barh(
                y,
                v,
                left=left,
                color=color,
                height=0.62,
                edgecolor="white",
                linewidth=0.8,
            )
            if v >= 11:
                ax.text(
                    left + v / 2,
                    y,
                    f"{v:.0f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=tc,
                    weight="bold",
                )
            left += v
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(
        [f"{lab}\n{cat[k]['share']:.0f}% of episodes" for k, lab in reversed(rows)],
        fontsize=7.5,
    )
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_xticklabels(["0%", "50%", "100%"], fontsize=7.5)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c, _ in segs]
    ax.legend(
        handles,
        [n for _, n, _, _ in segs],
        ncol=3,
        loc="lower right",
        bbox_to_anchor=(1.02, 1.0),
        frameon=False,
        fontsize=8,
        handlelength=1,
        columnspacing=0.8,
    )
    fig.tight_layout(pad=0.3)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_per_formula(t: pd.DataFrame, allrow: dict, path: Path):
    order = t.sort_values("hard").index.tolist()
    cols = [
        ("hard", "Hard monitor", HARD, "o"),
        ("gru_dagger", "GRU+DAgger, frozen", TRK, "s"),
        ("finetuned_gru_dagger", "Fine-tuned + GRU+DAgger", TUN, "^"),
        ("oracle", "Oracle", ORC, "D"),
    ]
    fig, ax = plt.subplots(figsize=(6.04, 2.64))
    ys = {f: len(order) - i for i, f in enumerate(order)}
    rows = [(ys[f], NAMES[f], {c: t.loc[f, c] for c, *_ in cols}) for f in order] + [
        (-0.2, "All 9 formulas", allrow)
    ]
    for y, _, vals in rows:
        v = [vals[c] for c, *_ in cols]
        ax.plot(
            [min(v), max(v)],
            [y, y],
            color="#E3E3E3",
            lw=5,
            solid_capstyle="round",
            zorder=1,
        )
        for c, _, color, m in cols:
            open_marker = m == "o"
            ax.scatter(
                vals[c],
                y,
                marker=m,
                s=46 if open_marker else 30,
                zorder=3,
                facecolors="white" if open_marker else color,
                edgecolors=color,
                linewidths=1.6 if open_marker else 0.6,
            )
    ax.axhline(0.4, color="#BFBFBF", lw=0.6)
    ax.set_yticks([y for y, *_ in rows])
    ax.set_yticklabels([n for _, n, _ in rows], fontsize=8)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_xlim(0, 101)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7.5)
    ax.set_xlabel("Task success at p = 0.3", fontsize=7.5, color=MUTE)
    ax.grid(axis="x", color="#EEEEEE", lw=0.6, zorder=0)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    # margin notes, computed from the table
    tr = {"transform": ax.get_yaxis_transform(), "fontsize": 8, "va": "center"}
    lo, hi = ys[ALWAYS_AVOID[0]], ys[ALWAYS_AVOID[1]]
    ax.plot(
        [1.03, 1.03],
        [min(lo, hi) - 0.35, max(lo, hi) + 0.35],
        transform=ax.get_yaxis_transform(),
        color=INK,
        lw=1,
        clip_on=False,
    )
    ax.text(
        1.05,
        (lo + hi) / 2,
        f"actor-limited:\nOracle ≤ {t.loc[ALWAYS_AVOID, 'oracle'].max():.0f}%",
        weight="bold",
        **tr,
    )
    f7 = t.loc[7]
    ax.text(
        1.03,
        ys[7],
        f"tracker {f7.gru_dagger - f7.hard:+.0f}, tuned {f7.finetuned_gru_dagger - f7.gru_dagger:+.0f}",
        weight="bold",
        **tr,
    )
    ax.text(
        1.03,
        ys[9],
        f"tracker: {t.loc[9, 'tracker_share_of_gap_closed']:.0f}% of gap",
        weight="bold",
        **tr,
    )
    ax.text(
        1.03,
        -0.2,
        f"tracker {allrow['gru_dagger'] - allrow['hard']:+.0f}, "
        f"tuned {allrow['finetuned_gru_dagger'] - allrow['hard']:+.0f} pp",
        **tr,
    )
    handles = [
        Line2D(
            [],
            [],
            ls="",
            marker=m,
            ms=6,
            mfc="white" if m == "o" else c,
            mec=c,
            mew=1.6 if m == "o" else 0.6,
        )
        for _, _, c, m in cols
    ]
    ax.legend(
        handles,
        [n for _, n, _, _ in cols],
        ncol=4,
        loc="lower left",
        bbox_to_anchor=(-0.32, 1.0),
        frameon=False,
        fontsize=8,
        handletextpad=0.3,
        columnspacing=1.2,
    )
    fig.subplots_adjust(left=0.27, right=0.74, top=0.9, bottom=0.17)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-dir", type=Path, default=HERE / "results")
    ap.add_argument("--out-dir", type=Path, default=HERE / "results" / "error_analysis")
    ap.add_argument("--fig-dir", type=Path, default=HERE / "figures")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    a.fig_dir.mkdir(parents=True, exist_ok=True)

    steps, eps, unified, hard, dagger = load(a.results_dir)
    acc, snk = terminal_states(steps, eps)
    s = annotate_steps(steps, eps, acc, snk)
    e = episode_table(s, eps)
    table, pf = per_formula(unified, hard, dagger, e)

    numbers = {
        "terminal_states": {"accepting": acc, "sink": snk},
        "5_1_gap_split_seeds_7_9": gap_split(unified),
        "5_1_false_terminal_states": false_terminal(s, e, unified),
        "5_1_failure_mode_1": failure_mode_1(s, unified, snk),
        "5_2_per_formula": pf,
        "5_2_remaining": remaining(hard, dagger),
    }
    (a.out_dir / "numbers.json").write_text(json.dumps(numbers, indent=1))
    table.to_csv(a.out_dir / "per_formula_p03.csv")

    style()
    plot_terminal_trap(
        numbers["5_1_false_terminal_states"]["figure3_categories_10_seeds"],
        a.fig_dir / "terminal_trap_p03.pdf",
    )
    plot_per_formula(table, pf["all_formulas"], a.fig_dir / "per_formula_p03.pdf")

    ft = numbers["5_1_false_terminal_states"]
    fm = numbers["5_1_failure_mode_1"]
    rem = numbers["5_2_remaining"]
    g = numbers["5_1_gap_split_seeds_7_9"]
    print(
        f"Gap {g['gap_pp']} pp = {g['gap_from_timeouts_pp']} timeouts + {g['gap_from_violations_pp']} violations"
    )
    print(
        f"False terminal: {ft['10_seeds']['share_episodes_with_false_terminal']}% of episodes, "
        f"{ft['10_seeds']['share_of_failed_episodes']}% of failures, {ft['10_seeds']['share_of_timeouts']}% of timeouts; "
        f"success without {ft['10_seeds']['success_without_false_terminal']}% "
        f"(Oracle {ft['10_seeds']['oracle_success_same_seeds']}%)"
    )
    print(
        f"Exits after terminal entry: {ft['exits_after_entry']} of {ft['steps_after_first_terminal_entry']} steps"
    )
    print(
        f"MAP - Hard: sink formulas {fm['map_minus_hard_sink_formulas_pp']}, "
        f"no-sink formulas {fm['map_minus_hard_no_sink_formulas_pp']}"
    )
    print(
        f"Remaining drop {rem['drop_pp']} pp, of which timeouts {rem['drop_from_timeouts_pp']} pp"
    )
    print(
        table[["formula", "hard", "gru_dagger", "finetuned_gru_dagger", "oracle"]]
        .sort_values("hard")
        .to_string()
    )
    print(
        f"Wrote {a.out_dir / 'numbers.json'}, {a.out_dir / 'per_formula_p03.csv'}, and two figures in {a.fig_dir}"
    )


if __name__ == "__main__":
    main()
