"""Write results/scaling/REPORT.md from the scaling-study CSVs (no new episodes run)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT = ROOT_DIR / "results" / "scaling"


def _table(frame: pd.DataFrame, digits: int = 3) -> str:
    frame = frame.round(digits)
    head = "| " + " | ".join(map(str, frame.columns)) + " |"
    rule = "|" + "---|" * len(frame.columns)
    body = ["| " + " | ".join(map(str, row)) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([head, rule, *body])


def _training_table() -> pd.DataFrame:
    rows = []
    for path in sorted((OUT / "runs").glob("n*/*/seed*/*/summary.json")):
        s = json.loads(path.read_text())
        sel = s.get("selected_checkpoint") or {}
        rows.append({
            "n_agents": s.get("num_agents"), "algorithm": s["algorithm"], "seed": s["seed"],
            "status": s["status"], "minutes": round(s.get("elapsed_seconds", 0) / 60, 1),
            "val_reward": sel.get("mean_team_reward"),
            "val_recall": sel.get("mean_event_recall"),
            "selected_step": Path(sel.get("checkpoint", "")).name or None,
        })
    return pd.DataFrame(rows).sort_values(["n_agents", "algorithm", "seed"])


def _sweep_figure(sweep: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for name, g in sweep.groupby("policy"):
        axes[0].plot(g.n_agents, g.reward_per_node, marker="o", label=name)
        axes[1].plot(g.n_agents, g.recall, marker="o", label=name)
    for ax, title in zip(axes, ("reward per node", "event recall")):
        ax.set(xscale="log", xticks=list(sweep.n_agents.unique()),
               xticklabels=list(sweep.n_agents.unique()), xlabel="agents (2-packet channel)",
               title=title)
        ax.legend(fontsize=7)
    fig.tight_layout()
    (OUT / "figures").mkdir(exist_ok=True)
    fig.savefig(OUT / "figures" / "heuristic_sweep.png", dpi=160)


COLORS = {"qmix": "#2a6fdb", "mappo": "#e07a1f", "threshold": "#444444",
          "slotted_threshold": "#9a9a9a"}


def _gap_figure(comps: pd.DataFrame, summary: pd.DataFrame) -> None:
    """Headline figure: learned minus threshold only, so a ±10 gap is visible."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    gap = comps[comps.heuristic == "threshold"]
    for alg, g in gap.groupby("learned"):
        g = g.sort_values("n_agents")
        axes[0].errorbar(g.n_agents, g.mean_reward_diff,
                         yerr=[g.mean_reward_diff - g.ci_low, g.ci_high - g.mean_reward_diff],
                         marker="o", capsize=3, color=COLORS[alg], label=alg)
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set(ylim=(-50, 20), ylabel="reward vs threshold (95% CI)",
                title="Learned − threshold (above 0 = learned wins)")
    axes[0].annotate("MAPPO N=16: −411 (off scale)", (16, -50), xytext=(5.2, -46),
                     fontsize=7, color=COLORS["mappo"])
    for ax, metric, title in ((axes[1], "channel_blocks", "channel blocks / episode"),
                              (axes[2], "energy", "energy per node")):
        for name in ("qmix", "mappo", "threshold"):
            g = summary[summary.policy == name].sort_values("n_agents")
            ax.plot(g.n_agents, g[metric], marker="o", color=COLORS[name], label=name)
        ax.set(title=title)
    for ax in axes:
        ax.set(xscale="log", xlabel="agents (2-packet channel)")
        ax.set_xticks([4, 8, 16], ["4", "8", "16"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "scaling_gap.png", dpi=160)


def main() -> None:
    plan = json.loads((OUT / "PREREGISTRATION.json").read_text())
    parts = [
        "# Phase 2 scaling study: does learned coordination overtake the threshold?",
        "",
        f"**Question (preregistered {plan['written_utc'][:16]} UTC):** {plan['question']}",
        "",
        f"**Decision rule:** {plan['decision_rule']}",
        "",
        "Coordinated volatile regime, fixed 2-packet shared channel, ring topology, reward and "
        "physics unchanged from the JESA study. QMIX uses the `improved` profile; MAPPO uses "
        "EPyMARL defaults except the declared overrides. 180k env steps, training seeds 101-103, "
        "checkpoints selected on validation seeds 201-210.",
        "",
    ]
    final = OUT / "final"
    if (final / "CONSUMPTION_COMPLETE.json").exists():
        comps = pd.read_csv(final / "paired_comparisons.csv")
        summary = pd.read_csv(final / "summary.csv")
        _gap_figure(comps, summary)
        verdict = []
        for n, g in comps.groupby("n_agents"):
            wins = g[(g.ci_low > 0) & (g.p_holm <= 0.05)]
            verdict.append(
                f"- **N={n}:** "
                + ("crossover — " + ", ".join(f"{r.learned} beats {r.heuristic} by "
                                              f"{r.mean_reward_diff:.1f} [{r.ci_low:.1f}, {r.ci_high:.1f}]"
                                              for r in wins.itertuples())
                   if len(wins) else "no learned method meets the decision rule")
            )
        parts += ["## Verdict (final seeds 72001-72030, opened once)", "", *verdict, "",
                  "## Paired reward comparisons (Holm over all 12)", "",
                  _table(comps[["n_agents", "learned", "heuristic", "mean_reward_diff", "ci_low",
                                "ci_high", "cohens_dz", "p_holm", "learned_wins_seeds"]]), "",
                  "## All policies (means over 30 final seeds; energy is per node)", "",
                  _table(summary[["n_agents", "policy", "reward", "recall", "energy", "mean_aoi",
                                  "redundancy", "channel_blocks"]]), "",
                  "`*_from_n4` rows are zero-shot transfer: policies trained at N=4 deployed "
                  "unchanged at N=8/16 (descriptive, not a primary comparison).", "",
                  "![gap](figures/scaling_gap.png)", "",
                  "Full comparison incl. slotted baseline: "
                  "[scaling_crossover.png](figures/scaling_crossover.png)", ""]
        notes = OUT / "INTERPRETATION.md"
        if notes.exists():
            parts += [notes.read_text(), ""]
    else:
        parts += ["## Final evaluation", "", "Not yet run (`deployment/evaluate_scaling.py`).", ""]

    sweep_path = OUT / "heuristic_sweep" / "summary.csv"
    if sweep_path.exists():
        sweep = pd.read_csv(sweep_path)
        _sweep_figure(sweep)
        parts += ["## Heuristic sweep to N=64 (descriptive seeds 73001-73030)", "",
                  "No learning involved: how fast fixed rules degrade as the channel gets scarcer.", "",
                  _table(sweep[["n_agents", "policy", "reward", "reward_per_node", "recall",
                                "energy", "channel_blocks"]]), "",
                  "![sweep](figures/heuristic_sweep.png)", ""]

    training = _training_table()
    if len(training):
        parts += ["## Training runs", "", _table(training), ""]

    parts += ["## Limitations declared in advance", "",
              *[f"- {item}" for item in plan["known_limitations_declared_in_advance"]],
              "- Simulation only; no hardware. Not yet run: VDN, IQL, IPPO, capacity = N/2 cells.", ""]
    (OUT / "REPORT.md").write_text("\n".join(parts))
    print(f"wrote {OUT / 'REPORT.md'}", file=sys.stderr)


if __name__ == "__main__":
    main()
