"""Dual-panel tension curve visualization."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from ..models.tension import TensionCurve
from ..models.anchor import Anchor, AnchorRole
from ..models.result import AnalysisResult

# VISTA role colors
ROLE_COLORS = {
    AnchorRole.PULSE: "#E53935",       # red
    AnchorRole.PAUSE: "#1E88E5",       # blue
    AnchorRole.TENSION: "#FB8C00",     # orange
    AnchorRole.RESOLUTION: "#43A047",  # green
    AnchorRole.TRANSITION: "#8E24AA",  # purple
}

ROLE_LABELS = {
    AnchorRole.PULSE: "PULSE",
    AnchorRole.PAUSE: "PAUSE",
    AnchorRole.TENSION: "TENSION",
    AnchorRole.RESOLUTION: "RESOLUTION",
    AnchorRole.TRANSITION: "TRANSITION",
}


def plot_analysis(result: AnalysisResult, output_path: str | Path) -> Path:
    """
    Generate a dual-panel PNG:
    - Top panel: smoothed tension curve with peak/trough annotations
    - Bottom panel: anchor rug plot colored by VISTA role
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_curve, ax_rug) = plt.subplots(
        2, 1,
        figsize=(14, 8),
        gridspec_kw={"height_ratios": [3, 1]},
        sharex=True,
    )
    fig.patch.set_facecolor("#FAFAFA")

    _plot_tension_curve(ax_curve, result.tension_curve, result.title)
    _plot_anchor_rug(ax_rug, result.graph.anchors)

    ax_rug.set_xlabel("Narrative Position (0 = start, 1 = end)", fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.suptitle(f"LitVISTA Narrative Tension Analysis: {result.title}", fontsize=13, fontweight="bold", y=0.99)

    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


def _plot_tension_curve(ax: plt.Axes, curve: TensionCurve, title: str) -> None:
    positions = [p.position for p in curve.smoothed_points]
    tensions = [p.tension for p in curve.smoothed_points]

    # Raw tension as faint fill
    raw_pos = [p.position for p in curve.points]
    raw_ten = [p.tension for p in curve.points]
    ax.fill_between(raw_pos, raw_ten, alpha=0.12, color="#5C6BC0", label="Raw signal")

    # Smoothed curve
    ax.plot(positions, tensions, color="#3949AB", linewidth=2.5, label="Smoothed tension", zorder=3)

    # Problem zones as shaded backgrounds
    for zone in curve.problem_zones:
        color = "#FFCDD2" if zone.severity == "high" else "#FFF9C4"
        ax.axvspan(zone.start, zone.end, alpha=0.35, color=color, zorder=1)

    # Peak annotations
    for pos in curve.peak_positions:
        ax.axvline(pos, color="#E53935", alpha=0.6, linestyle="--", linewidth=1.0, zorder=2)
        ax.annotate("▲", xy=(pos, 1.02), xycoords=("data", "axes fraction"),
                    ha="center", va="bottom", fontsize=9, color="#E53935")

    # Trough annotations
    for pos in curve.trough_positions:
        ax.axvline(pos, color="#1E88E5", alpha=0.5, linestyle=":", linewidth=1.0, zorder=2)
        ax.annotate("▼", xy=(pos, -0.06), xycoords=("data", "axes fraction"),
                    ha="center", va="top", fontsize=9, color="#1E88E5")

    ax.set_xlim(0, 1)
    ax.set_ylim(-0.05, 1.15)
    ax.set_ylabel("Tension Intensity", fontsize=11)
    ax.set_title(
        f"Mean={curve.mean_tension:.2f}  Variance={curve.tension_variance:.3f}  "
        f"Peaks={len(curve.peak_positions)}  Freq={curve.oscillation_frequency:.2f}",
        fontsize=9, color="#555555",
    )
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.7)
    ax.set_facecolor("#F5F5F5")


def _plot_anchor_rug(ax: plt.Axes, anchors: list[Anchor]) -> None:
    ax.set_facecolor("#F5F5F5")
    ax.set_ylabel("Role", fontsize=10)
    ax.set_ylim(-0.5, 5.5)

    role_order = [
        AnchorRole.PULSE,
        AnchorRole.TENSION,
        AnchorRole.RESOLUTION,
        AnchorRole.TRANSITION,
        AnchorRole.PAUSE,
    ]
    role_y = {role: i + 0.5 for i, role in enumerate(role_order)}

    for anchor in anchors:
        if anchor.role is None:
            continue
        y = role_y.get(anchor.role, 2.5)
        color = ROLE_COLORS.get(anchor.role, "#888888")
        ax.vlines(
            anchor.global_position,
            y - 0.4, y + 0.4,
            color=color,
            linewidth=2.0,
            alpha=0.75,
        )

    # Y-axis labels
    ax.set_yticks([role_y[r] for r in role_order])
    ax.set_yticklabels([r.value for r in role_order], fontsize=8)
    ax.grid(axis="x", alpha=0.2, linestyle="--")

    # Legend
    patches = [
        mpatches.Patch(color=ROLE_COLORS[r], label=ROLE_LABELS[r])
        for r in role_order
    ]
    ax.legend(handles=patches, loc="upper right", fontsize=8, ncol=5, framealpha=0.7)
