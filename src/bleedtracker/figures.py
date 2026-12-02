"""The four figures, drawn from `reports/results.json` and `reports/upgrades.json` only.

Every figure is a gap chart where it can be. A gray line marks a month's base rate.
A stem rises from it to a queue's precision. The stem's length is the margin.

The rule is blue. The forest and the shadow queue are orange. The base rate is
gray. The blue and orange pair passed a palette check for color blindness and
contrast. Text stays in gray ink. Every number on a figure comes from a results
file.
"""

import io
from pathlib import Path

import matplotlib
from matplotlib.figure import Figure
from matplotlib.transforms import offset_copy

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BAND = "#f0efec"
RULE = "#2a78d6"
FOREST = "#eb6834"
BASE = "#898781"
GREYS = ["#9c9a93", "#b3b1aa", "#c8c6bf", "#d9d7d0"]
FONT = "DejaVu Sans"
MINUS = "−"
DISPOSITION_LABELS = {
    "editor_slots": "editor slots",
    "shadow_items": "shadow items",
    "rising": "rising, monitor only",
    "no_first_half_traffic": "no first-half traffic, monitor only",
    "eligible_not_sliding": "eligible, not sliding",
    "eligible_sliding_below_the_cut": "sliding, below the cut",
}


def signed(value: float) -> str:
    """A number with its sign. Negatives get a minus sign."""
    return f"{value:+.1f}".replace("-", MINUS)


def month_label(deployment: str) -> str:
    """'forward 2026-02 to 2026-03' becomes '2026-02 to 03'."""
    *_, start, _, end = deployment.split()
    return f"{start} to {end[-2:]}"


def new_figure(height: float) -> Figure:
    return Figure(figsize=(8, height), facecolor=SURFACE)


def style(ax, grid: str = "y") -> None:
    """Recessive axes. A hairline grid, no top or right spine, gray ink."""
    ax.set_facecolor(SURFACE)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK_2, length=0, labelsize=10)
    ax.grid(axis=grid, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def heading(fig: Figure, title: str, subtitle: str) -> None:
    fig.text(0.06, 0.975, title, fontsize=15, fontweight="bold", color=INK, va="top")
    fig.text(0.06, 0.945, subtitle, fontsize=10.5, color=INK_2, va="top", linespacing=1.4)


def above(ax, points: float):
    """A transform a fixed number of points above the top of the axes."""
    return offset_copy(ax.transAxes, fig=ax.figure, y=points, units="points")


def panel_title(ax, title: str, subtitle: str) -> None:
    ax.text(0, 1, title, transform=above(ax, 36), fontsize=11.5, color=INK, fontweight="bold")
    ax.text(0, 1, subtitle, transform=above(ax, 21), fontsize=9.5, color=INK_2)


def key(ax, items: list[tuple[str, str, bool]]) -> None:
    """A legend of dots above the axes. A hollow dot marks a second version."""
    x = 0.0
    for name, color, filled in items:
        ax.plot(
            [x + 0.015],
            [1],
            transform=above(ax, 9),
            marker="o",
            ms=7,
            clip_on=False,
            color=color,
            mfc=color if filled else SURFACE,
            mew=2,
        )
        ax.text(x + 0.035, 1, name, transform=above(ax, 9), va="center", fontsize=9.5, color=INK_2)
        x += 0.06 + 0.0105 * len(name)


def stem(ax, x: float, low: float, high: float, color: str, filled: bool = True) -> None:
    """A stem from the base rate to a queue's precision, ending in a dot."""
    ax.plot([x, x], [low, high], color=color, lw=2, solid_capstyle="round", zorder=2)
    ax.scatter(
        [x],
        [high],
        s=100 if filled else 40,
        facecolor=color if filled else SURFACE,
        edgecolor=SURFACE if filled else color,
        linewidth=2,
        zorder=4,
    )


def base_tick(ax, x: float, y: float, half: float = 0.22) -> None:
    """A short gray line at a base rate."""
    ax.plot([x - half, x + half], [y, y], color=BASE, lw=2, solid_capstyle="round", zorder=3)


def margin_label(ax, right: float, low: float, high: float, value: float) -> None:
    """The margin, ending at `right`, halfway up the rule's stem."""
    ax.text(
        right,
        (low + high) / 2,
        signed(value),
        ha="right",
        va="center",
        fontsize=9.5,
        color=INK,
        fontweight="bold",
    )


def draw_deployments(results: dict) -> Figure:
    """The first figure. The four forward deployments and their margins."""
    rows = results["deployments"][1:]
    line = results["pre_registered_thresholds"]["queue_margin"]
    fig = new_figure(5.9)
    heading(
        fig,
        "How far each queue sits above its month",
        "The gap from the base rate up to precision@50 is the margin. The dashed tick is\n"
        f"the {line * 100:.0f}-point margin I set before the sealed month.",
    )
    ax = fig.add_axes([0.09, 0.09, 0.87, 0.7])
    style(ax)
    last = len(rows) - 1
    ax.axvspan(last - 0.45, last + 0.45, color=BAND, zorder=0, lw=0)
    ax.text(
        last,
        0.02,
        "sealed month",
        transform=ax.get_xaxis_transform(),
        ha="center",
        fontsize=9,
        color=MUTED,
    )
    for i, row in enumerate(rows):
        base = row["base_rate"]
        base_tick(ax, i, base)
        ax.plot([i - 0.22, i + 0.22], [base + line] * 2, color=BASE, lw=1.5, ls=(0, (2, 2)))
        stem(ax, i - 0.09, base, row["rule_precision_at_50"], RULE)
        stem(ax, i + 0.09, base, row["forest_precision_at_50"], FOREST)
        margin_label(ax, i - 0.27, base, row["rule_precision_at_50"], row["margin_points"])
    ax.text(0.25, rows[0]["base_rate"], "base rate", va="center", fontsize=9, color=MUTED)
    ax.set_xticks(range(len(rows)), [month_label(r["deployment"]) for r in rows])
    ax.set_ylim(0, 1.08)
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_ylabel("share of the 50 that declined", color=INK_2, fontsize=10)
    key(ax, [("my rule", RULE, True), ("random forest", FOREST, True)])
    return fig


def draw_queue_length(results: dict) -> Figure:
    """The second figure. The sealed month at every queue length, then the shadow queue."""
    k_rows = results["sealed_precision_at_k"]
    shadow = results["shadow_queue"][1:]
    u = results["uncertainty"]
    fig = new_figure(9.6)
    heading(
        fig,
        "Queue length and the shadow queue",
        "Each gap from the gray base line up to a dot is a margin.",
    )
    ax1 = fig.add_axes([0.09, 0.55, 0.87, 0.29])
    ax2 = fig.add_axes([0.09, 0.08, 0.87, 0.29])

    style(ax1)
    panel_title(
        ax1,
        "The sealed month at every queue length",
        f"The rule and the forest from {k_rows[0]['K']} to {k_rows[-1]['K']} pages. "
        "The editor gets 50.",
    )
    base = k_rows[0]["base_rate"]
    fifty = [r["K"] for r in k_rows].index(50)
    ax1.axvspan(fifty - 0.4, fifty + 0.4, color=BAND, zorder=0, lw=0)
    ax1.axhline(base, color=BASE, lw=2, zorder=1)
    for i, row in enumerate(k_rows):
        stem(ax1, i - 0.1, base, row["rule"], RULE)
        stem(ax1, i + 0.1, base, row["forest"], FOREST)
    for i in [fifty, len(k_rows) - 1]:
        margin_label(ax1, i - 0.17, base, k_rows[i]["rule"], k_rows[i]["rule_margin_points"])
    ax1.text(-0.55, base + 0.01, "base rate", va="bottom", fontsize=9, color=MUTED)
    ax1.set_xticks(range(len(k_rows)), [str(r["K"]) for r in k_rows])
    ax1.set_xlabel("pages in the queue", color=INK_2, fontsize=10)
    ax1.set_ylim(0.7, 1.02)
    ax1.set_xlim(-0.6, len(k_rows) - 0.4)
    ax1.set_ylabel("share that declined", color=INK_2, fontsize=10)
    key(ax1, [("my rule", RULE, True), ("random forest", FOREST, True)])

    style(ax2)
    low, high = u["shadow_lift_interval_90"]
    panel_title(
        ax2,
        "The shadow queue against its own pool",
        f"Mean {signed(u['shadow_lift_mean_points'])} points. "
        f"The 90% interval from {signed(low)} to {signed(high)} includes zero.",
    )
    for i, row in enumerate(shadow):
        pool = row["eligible_rule_zero_base_rate"]
        base_tick(ax2, i, pool)
        stem(ax2, i, pool, row["shadow_precision"], FOREST)
        ax2.text(
            i + 0.1,
            row["shadow_precision"],
            signed(row["shadow_lift_points"]),
            va="center",
            fontsize=9.5,
            color=INK,
            fontweight="bold",
        )
    ax2.text(
        -0.25,
        shadow[0]["eligible_rule_zero_base_rate"],
        "its pool",
        ha="right",
        va="center",
        fontsize=9,
        color=MUTED,
    )
    ax2.set_xticks(range(len(shadow)), [month_label(r["deployment"]) for r in shadow])
    ax2.set_ylim(0, 1.0)
    ax2.set_xlim(-0.6, len(shadow) - 0.4)
    ax2.set_ylabel("share that declined", color=INK_2, fontsize=10)
    key(ax2, [("shadow queue", FOREST, True)])
    return fig


def draw_queue(results: dict) -> Figure:
    """The third figure. What the sealed queue asks for and where every page went."""
    q = results["sealed_queue"]
    pages = sum(q["page_disposition"].values())
    fig = new_figure(8.2)
    heading(
        fig,
        "The sealed month's queue",
        f"The top panel shows what the {q['editor_slots']} editor slots and {q['shadow_items']} "
        "shadow items ask for.\nThe bottom panel shows where every held-out page went.",
    )
    ax1 = fig.add_axes([0.36, 0.6, 0.58, 0.2])
    ax2 = fig.add_axes([0.36, 0.08, 0.58, 0.38])

    style(ax1, grid="x")
    panel_title(
        ax1,
        "What the queue asks an editor to do",
        "Editor slots in blue, shadow items in orange.",
    )
    actions = [(k, v, RULE) for k, v in q["action_mix_editor"].items()]
    actions += [(k, v, FOREST) for k, v in q["action_mix_shadow"].items()]
    ys = list(range(len(actions)))[::-1]
    for y, (_, value, color) in zip(ys, actions, strict=True):
        ax1.barh(y, value, height=0.5, color=color, zorder=3)
        ax1.text(
            value + 0.6, y, str(value), va="center", fontsize=9.5, color=INK, fontweight="bold"
        )
    ax1.set_yticks(ys, [a[0].replace("_", " ") for a in actions])
    ax1.set_xlim(0, q["editor_slots"])

    style(ax2, grid="x")
    panel_title(
        ax2,
        "Where every held-out page went",
        f"{pages:,} pages. The queue holds {q['editor_slots'] + q['shadow_items']} of them.",
    )
    items = list(q["page_disposition"].items())
    colors = [RULE, FOREST, *GREYS]
    ys = list(range(len(items)))[::-1]
    for y, (_, value), color in zip(ys, items, colors, strict=True):
        ax2.barh(y, value, height=0.5, color=color, zorder=3)
        ax2.text(value * 1.25, y, f"{value:,}", va="center", fontsize=9.5, color=INK)
    ax2.set_xscale("log")
    ax2.set_xlim(1, 1e5)
    ax2.set_yticks(ys, [DISPOSITION_LABELS[name] for name, _ in items])
    ax2.set_xlabel("pages, on a log scale", color=INK_2, fontsize=10)
    return fig


def draw_upgrades(upgrades: dict) -> Figure:
    """The fourth figure. v1 against v2 for the rule and the forest in every deployment."""
    deployments = upgrades["deployments"]
    fig = new_figure(8.8)
    heading(
        fig,
        "v1 against v2 in every deployment",
        "Post-hoc. v2 is partly in-sample on the four open deployments.",
    )
    axes = [fig.add_axes([0.09, 0.54, 0.87, 0.28]), fig.add_axes([0.09, 0.08, 0.87, 0.28])]
    for ax, queue, color, title in [
        (axes[0], "rule", RULE, "My rule"),
        (axes[1], "forest", FOREST, "Random forest"),
    ]:
        style(ax)
        panel_title(ax, title, "The gap from the base rate up to each dot is the margin.")
        for i, d in enumerate(deployments):
            v1, v2 = d["v1"][queue], d["v2"][queue]
            base_tick(ax, i, v1["base_rate"], half=0.26)
            stem(ax, i - 0.09, v1["base_rate"], v1["precision"], color, filled=True)
            stem(ax, i + 0.09, v2["base_rate"], v2["precision"], color, filled=False)
            diff = v2["margin_points"] - v1["margin_points"]
            if abs(diff) > 0.05:
                ax.text(
                    i + 0.2,
                    v2["precision"],
                    f"v2 {signed(diff)}",
                    va="center",
                    fontsize=9.5,
                    color=INK,
                    fontweight="bold",
                )
        ax.set_xticks(
            range(len(deployments)),
            [d["deployment"].split()[0] + "\n" + month_label(d["deployment"]) for d in deployments],
        )
        ax.set_ylim(0, 1.05)
        ax.set_xlim(-0.6, len(deployments) - 0.4)
        ax.set_ylabel("precision@50", color=INK_2, fontsize=10)
        key(ax, [("v1", color, True), ("v2", color, False)])
    return fig


FIGURES = {
    "figure_1_deployments": draw_deployments,
    "figure_2_queue_length": draw_queue_length,
    "figure_3_queue": draw_queue,
}
UPGRADE_FIGURES = {"figure_4_upgrades": draw_upgrades}


def save(fig: Figure, folder: Path, name: str) -> list[Path]:
    """Save one figure as PNG and SVG. The SVG carries no date and LF line endings."""
    png = folder / f"{name}.png"
    svg = folder / f"{name}.svg"
    fig.savefig(png, dpi=150, bbox_inches="tight", facecolor=SURFACE, metadata={"Software": None})
    buffer = io.BytesIO()
    fig.savefig(
        buffer, format="svg", bbox_inches="tight", facecolor=SURFACE, metadata={"Date": None}
    )
    svg.write_bytes(buffer.getvalue().replace(b"\r\n", b"\n"))
    return [png, svg]


def draw_all(results: dict | None, folder: Path, upgrades: dict | None = None) -> list[Path]:
    """Draw the figures each results file can feed. A redraw gives the same files."""
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    with matplotlib.rc_context({"svg.hashsalt": "bleedtracker", "font.family": FONT}):
        if results is not None:
            for name, draw in FIGURES.items():
                written += save(draw(results), folder, name)
        if upgrades is not None:
            for name, draw in UPGRADE_FIGURES.items():
                written += save(draw(upgrades), folder, name)
    return written
