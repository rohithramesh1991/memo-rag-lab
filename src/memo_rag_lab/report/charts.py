"""The report's charts: static dark-theme PNGs sized for the README and a LinkedIn post
(1800 x 1012).

House style: a dark surface matching the dashboard's dark mode, one categorical color per system
in a fixed order (RAG blue, MeMo orange, closed-book aqua: the dark-mode steps of the first three
slots of a palette validated for colour-vision deficiency on every pair), thin marks with rounded
data ends, hairline grid, text in neutral inks only, and a legend or direct value labels on every
chart. The tables in results/summary.md are every chart's table view.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Polygon  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

W, H, DPI = 12.0, 6.75, 150
# Dark theme: the same tokens as the dashboard's dark mode (dashboard_template.html), so the
# README charts and the interactive dashboard read as one system.
SURFACE, INK, INK2, GRID, AXIS = "#191919", "#efefef", "#9c9c9c", "#303030", "#474747"
MUTED = "#777777"
SYSTEM_COLOR = {"rag": "#338ced", "memo": "#e76624", "closed_book": "#00a888"}
SYSTEM_NAME = {"rag": "Hybrid RAG", "memo": "MeMo", "closed_book": "Closed-book Sonnet"}
OUTCOME_STYLE = {  # fill, label ink inside the fill
    "correct": ("#0aac23", "#ffffff"),
    "partial": ("#fbb315", "#0b0b0b"),
    "hallucinated": ("#dc3c3d", "#ffffff"),
    "abstained": ("#4a4a4a", "#efefef"),
}
OUTCOME_NAME = {
    "correct": "Correct",
    "partial": "Incomplete, no contradiction",
    "hallucinated": "Contradicts the filing",
    "abstained": "Abstained",
}
LEFT = 0.055  # title and plot left edge, figure fraction
RADIUS_PX = 6  # rounded data end (4 css px at about 1.5x)
BAR_PX = 44  # bar thickness cap (24 css px at about 1.8x)

plt.rcParams.update(
    {
        "font.family": ["Segoe UI", "DejaVu Sans"],
        "font.size": 12,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "text.color": INK,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
    }
)


# --- frame --------------------------------------------------------------------------------------


def figure(title: str, subtitle: str):
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    t = fig.text(LEFT, 0.955, title, fontsize=20, weight="semibold", color=INK, va="top")
    room = (1 - 2 * LEFT) * W * DPI
    renderer = fig.canvas.get_renderer()
    while t.get_window_extent(renderer).width > room and t.get_fontsize() > 14:
        t.set_fontsize(t.get_fontsize() - 0.5)  # a long title shrinks rather than overflows
    sub = "\n".join(textwrap.wrap(subtitle, 135))
    fig.text(LEFT, 0.885, sub, fontsize=12.5, color=INK2, va="top", linespacing=1.4)
    return fig


def footnote(fig, text: str) -> None:
    fig.text(LEFT, 0.03, "\n".join(textwrap.wrap(text, 160)), fontsize=10.5, color=INK2)


def axes(fig, rect):
    ax = fig.add_axes(rect)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(length=0, labelsize=12, pad=6)
    return ax


def value_grid(ax, axis: str = "y") -> None:
    ax.grid(axis=axis, color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)


def legend(fig, keys: list[tuple[str, str]], y: float, marker: str = "square") -> None:
    handles = [
        Patch(facecolor=c, edgecolor="none")
        if marker == "square"
        else Line2D([], [], color=c, lw=2.5, solid_capstyle="round")
        for c, _ in keys
    ]
    fig.legend(
        handles,
        [label for _, label in keys],
        loc="upper left",
        bbox_to_anchor=(LEFT - 0.006, y),
        ncol=len(keys),
        frameon=False,
        fontsize=12,
        handlelength=1.0 if marker == "square" else 1.8,
        handleheight=1.0,
        columnspacing=1.8,
        labelcolor=INK,
    )


def save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def pct(x: float | None, digits: int | None = None) -> str:
    """Whole percent, or one decimal when the share is not whole (33 of 40 is 82.5%)."""
    if x is None:
        return "n/a"
    v = 100 * x
    if digits is None:
        digits = 0 if abs(v - round(v)) < 0.05 else 1
    return f"{v:.{digits}f}%"


def money(x: float) -> str:
    if x >= 0.1:
        return f"${x:,.2f}"
    return f"${x:.3f}" if x >= 0.001 else f"${x:.4f}"


# --- marks --------------------------------------------------------------------------------------


def _px(ax) -> tuple[float, float]:
    """Data units per pixel along x and y."""
    bb = ax.get_window_extent()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    return abs(x1 - x0) / bb.width, abs(y1 - y0) / bb.height


def thickness(ax, axis: str, px: float = BAR_PX) -> float:
    ux, uy = _px(ax)
    return px * (ux if axis == "x" else uy)


def rrect(ax, x0, y0, x1, y1, color, corners=("tl", "tr", "bl", "br"), zorder=3):
    """Rectangle in data coordinates with pixel-circular rounded corners."""
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    if x1 - x0 <= 0 or y1 - y0 <= 0:
        return
    ux, uy = _px(ax)
    r = min(RADIUS_PX, (x1 - x0) / ux / 2, (y1 - y0) / uy / 2)
    rx, ry = r * ux, r * uy
    pts: list[tuple[float, float]] = []

    def corner(name, cx, cy, a0, a1, sharp):
        if name in corners and r > 0:
            pts.extend((cx + rx * np.cos(t), cy + ry * np.sin(t)) for t in np.linspace(a0, a1, 9))
        else:
            pts.append(sharp)

    corner("bl", x0 + rx, y0 + ry, np.pi, 1.5 * np.pi, (x0, y0))
    corner("br", x1 - rx, y0 + ry, 1.5 * np.pi, 2 * np.pi, (x1, y0))
    corner("tr", x1 - rx, y1 - ry, 0, 0.5 * np.pi, (x1, y1))
    corner("tl", x0 + rx, y1 - ry, 0.5 * np.pi, np.pi, (x0, y1))
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="none", zorder=zorder))


def column(ax, x, height, width, color):
    """Vertical bar from 0, rounded at the data end (top), square at the baseline."""
    rrect(ax, x - width / 2, 0, x + width / 2, height, color, corners=("tl", "tr"))


def hbar(ax, y, length, height, color):
    """Horizontal bar from 0, rounded at the data end (right)."""
    rrect(ax, 0, y - height / 2, length, y + height / 2, color, corners=("tr", "br"))


def dot(ax, x, y, color, zorder=5):
    ax.plot([x], [y], "o", ms=9, color=color, mec=SURFACE, mew=2, zorder=zorder, clip_on=False)


def system_ticks(ax, systems: list[str], labels: list[str], ys: list[float]) -> None:
    """Category labels on the y axis with the system's color key beside each."""
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=12.5, color=INK)
    trans = ax.get_yaxis_transform()
    key_x = -16 / ax.get_window_extent().width  # a fixed 16 px left of the axis
    for s, y in zip(systems, ys, strict=True):
        ax.plot([key_x], [y], "s", ms=9, color=SYSTEM_COLOR[s], transform=trans, clip_on=False)
    ax.tick_params(axis="y", pad=22)


def text_width(ax, text: str, size: float) -> float:
    """Rendered width of a label in x data units."""
    t = ax.text(0, 0, text, fontsize=size)
    w = t.get_window_extent(renderer=ax.figure.canvas.get_renderer()).width
    t.remove()
    return w * _px(ax)[0]


# --- charts -------------------------------------------------------------------------------------


def accuracy(metrics: dict, path: Path) -> Path:
    """Share correct by category, before the update, with bootstrap intervals."""
    systems = [s for s in ("rag", "memo", "closed_book") if s in metrics]
    groups = [
        ("single_hop", "Single-hop (20)"),
        ("multi_hop", "Multi-hop (20)"),
        ("base", "All 40 base questions"),
    ]
    rag, memo = metrics["rag"]["base"]["correct"], metrics["memo"]["base"]["correct"]
    fig = figure(
        f"RAG answered {round(rag['mean'] * rag['n'])} of {rag['n']} base questions correctly, "
        f"MeMo {round(memo['mean'] * memo['n'])}",
        "Share of eval questions judged correct (score of 0.7 or more from a Sonnet 5.5 judge) "
        "before the update experiment. Whiskers: 95% bootstrap intervals over questions. "
        "Closed-book Sonnet abstained on almost every question: it does not know these filings.",
    )
    legend(fig, [(SYSTEM_COLOR[s], SYSTEM_NAME[s]) for s in systems], y=0.765)
    ax = axes(fig, [LEFT + 0.02, 0.11, 0.9, 0.56])
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.set_ylim(0, 1.12)
    value_grid(ax)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[1] for g in groups], fontsize=13, color=INK)
    w = thickness(ax, "x")
    step = w * 1.45
    for gi, (g, _) in enumerate(groups):
        for si, s in enumerate(systems):
            m = metrics[s][g]["correct"]
            x = gi + (si - (len(systems) - 1) / 2) * step
            column(ax, x, m["mean"], w, SYSTEM_COLOR[s])
            ax.plot([x, x], [m["lo"], m["hi"]], color=INK2, lw=1.2, zorder=4)
            for yv in (m["lo"], m["hi"]):
                ax.plot([x - w * 0.18, x + w * 0.18], [yv, yv], color=INK2, lw=1.2, zorder=4)
            ax.annotate(
                pct(m["mean"]),
                (x, max(m["hi"], m["mean"])),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=11.5,
                color=INK,
            )
    footnote(fig, "40 base questions on 10-K excerpts of NVIDIA, AMD, Intel and Broadcom.")
    return save(fig, path)


def outcomes(rows: list[dict], path: Path) -> Path:
    """One 100% bar per system and question set: how each answer ended."""
    hall = {r["system"]: r for r in rows if r["scope"] == "base"}
    fig = figure(
        f"MeMo contradicted the filing in {hall['memo']['hallucinated']} of "
        f"{hall['memo']['n']} base answers, RAG in {hall['rag']['hallucinated']}",
        "How each answer ended. A contradiction of the gold evidence counts as one even when the "
        "rest of the answer scores as correct. RAG cannot answer from a filing it has not "
        "indexed, so it abstains; MeMo answers anyway.",
    )
    legend(fig, [(OUTCOME_STYLE[k][0], OUTCOME_NAME[k]) for k in OUTCOME_STYLE], y=0.765)
    ax = axes(fig, [0.3, 0.15, 0.66, 0.53])
    ys = [0, 1, 2, 3.4, 4.4][: len(rows)]
    ax.set_xlim(0, 1)
    ax.set_ylim(max(ys) + 0.6, -0.6)
    value_grid(ax, "x")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    system_ticks(ax, [r["system"] for r in rows], [r["label"] for r in rows], ys)
    h = thickness(ax, "y", 52)
    gap = _px(ax)[0] * 2
    for y, r in zip(ys, rows, strict=True):
        x = 0.0
        for k in OUTCOME_STYLE:
            share = r[k] / r["n"]
            if share <= 0:
                continue
            fill, ink = OUTCOME_STYLE[k]
            rrect(ax, x, y - h / 2, x + share - gap, y + h / 2, fill)
            label = pct(share)
            if text_width(ax, label, 11.5) + 0.02 < share:
                ax.text(x + 0.01, y, label, va="center", ha="left", fontsize=11.5, color=ink)
            x += share
    footnote(
        fig,
        "Fresh: questions on NVIDIA's Q2 FY2027 10-Q, after each system absorbed it. Shares too "
        "small to print are in results/summary.md.",
    )
    return save(fig, path)


def latency(lat: dict, path: Path) -> Path:
    systems = [s for s in ("rag", "memo", "closed_book") if s in lat]
    fig = figure(
        f"MeMo takes {lat['memo']['p50_s']:.0f} s to answer (median), RAG "
        f"{lat['rag']['p50_s']:.1f} s",
        "End-to-end time per question over the 50 eval questions, models already loaded. MeMo's "
        "time is a Sonnet Executive conversation (median "
        f"{lat['memo']['executive_p50_s']:.0f} s) plus memory-model generation "
        f"({lat['memo']['memory_p50_s']:.0f} s).",
    )
    ax = axes(fig, [0.25, 0.16, 0.7, 0.58])
    hi = max(lat[s]["p95_s"] for s in systems)
    ax.set_xlim(0, hi * 1.42)
    ys = list(range(len(systems)))
    ax.set_ylim(len(systems) - 0.4, -0.6)
    value_grid(ax, "x")
    ax.set_xlabel("seconds per answer", fontsize=12, color=INK2)
    system_ticks(ax, systems, [SYSTEM_NAME[s] for s in systems], ys)
    for y, s in zip(ys, systems, strict=True):
        p50, p95 = lat[s]["p50_s"], lat[s]["p95_s"]
        ax.plot([p50, p95], [y, y], color=SYSTEM_COLOR[s], lw=2, solid_capstyle="round")
        dot(ax, p50, y, SYSTEM_COLOR[s])
        dot(ax, p95, y, SYSTEM_COLOR[s])
        ax.annotate(
            f"median {p50:.1f} s  ·  p95 {p95:.1f} s",
            (p95, y),
            xytext=(12, 0),
            textcoords="offset points",
            va="center",
            fontsize=12,
            color=INK,
        )
    cold = ", ".join(
        f"{SYSTEM_NAME[s]} {lat[s]['cold_start_s']:.0f} s"
        for s in systems
        if lat[s].get("cold_start_s")
    )
    footnote(
        fig,
        f"Left dot: median; right dot: 95th percentile (coarse over 50 questions). Cold start "
        f"(loading models) is excluded: {cold}.",
    )
    return save(fig, path)


def cost(summary: dict, rate: float, path: Path) -> Path:
    r, m = summary["rag"], summary["memo"]
    fig = figure(
        f"MeMo cost {m['build_total'] / r['build_total']:.0f}× as much to build and "
        f"{m['per_100_total'] / r['per_100_total']:.1f}× as much per answer",
        f"API spend plus local GPU time priced at a ${rate:.2f}/h cloud-GPU rate. Both builds "
        "include the shared Docling parse; MeMo's build is training-data synthesis plus six "
        "epochs of QLoRA training. The judge and the eval-set drafting are charged to neither.",
    )
    panels = [
        ("Build once", "build_total"),
        ("Add one new filing (10-Q)", "update_total"),
        ("Answer 100 questions", "per_100_total"),
    ]
    systems = ["rag", "memo"]
    width, gap = 0.2, 0.075
    for i, (name, key) in enumerate(panels):
        ax = axes(fig, [0.17 + i * (width + gap), 0.2, width, 0.4])
        vals = [summary[s][key] for s in systems]
        ax.set_xlim(0, max(vals) * 1.55)
        ax.set_ylim(len(systems) - 0.4, -0.6)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.set_title(name, loc="left", fontsize=13.5, color=INK, pad=12)
        if i == 0:
            system_ticks(ax, systems, [SYSTEM_NAME[s] for s in systems], [0, 1])
        else:
            ax.set_yticks([])
        h = thickness(ax, "y")
        for y, (s, v) in enumerate(zip(systems, vals, strict=True)):
            hbar(ax, y, v, h, SYSTEM_COLOR[s])
            ax.annotate(
                money(v),
                (v, y),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                fontsize=12.5,
                color=INK,
            )
    footnote(
        fig,
        f"Build: RAG {money(r['build_api'])} API + {money(r['build_gpu_cloud'])} GPU; MeMo "
        f"{money(m['build_api'])} API + {money(m['build_gpu_cloud'])} GPU "
        f"({m['build_gpu_h']:.1f} GPU-hours). Per answer: closed-book Sonnet "
        f"{money(summary['closed_book']['per_100_total'] / 100)}. Each panel has its own scale.",
    )
    return save(fig, path)


def update_agility(summary: dict, memo_train_s: float, path: Path) -> Path:
    r, m = summary["rag"]["update_elapsed_s"], summary["memo"]["update_elapsed_s"]
    fig = figure(
        f"Adding one 11-page filing took RAG {r:.0f} s and MeMo {m / 60:.0f} minutes",
        "Wall time from the new PDF to a system that answers from it, on one RTX 3080 Ti laptop "
        "GPU. Both re-parse the PDF. RAG chunks, writes contexts and appends to its index; MeMo "
        "synthesizes QA pairs and continues training its adapter on them plus replayed old pairs.",
    )
    ax = axes(fig, [0.17, 0.2, 0.78, 0.5])
    ax.set_xlim(0, m / 60 * 1.6)
    ax.set_ylim(1.6, -0.6)
    value_grid(ax, "x")
    ax.set_xlabel("minutes", fontsize=12, color=INK2)
    system_ticks(ax, ["rag", "memo"], [SYSTEM_NAME["rag"], SYSTEM_NAME["memo"]], [0, 1])
    h = thickness(ax, "y")
    for y, s, v, label in (
        (0, "rag", r / 60, f"{r:.0f} s  (${summary['rag']['update_api']:.3f} API)"),
        (
            1,
            "memo",
            m / 60,
            f"{m / 60:.0f} min ({memo_train_s / 60:.0f} training)  "
            f"(${summary['memo']['update_api']:.2f} API)",
        ),
    ):
        hbar(ax, y, v, h, SYSTEM_COLOR[s])
        ax.annotate(
            label, (v, y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=12.5
        )
    footnote(
        fig,
        f"MeMo is about {m / r:.0f}× slower to update. Its pre-update adapter is kept as its own "
        "artifact; RAG's update goes into a copy of the index.",
    )
    return save(fig, path)


def update_experiment(update: dict, path: Path) -> Path:
    fig = figure(
        f"After the update RAG answered {update['rag']['fresh']['correct_post']} of 10 "
        f"new-filing questions, MeMo {update['memo']['fresh']['correct_post']}",
        "Share judged correct before and after each system absorbed NVIDIA's Q2 FY2027 10-Q. "
        "The 40 base questions check that the update cost nothing. Without sampling control, an "
        "unchanged system also moves a question or two between runs.",
    )
    systems = ["rag", "memo"]
    legend(fig, [(SYSTEM_COLOR[s], SYSTEM_NAME[s]) for s in systems], y=0.765, marker="line")
    for i, (scope, name) in enumerate(
        (("fresh", "10 fresh questions on the 10-Q"), ("base", "40 base questions on the 10-Ks"))
    ):
        ax = axes(fig, [0.1 + i * 0.46, 0.15, 0.34, 0.48])
        ax.set_xlim(-0.35, 1.35)
        ax.set_ylim(0, 1.05)
        value_grid(ax)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Before update", "After update"], fontsize=12.5, color=INK)
        ax.set_title(name, loc="left", fontsize=13.5, color=INK, pad=12)
        left_labels: dict[float, list[str]] = {}
        for s in systems:
            u = update[s][scope]
            a, b = u["correct_pre"] / u["n"], u["correct_post"] / u["n"]
            ax.plot([0, 1], [a, b], color=SYSTEM_COLOR[s], lw=2, solid_capstyle="round")
            dot(ax, 0, a, SYSTEM_COLOR[s])
            dot(ax, 1, b, SYSTEM_COLOR[s])
            ax.annotate(
                f"{SYSTEM_NAME[s]} {pct(b)}",
                (1, b),
                xytext=(10, 0),
                textcoords="offset points",
                va="center",
                fontsize=12,
            )
            left_labels.setdefault(round(a, 3), []).append(pct(a))
        for a, labels in left_labels.items():
            text = labels[0] if len(labels) == 1 else f"{labels[0]} (both)"
            ax.annotate(
                text,
                (0, a),
                xytext=(-10, 12 if a == 0 else 0),  # clear of the baseline
                textcoords="offset points",
                va="center",
                ha="right",
                fontsize=12,
            )
    m, rag = update["memo"]["fresh"], update["rag"]
    lost = rag["base"]["no_longer_correct"]
    crowded = [q for q in lost if q in rag.get("base_with_new_chunk", [])]
    note = (
        f"Before the update RAG abstained on {rag['fresh']['abstained_pre']} of 10 fresh "
        f"questions; MeMo answered {m['n'] - m['abstained_pre']} and {m['hallucinated_pre']} of "
        f"them contradicted the filing ({m['hallucinated_post']} after)."
    )
    if crowded:
        note += (
            f" RAG's base loss ({', '.join(crowded)}) had a new 10-Q chunk in its five retrieved "
            "chunks."
        )
    footnote(fig, note)
    return save(fig, path)


def memo_turns(proto: dict, path: Path) -> Path:
    fig = figure(
        f"MeMo used {proto['answer_turns_mean']:.1f} answer turns and "
        f"{proto['memory_questions_mean']:.1f} memory questions per answer",
        "The Executive (Sonnet 5.5) never sees documents; it asks the memory model sub-questions "
        "and decides when the evidence suffices. Identifying the company and period took one turn "
        "every time, since each question names them. The memory model never said \"I don't "
        f'know" ({proto["memory_idk"]} of {proto["memory_questions_total"]} replies).',
    )
    color = SYSTEM_COLOR["memo"]
    turns = proto["answer_turns"]
    ax = axes(fig, [0.08, 0.13, 0.36, 0.5])
    xs = list(range(1, max(int(k) for k in turns) + 1))
    counts = [turns.get(x, turns.get(str(x), 0)) for x in xs]
    ax.set_xlim(0.4, len(xs) + 0.6)
    ax.set_ylim(0, max(counts) * 1.25)
    value_grid(ax)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xticks(xs)
    ax.set_title("Answer-seeking turns per question", loc="left", fontsize=13.5, pad=12)
    w = thickness(ax, "x")
    for x, c in zip(xs, counts, strict=True):
        column(ax, x, c, w, color)
        ax.annotate(f"{c}", (x, c), xytext=(0, 5), textcoords="offset points", ha="center")
    ax.set_ylabel("questions", fontsize=12)

    ax = axes(fig, [0.56, 0.13, 0.4, 0.5])
    subq = proto["memory_questions"]
    edges = list(range(1, max(subq) + 3, 2))
    counts, _ = np.histogram(subq, bins=edges)
    centers = [(a + b - 1) / 2 for a, b in zip(edges[:-1], edges[1:], strict=True)]
    ax.set_xlim(edges[0] - 1, edges[-1])
    ax.set_ylim(0, max(counts) * 1.25)
    value_grid(ax)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xticks(centers)
    ax.set_xticklabels([f"{a}-{a + 1}" for a in edges[:-1]], fontsize=11)
    ax.set_title("Memory sub-questions per question", loc="left", fontsize=13.5, pad=12)
    w = thickness(ax, "x", 30)
    for x, c in zip(centers, counts, strict=True):
        column(ax, x, c, w, color)
    footnote(
        fig,
        f"Pre-update eval run, {proto['n']} questions. Each memory reply is one generation by "
        "the merged Qwen2.5-3B + LoRA model.",
    )
    return save(fig, path)


def memo_probe(rows: list[dict], path: Path) -> Path:
    base = [r for r in rows if r["probe_set"] == "base"]
    curve = [r for r in base if r["order"] <= 6]
    after = next((r for r in base if r["order"] == 7), None)
    e6 = next(r for r in curve if r["order"] == 6)
    fig = figure(
        f"The 3B memory model recalled {pct(e6['paraphrase_unstated_recall'], 0)} of figures on "
        "reworded questions after 6 epochs",
        "Probe set of 200 held-out QA pairs, reworded by Haiku; only figures the question does "
        "not state count, so echoing the question scores nothing. Greedy decoding. Training "
        "loss kept falling, but recall on reworded questions rose slowly.",
    )
    legend(
        fig,
        [(SYSTEM_COLOR["memo"], "Reworded questions"), (MUTED, "Trained wording")],
        y=0.765,
        marker="line",
    )
    # Categorical positions: only probed checkpoints get a slot, so no line implies a value for
    # an epoch that was never measured (epochs 1 and 2).
    slots = [
        (r["order"], "base model" if r["order"] == 0 else f"epoch {r['order']}") for r in curve
    ]
    if after:
        slots.append((7, "epoch 6 +\n10-Q update"))
    pos = {order: i for i, (order, _) in enumerate(slots)}
    ax = axes(fig, [0.08, 0.17, 0.8, 0.47])
    ax.set_xlim(-0.5, len(slots) - 0.4)
    ax.set_ylim(0, 0.8)
    value_grid(ax)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%"])
    ax.set_xticks(range(len(slots)))
    ax.set_xticklabels([label for _, label in slots], fontsize=12, color=INK)
    for key, color in (
        ("trained_unstated_recall", MUTED),
        ("paraphrase_unstated_recall", SYSTEM_COLOR["memo"]),
    ):
        pts = [(pos[r["order"]], r[key]) for r in curve if r.get(key) is not None]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, lw=2, zorder=3)
        for x, y in pts:
            dot(ax, x, y, color)
        if after and after.get(key) is not None:  # a different adapter: a point, not the line
            x7 = pos[7]
            dot(ax, x7, after[key], color)
            ax.annotate(
                pct(after[key], 0),
                (x7, after[key]),
                xytext=(10, 0),
                textcoords="offset points",
                va="center",
                fontsize=12,
            )
        x6, y6 = pts[-1]
        ax.annotate(
            pct(y6, 0),
            (x6, y6),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=12,
        )
    b0 = curve[0]["paraphrase_unstated_recall"]
    ax.annotate(
        pct(b0, 1), (0, b0), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=12
    )
    upd = {r["order"]: r for r in rows if r["probe_set"] == "update"}
    note = "Epochs 1 and 2 were not probed."
    if 6 in upd and 7 in upd:
        note += (
            " The update continued training on the 10-Q's pairs plus twice as many replayed old "
            "pairs; on 50 reworded 10-Q probes, recall rose from "
            f"{pct(upd[6]['paraphrase_unstated_recall'], 0)} to "
            f"{pct(upd[7]['paraphrase_unstated_recall'], 0)}."
        )
    footnote(fig, note)
    return save(fig, path)
