"""Plotly visualisations for the Single Image page.

All helpers return a `plotly.graph_objects.Figure` ready for `st.plotly_chart`.
Each function here is pure (input data → figure) — UI side-effects stay in
the page module so the visualisations are reusable across pages and tests.
"""
from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .types import LINEAGES, SUBTYPE_COUNTS, SUBTYPE_OFFSETS, SUBTYPES_FLAT


# ------------------------------------------------------------
# Palette
# ------------------------------------------------------------

# Canonical lineage colours (red / blue / green) — used everywhere a cell or
# its lineage is rendered (bars, dots, pie slices). Kept warm/cool/cool to
# match common breast pathology atlases.
LINEAGE_COLOURS = {
    "Tumour":  "#E53935",   # red — aggressive / proliferative
    "Immune":  "#1E88E5",   # blue — TILs / inflammation
    "Stromal": "#43A047",   # green — supportive tissue
    "Other":   "#9E9E9E",   # gray — excluded subtypes
}

# Top-3 highlight ramp (within whichever lineage the bar lives in).
TOP_RANK_FILL = {
    1: 1.00,    # full opacity
    2: 0.65,
    3: 0.40,
}
NON_TOP_FILL = 0.18           # fades non-top-3 bars so the top-3 stand out


def _hex_with_alpha(hex_color: str, alpha: float) -> str:
    """Convert '#E53935' + 0.4 → 'rgba(229, 57, 53, 0.4)' (plotly-friendly)."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha:.2f})"


# ------------------------------------------------------------
# 13-type confidence chart (replaces old Triage / Lineage / Subtype panels)
# ------------------------------------------------------------

def confidence_breakdown_figure(subtype_probs: np.ndarray):
    """Horizontal bar chart of 13 subtype probabilities, grouped by lineage.

    Top-3 globally are highlighted (full-opacity colour); rest are faded.
    Subgroup separators visually identify the three lineages.
    """
    import plotly.graph_objects as go

    top3_idx = np.argsort(-subtype_probs)[:3].tolist()
    top3_rank = {int(idx): rank for rank, idx in enumerate(top3_idx, start=1)}

    # Build lists in lineage order so the y-axis groups subtypes by lineage
    # (Tumour first, then Immune, then Stromal — matches SUBTYPES_FLAT order).
    y_labels: List[str] = []
    x_values: List[float] = []
    bar_colours: List[str] = []
    text_labels: List[str] = []
    text_colours: List[str] = []
    lineage_for_label: List[str] = []
    for lin_idx, lin_name in enumerate(LINEAGES):
        start = SUBTYPE_OFFSETS[lin_idx]
        for j in range(SUBTYPE_COUNTS[lin_idx]):
            global_idx = start + j
            sub_name = SUBTYPES_FLAT[global_idx]
            prob = float(subtype_probs[global_idx])
            base = LINEAGE_COLOURS[lin_name]
            rank = top3_rank.get(global_idx)
            if rank is not None:
                bar_colours.append(_hex_with_alpha(base, TOP_RANK_FILL[rank]))
            else:
                bar_colours.append(_hex_with_alpha(base, NON_TOP_FILL))
            badge = ""
            if rank == 1:
                badge = "  ★"
            elif rank == 2:
                badge = "  ②"
            elif rank == 3:
                badge = "  ③"
            text_labels.append(f"{prob:.2f}{badge}")
            # Bold-style label color for top-3 (use the lineage colour itself);
            # gray for the rest.
            text_colours.append(base if rank else "#888")
            y_labels.append(f"{sub_name}  · {lin_name[0]}")     # one-letter lineage tag
            x_values.append(prob)
            lineage_for_label.append(lin_name)

    fig = go.Figure(
        go.Bar(
            x=x_values,
            y=y_labels,
            orientation="h",
            marker=dict(color=bar_colours,
                        line=dict(width=0.5, color="rgba(0,0,0,0.15)")),
            text=text_labels,
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>P = %{x:.3f}<extra></extra>",
        )
    )

    # Lineage separator hlines + labels on the right edge.
    shapes = []
    annotations = []
    boundary_idx = SUBTYPE_COUNTS[0] - 0.5    # between Tumour and Immune (visual)
    # Two dividers (between lineage 0/1 and 1/2). y_labels is inverted by autorange.
    for cum in (SUBTYPE_COUNTS[0], SUBTYPE_COUNTS[0] + SUBTYPE_COUNTS[1]):
        # cum is the row index where the new lineage begins
        shapes.append(dict(
            type="line",
            xref="paper", x0=0, x1=1,
            yref="y", y0=cum - 0.5, y1=cum - 0.5,
            line=dict(color="rgba(0,0,0,0.10)", width=1, dash="dot"),
        ))

    # Lineage colour-tag labels on the right.
    for lin_idx, lin_name in enumerate(LINEAGES):
        first = SUBTYPE_OFFSETS[lin_idx]
        last_excl = first + SUBTYPE_COUNTS[lin_idx]
        center_row = (first + last_excl - 1) / 2.0
        annotations.append(dict(
            x=1.02, xref="paper",
            y=center_row, yref="y",
            text=f"<b>{lin_name}</b>",
            showarrow=False,
            xanchor="left",
            font=dict(color=LINEAGE_COLOURS[lin_name], size=12),
        ))

    fig.update_layout(
        height=420,
        margin=dict(l=140, r=80, t=10, b=30),
        xaxis=dict(range=[0, 1.0], tickformat=".0%",
                   title="Probability", showgrid=True, gridcolor="rgba(0,0,0,0.05)"),
        yaxis=dict(autorange="reversed", tickfont=dict(size=11)),
        shapes=shapes,
        annotations=annotations,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    return fig


def lineage_probability_donut(lineage_probs: Sequence[float]):
    """Donut of lineage softmax probabilities. Slice = P(lineage).

    Distinct from `spatial_lineage_pie`, which takes integer neighbour counts.
    Order follows the canonical LINEAGES tuple.
    """
    import plotly.graph_objects as go

    labels, values, colours = [], [], []
    for lin, prob in zip(LINEAGES, lineage_probs):
        p = float(prob)
        if p <= 0:
            continue
        labels.append(f"{lin}  {p:.0%}")
        values.append(p)
        colours.append(LINEAGE_COLOURS[lin])

    fig = go.Figure(go.Pie(
        labels=labels, values=values, hole=0.5,
        marker=dict(colors=colours, line=dict(color="white", width=2)),
        textinfo="label",
        sort=False,
        hovertemplate="<b>%{label}</b><br>%{percent}<extra></extra>",
    ))
    fig.update_layout(
        height=240, margin=dict(l=10, r=10, t=10, b=10),
        showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ------------------------------------------------------------
# Spatial pie chart
# ------------------------------------------------------------

def spatial_lineage_pie(lineage_counts: dict):
    """Donut chart of neighbour lineage distribution. Empty slices skipped."""
    import plotly.graph_objects as go

    labels, values, colours = [], [], []
    for lin in LINEAGES:
        n = int(lineage_counts.get(lin, 0))
        if n == 0:
            continue
        labels.append(f"{lin}  ({n})")
        values.append(n)
        colours.append(LINEAGE_COLOURS[lin])

    if not values:
        # Empty pie placeholder
        fig = go.Figure(go.Pie(
            labels=["No neighbours classified"],
            values=[1], marker_colors=["#E0E0E0"], hole=0.5,
            textinfo="label",
        ))
    else:
        fig = go.Figure(go.Pie(
            labels=labels, values=values, hole=0.5,
            marker=dict(colors=colours, line=dict(color="white", width=2)),
            textinfo="label+percent",
            hovertemplate="<b>%{label}</b><br>%{percent}<extra></extra>",
        ))
    fig.update_layout(
        height=240, margin=dict(l=10, r=10, t=10, b=10),
        showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ------------------------------------------------------------
# Spatial layout map (target + neighbours as dots)
# ------------------------------------------------------------

def spatial_layout_figure(neighbour_summary, *, radius_px: Optional[float] = None):
    """Scatter showing target cell at (0, 0) + each neighbour at its real
    (dx, dy) offset from the target. Dots colour-coded by lineage.

    The pixel coordinate frame: y is flipped so 'up' on the figure maps to
    smaller registered-H&E y values (more natural for H&E orientation).
    """
    import plotly.graph_objects as go

    radius = float(radius_px or neighbour_summary.radius_px)

    # Target cell — large black-edged red dot at origin.
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[0], y=[0], mode="markers+text",
        marker=dict(size=22, color="#FFD600",
                    line=dict(color="black", width=2)),
        text=["★"], textposition="middle center",
        textfont=dict(size=12, color="black"),
        name="Target cell",
        hovertemplate=(f"<b>cell {neighbour_summary.target_cell_id}</b><br>"
                       f"target<extra></extra>"),
    ))

    # Group neighbours by lineage for legend separation.
    by_lin: dict = {}
    for n in neighbour_summary.nearest_cells:
        by_lin.setdefault(n.lineage, []).append(n)

    for lin, neigh_list in by_lin.items():
        # In an image, +y points DOWN on screen; flip to get a natural map view.
        fig.add_trace(go.Scatter(
            x=[n.dx_px for n in neigh_list],
            y=[-n.dy_px for n in neigh_list],
            mode="markers",
            marker=dict(
                size=14, color=LINEAGE_COLOURS.get(lin, "#9E9E9E"),
                line=dict(color="white", width=1),
            ),
            name=lin,
            text=[f"cell {n.cell_id}<br>{n.subtype}<br>{n.distance_px:.0f} px" for n in neigh_list],
            hovertemplate="<b>%{text}</b><extra></extra>",
        ))

    # Radius circle.
    fig.add_shape(
        type="circle",
        xref="x", yref="y",
        x0=-radius, x1=radius, y0=-radius, y1=radius,
        line=dict(color="rgba(0,0,0,0.25)", width=1, dash="dot"),
    )

    # Square the axes so distances aren't visually distorted.
    lim = radius * 1.10
    fig.update_layout(
        height=320, margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(range=[-lim, lim], showgrid=False, zeroline=False,
                   showticklabels=False, scaleanchor="y", scaleratio=1),
        yaxis=dict(range=[-lim, lim], showgrid=False, zeroline=False,
                   showticklabels=False),
        plot_bgcolor="#FAFAFA",
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.02, yanchor="top",
                    bgcolor="rgba(0,0,0,0)"),
    )
    return fig
