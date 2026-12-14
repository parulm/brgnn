"""Figure 2: the 11-node MAPK/apoptosis network and its Boolean rules.

Layered top-down layout: the MAPK cascade on the left, the apoptosis arm on the
right, and the cross-edge MAPK1 -> BCL2 between them. KRAS, NRAS and HRAS are
drawn as inputs converging on the aggregate RAS node (RAS = KRAS | NRAS | HRAS);
TP53 has a dashed self-loop indicating that its state is computed from its own
[mutation, expression] features. Input relationships are dashed gray, Boolean-rule
edges solid black, and inhibitory rule edges end in a T-bar. Writes
pathway_structure.png next to this script.
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, Ellipse, FancyBboxPatch, Arc

OUT_DIR = Path(__file__).resolve().parent

COLOR_MAPK = "#a9c9e8"
COLOR_APOPTOSIS = "#e8a9a0"
COLOR_OMICS_BOX = "#d9d9d9"
EDGE_RULE = "#1a1a1a"
EDGE_OMICS = "#8a8a8a"

NODE_W, NODE_H = 1.5, 0.75
BOX_W, BOX_H = 1.15, 0.55

# Layered layout: MAPK cascade (left column, pairs side by side), apoptosis (right column)
pos = {
    "RAS":     (3.0, 11.0),
    "BRAF":    (2.0, 9.1),
    "RAF1":    (4.0, 9.1),
    "MAP2K1":  (2.0, 7.2),
    "MAP2K2":  (4.0, 7.2),
    "MAPK1":   (2.0, 5.3),
    "MAPK3":   (4.0, 5.3),
    "TP53":    (7.8, 9.1),
    "BAX":     (8.9, 7.2),
    "BCL2":    (6.7, 7.2),
    "CASP3":   (7.8, 5.3),
}
mapk_nodes = {"RAS", "BRAF", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3", "RAF1"}

#           source    target   inhibitory  curvature (0 = straight; +/- bows left/right of travel)
rule_edges = [
    ("RAS", "BRAF", False, 0.0), ("RAS", "RAF1", False, 0.0),
    ("MAPK1", "BRAF", True, 0.55), ("MAPK1", "RAF1", True, 0.0),  # routed clear of MAP2K1
    ("BRAF", "MAP2K1", False, 0.0), ("RAF1", "MAP2K2", False, 0.0),
    ("BRAF", "MAP2K2", False, 0.0), ("RAF1", "MAP2K1", False, 0.0),
    ("MAP2K1", "MAPK1", False, 0.0), ("MAP2K2", "MAPK3", False, 0.0),
    ("MAP2K1", "MAPK3", False, 0.0), ("MAP2K2", "MAPK1", False, 0.0),
    ("TP53", "BAX", False, 0.0),
    ("TP53", "BCL2", True, 0.0),
    ("MAPK1", "BCL2", False, 0.0),
    ("BAX", "CASP3", False, 0.0),
    ("BCL2", "CASP3", True, 0.0),
]

omics_boxes = {
    "KRAS": (0.2, 12.3),
    "NRAS": (1.8, 12.6),
    "HRAS": (3.5, 12.6),
}


def draw_ellipse_node(ax, name, color):
    x, y = pos[name]
    e = Ellipse((x, y), NODE_W, NODE_H, facecolor=color, edgecolor="#2a2a2a", linewidth=1.2, zorder=4)
    ax.add_patch(e)
    ax.text(x, y, name, ha="center", va="center", fontsize=9.5, fontweight="bold", zorder=5)


def draw_box_node(ax, name, xy):
    x, y = xy
    b = FancyBboxPatch((x - BOX_W / 2, y - BOX_H / 2), BOX_W, BOX_H,
                        boxstyle="round,pad=0.03,rounding_size=0.06",
                        facecolor=COLOR_OMICS_BOX, edgecolor="#5a5a5a", linewidth=1.0, zorder=4)
    ax.add_patch(b)
    ax.text(x, y, name, ha="center", va="center", fontsize=8.5, zorder=5)


def in_ellipse(point, center, half_w, half_h):
    dx, dy = point[0] - center[0], point[1] - center[1]
    return (dx / half_w) ** 2 + (dy / half_h) ** 2 <= 1.0


def bezier_point(p0, p1, p2, t):
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2


def bezier_tangent(p0, p1, p2, t):
    v = 2 * (1 - t) * (p1 - p0) + 2 * t * (p2 - p1)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def trimmed_bezier(src, dst, rad, margin=0.06, n=400):
    """Quadratic Bezier from src-center to dst-center, bowed by `rad` (as a
    fraction of the src-dst distance), trimmed to start/end just outside
    each node's ellipse. Returns the trimmed point array plus the exact
    tangent direction at the trimmed end (for arrowhead/T-bar orientation)."""
    p0, p2 = np.array(pos[src], dtype=float), np.array(pos[dst], dtype=float)
    mid = (p0 + p2) / 2
    v = p2 - p0
    perp = np.array([-v[1], v[0]])
    ctrl = mid + perp * rad

    ts = np.linspace(0, 1, n)
    pts = np.array([bezier_point(p0, ctrl, p2, t) for t in ts])

    half_w, half_h = NODE_W / 2 + margin, NODE_H / 2 + margin
    i_start = next(i for i in range(n) if not in_ellipse(pts[i], p0, half_w, half_h))
    i_end = next(i for i in range(n - 1, -1, -1) if not in_ellipse(pts[i], p2, half_w, half_h))

    trimmed = pts[i_start:i_end + 1]
    tangent_at_end = bezier_tangent(p0, ctrl, p2, ts[i_end])
    return trimmed, tangent_at_end


def draw_tbar(ax, tip, direction, half_width=0.14):
    direction = direction / np.linalg.norm(direction)
    perp = np.array([-direction[1], direction[0]])
    p0 = np.array(tip) + perp * half_width
    p1 = np.array(tip) - perp * half_width
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=EDGE_RULE, linewidth=2.2, solid_capstyle="round", zorder=4)


def draw_arrowhead(ax, tip, direction, color, size=0.16):
    direction = direction / np.linalg.norm(direction)
    perp = np.array([-direction[1], direction[0]])
    back = np.array(tip) - direction * size
    p_left = back + perp * size * 0.45
    p_right = back - perp * size * 0.45
    tri = plt.Polygon([tip, p_left, p_right], closed=True, color=color, zorder=4)
    ax.add_patch(tri)


def draw_rule_edge(ax, src, dst, inhibitory, rad):
    trimmed, tangent = trimmed_bezier(src, dst, rad, margin=0.1 if inhibitory else 0.02)
    ax.plot(trimmed[:, 0], trimmed[:, 1], color=EDGE_RULE, linewidth=1.4, zorder=3, solid_capstyle="round")
    if inhibitory:
        draw_tbar(ax, trimmed[-1], tangent)
    else:
        draw_arrowhead(ax, trimmed[-1], tangent, EDGE_RULE)


def draw_omics_edge(ax, src_xy, dst_name):
    p1 = np.array(pos[dst_name])
    v = p1 - np.array(src_xy)
    half_w, half_h = NODE_W / 2 + 0.02, NODE_H / 2 + 0.02
    ts = np.linspace(0, 1, 300)
    pts = np.array([np.array(src_xy) + v * t for t in ts])
    i_end = next(i for i in range(299, -1, -1) if not in_ellipse(pts[i], p1, half_w, half_h))
    trimmed = pts[: i_end + 1]
    ax.plot(trimmed[:, 0], trimmed[:, 1], color=EDGE_OMICS, linewidth=1.2,
            linestyle=(0, (4, 2)), zorder=2, solid_capstyle="round")
    draw_arrowhead(ax, trimmed[-1], v, EDGE_OMICS, size=0.14)


def draw_self_loop(ax, name):
    x, y = pos[name]
    loop_cx, loop_cy = x + NODE_W / 2 - 0.05, y + NODE_H / 2 - 0.05
    arc = Arc((loop_cx, loop_cy), 0.7, 0.7, angle=0, theta1=25, theta2=325,
              color=EDGE_OMICS, linewidth=1.2, linestyle=(0, (4, 2)), zorder=2)
    ax.add_patch(arc)
    tip_angle = np.radians(25)
    tip = np.array([loop_cx + 0.35 * np.cos(tip_angle), loop_cy + 0.35 * np.sin(tip_angle)])
    tangent = np.array([np.sin(tip_angle), -np.cos(tip_angle)])  # clockwise tangent at that angle
    draw_arrowhead(ax, tip, tangent, EDGE_OMICS, size=0.13)


def main():
    fig, ax = plt.subplots(figsize=(8.6, 9.0))
    ax.set_xlim(-0.6, 10.6)
    ax.set_ylim(4.5, 13.3)
    ax.set_aspect("equal")
    ax.axis("off")

    for node in pos:
        color = COLOR_MAPK if node in mapk_nodes else COLOR_APOPTOSIS
        draw_ellipse_node(ax, node, color)

    for name, xy in omics_boxes.items():
        draw_box_node(ax, name, xy)
        draw_omics_edge(ax, xy, "RAS")

    draw_self_loop(ax, "TP53")

    for src, dst, inhib, rad in rule_edges:
        draw_rule_edge(ax, src, dst, inhib, rad)

    from matplotlib.lines import Line2D
    legend_handles = [
        mpatches.Patch(facecolor=COLOR_MAPK, edgecolor="#2a2a2a", label="MAPK cascade node"),
        mpatches.Patch(facecolor=COLOR_APOPTOSIS, edgecolor="#2a2a2a", label="Apoptosis node"),
        mpatches.Patch(facecolor=COLOR_OMICS_BOX, edgecolor="#5a5a5a", label="Raw omics gene"),
        Line2D([0], [0], color=EDGE_RULE, linewidth=1.6, marker=">", markevery=[-1],
               markersize=9, label="Boolean rule — activating"),
        Line2D([0], [0], color=EDGE_RULE, linewidth=1.6, marker="|", markevery=[-1],
               markersize=12, markeredgewidth=2.2, label="Boolean rule — inhibitory (⊣)"),
        Line2D([0], [0], color=EDGE_OMICS, linewidth=1.3, linestyle=(0, (4, 2)), marker=">",
               markevery=[-1], markersize=8, label="Raw omics input"),
    ]
    ax.legend(handles=legend_handles, loc="center left", bbox_to_anchor=(1.01, 0.5),
              fontsize=8.3, frameon=True, framealpha=0.95, borderpad=0.9,
              handlelength=2.6, handletextpad=0.8, labelspacing=0.9)

    fig.tight_layout()
    out_path = OUT_DIR / "pathway_structure.png"
    fig.savefig(out_path, dpi=220, facecolor="white", bbox_inches="tight")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
