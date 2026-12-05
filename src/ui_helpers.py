"""UI rendering helpers (color-coded SVG decision DAG and sample policy loader)."""

from __future__ import annotations

import html
from pathlib import Path

from config import SAMPLE_DOCS_DIR
from src.schemas import ExecutionGraph, StepTrace


def render_execution_dag_svg(graph: ExecutionGraph, steps: list[StepTrace]) -> str:
    """Render an ExecutionGraph + StepTrace statuses as a clean inline SVG diagram."""
    status_by_id = {s.node_id: s.status for s in steps}
    trace_by_id = {s.node_id: s for s in steps}

    # Add synthetic Estimator root node on the far left for full end-to-end visibility.
    all_nodes = [
        {
            "id": "estimator",
            "label": f"Estimator ({graph.estimate.source})",
            "sub": f"{graph.estimate.complexity} / {graph.estimate.risk}",
            "status": "completed",
            "col": 0,
        }
    ]

    # Assign column layers via longest path from roots
    depth: dict[str, int] = {}
    for node in graph.nodes:
        if not node.depends_on:
            depth[node.id] = 1
        else:
            depth[node.id] = max(depth.get(dep, 1) for dep in node.depends_on) + 1

    for node in graph.nodes:
        st = status_by_id.get(node.id, "pending")
        tr = trace_by_id.get(node.id)
        sub = f"{tr.latency_ms:.0f}ms | ${tr.cost_usd:.5f}" if tr and tr.status == "completed" else st
        all_nodes.append(
            {
                "id": node.id,
                "label": node.label,
                "sub": sub,
                "status": st,
                "col": depth[node.id],
            }
        )

    # Group by column for vertical positioning
    by_col: dict[int, list[dict]] = {}
    for item in all_nodes:
        by_col.setdefault(item["col"], []).append(item)

    max_col = max(by_col.keys()) if by_col else 1
    max_rows = max(len(v) for v in by_col.values()) if by_col else 1

    box_w = 178
    box_h = 56
    col_gap = 46
    row_gap = 24
    pad_x = 18
    pad_y = 18

    svg_w = pad_x * 2 + (max_col + 1) * box_w + max_col * col_gap
    svg_h = max(140, pad_y * 2 + max_rows * box_h + max(0, max_rows - 1) * row_gap)

    positions: dict[str, tuple[float, float]] = {}
    for col_idx, items in by_col.items():
        total_col_h = len(items) * box_h + max(0, len(items) - 1) * row_gap
        start_y = (svg_h - total_col_h) / 2.0
        x = pad_x + col_idx * (box_w + col_gap)
        for row_idx, item in enumerate(items):
            y = start_y + row_idx * (box_h + row_gap)
            positions[item["id"]] = (x, y)

    palette = {
        "completed": ("#E8F7EE", "#1E8E3E", "#0F5132"),
        "skipped": ("#F1F3F5", "#9AA0A6", "#5F6368"),
        "failed": ("#FDECEC", "#D93025", "#842029"),
        "budget_stopped": ("#FFF4E5", "#E37400", "#8A4B00"),
        "pending": ("#EEF3FE", "#3B82F6", "#1E3A8A"),
    }

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {svg_w} {svg_h}" '
        f'style="width:100%;max-width:{svg_w}px;height:auto;font-family:system-ui,-apple-system,sans-serif;">',
        "<defs>",
        '<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#64748B" />',
        "</marker>",
        "</defs>",
    ]

    # Edges from estimator to col==1 roots
    ex, ey = positions["estimator"]
    for item in by_col.get(1, []):
        tx, ty = positions[item["id"]]
        parts.append(
            f'<line x1="{ex + box_w}" y1="{ey + box_h / 2}" x2="{tx - 2}" y2="{ty + box_h / 2}" '
            f'stroke="#64748B" stroke-width="1.8" marker-end="url(#arrow)" />'
        )

    # Edges from graph.edges
    for edge in graph.edges:
        if edge.source in positions and edge.target in positions:
            sx, sy = positions[edge.source]
            tx, ty = positions[edge.target]
            dash = 'stroke-dasharray="5,4"' if edge.condition != "always" else ""
            parts.append(
                f'<line x1="{sx + box_w}" y1="{sy + box_h / 2}" x2="{tx - 2}" y2="{ty + box_h / 2}" '
                f'stroke="#64748B" stroke-width="1.8" {dash} marker-end="url(#arrow)" />'
            )

    # Nodes
    for item in all_nodes:
        x, y = positions[item["id"]]
        fill, stroke, text_color = palette.get(item["status"], palette["pending"])
        label = html.escape(item["label"][:24])
        sub = html.escape(item["sub"][:26])
        parts.append(
            f'<rect x="{x}" y="{y}" width="{box_w}" height="{box_h}" rx="10" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="2" />'
        )
        parts.append(
            f'<text x="{x + box_w / 2}" y="{y + 23}" text-anchor="middle" '
            f'font-size="12" font-weight="600" fill="{text_color}">{label}</text>'
        )
        parts.append(
            f'<text x="{x + box_w / 2}" y="{y + 42}" text-anchor="middle" '
            f'font-size="10.5" fill="{text_color}" opacity="0.88">{sub}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def load_sample_policy_files(docs_dir: Path = SAMPLE_DOCS_DIR) -> list[dict[str, str]]:
    """Load raw sample markdown documents for display in the UI."""
    if not docs_dir.exists():
        return []
    docs: list[dict[str, str]] = []
    for path in sorted(docs_dir.glob("*.md")):
        docs.append({"filename": path.name, "content": path.read_text(encoding="utf-8")})
    return docs
