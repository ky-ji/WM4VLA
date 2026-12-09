#!/usr/bin/env python3
"""Draw K6 Tree self/cross-attention masks as a publication SVG.

The code mirrors the two K6 attention predicates at frame-group level. Each
matrix cell represents all patch-token pairs between two frame/context groups.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
from pathlib import Path
from xml.sax.saxutils import escape


FRAME_LABELS = ("O", "F1", "F2", "F3", "F4", "F5", "F6")
CONTEXT_LABELS = ("T5", "A1", "A2", "A3", "A4", "A5", "A6")

BG = "#FFFFFF"
INK = "#17212B"
MUTED = "#5E6B75"
GRID = "#B8C2C9"
MASKED = "#EEF2F4"
SELF = "#176B73"
BASE = "#E7A33E"
ACTION = "#D65A3A"
SOURCE = "#2C8C76"


def self_visible(query_frame: int, key_frame: int) -> bool:
    """K6 Tree self-attention: O sees O; Fd sees O and Fd."""

    return key_frame == 0 or key_frame == query_frame


def cross_visible(query_frame: int, key_context: int) -> bool:
    """K6 no-PAD cross mask for [T5, A1, ..., A6]."""

    if key_context == 0:
        return True
    action_index = key_context
    return query_frame > 0 and action_index <= query_frame


def _assert_truth_tables() -> None:
    expected_self = [
        [1, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0, 0],
        [1, 0, 0, 1, 0, 0, 0],
        [1, 0, 0, 0, 1, 0, 0],
        [1, 0, 0, 0, 0, 1, 0],
        [1, 0, 0, 0, 0, 0, 1],
    ]
    actual_self = [[int(self_visible(q, k)) for k in range(7)] for q in range(7)]
    assert actual_self == expected_self, (actual_self, expected_self)

    expected_cross = [
        [1, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0, 0],
        [1, 1, 1, 1, 0, 0, 0],
        [1, 1, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1, 1, 0],
        [1, 1, 1, 1, 1, 1, 1],
    ]
    actual_cross = [[int(cross_visible(q, k)) for k in range(7)] for q in range(7)]
    assert actual_cross == expected_cross, (actual_cross, expected_cross)


def esc(value: object) -> str:
    return escape(str(value))


def svg_text(
    x: float,
    y: float,
    value: str,
    *,
    size: int = 18,
    weight: str = "400",
    fill: str = INK,
    anchor: str = "start",
) -> str:
    return (
        f'<text x="{x}" y="{y}" font-family="Arial, Helvetica, sans-serif" '
        f'font-size="{size}px" font-weight="{weight}" fill="{fill}" '
        f'text-anchor="{anchor}">{esc(value)}</text>'
    )


def rect(
    x: float,
    y: float,
    width: float,
    height: float,
    fill: str,
    *,
    stroke: str = GRID,
    sw: float = 1.0,
    rx: float = 0.0,
) -> str:
    return (
        f'<rect x="{x}" y="{y}" width="{width}" height="{height}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" rx="{rx}"/>'
    )


def line(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    stroke: str = INK,
    sw: float = 1.5,
    dash: str | None = None,
) -> str:
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
        f'stroke="{stroke}" stroke-width="{sw}"{extra}/>'
    )


def arrow(x1: float, y1: float, x2: float, y2: float, stroke: str = SOURCE) -> str:
    return (
        line(x1, y1, x2, y2, stroke=stroke, sw=3)
        + f'<polygon points="{x2},{y2} {x2 - 12},{y2 - 6} {x2 - 12},{y2 + 6}" fill="{stroke}"/>'
    )


def draw_matrix(
    parts: list[str],
    *,
    x: float,
    y: float,
    cell: float,
    labels_x: tuple[str, ...],
    labels_y: tuple[str, ...],
    kind: str,
) -> None:
    rows = len(labels_y)
    cols = len(labels_x)
    left = x + 82
    top = y + 58
    parts.append(svg_text(left + cols * cell / 2, y - 12, "keys / context", size=15, fill=MUTED, anchor="middle"))
    parts.append(svg_text(x - 28, top + rows * cell / 2, "queries", size=15, fill=MUTED, anchor="middle"))
    for col, label in enumerate(labels_x):
        fill = SOURCE if kind == "self" and col == 0 else INK
        parts.append(svg_text(left + (col + 0.5) * cell, top - 18, label, size=17, weight="700", fill=fill, anchor="middle"))
    for row, label in enumerate(labels_y):
        fill = SOURCE if kind == "self" and row == 0 else INK
        parts.append(svg_text(left - 18, top + (row + 0.5) * cell + 6, label, size=17, weight="700", fill=fill, anchor="end"))

    for row in range(rows):
        for col in range(cols):
            visible = self_visible(row, col) if kind == "self" else cross_visible(row, col)
            if kind == "self":
                fill = SOURCE if visible and col == 0 else SELF if visible else MASKED
            else:
                fill = BASE if visible and col == 0 else ACTION if visible else MASKED
            parts.append(rect(left + col * cell, top + row * cell, cell, cell, fill, stroke=BG, sw=2))
    parts.append(rect(left, top, cols * cell, rows * cell, "none", stroke=GRID, sw=2))


def build_svg(width: int = 1800, height: int = 1070) -> str:
    _assert_truth_tables()
    p: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="{BG}"/>',
        svg_text(72, 72, "K6 no-PAD Tree attention mask", size=32, weight="700"),
        svg_text(72, 108, "One shared source O, six isolated futures F1...F6, and prefix-visible actions", size=18, fill=MUTED),
    ]

    left_x, right_x, top_y, cell = 92, 930, 210, 76
    p.append(svg_text(left_x, 160, "(a) Tree self-attention", size=22, weight="700"))
    p.append(svg_text(left_x, 190, "O -> O;  Fd -> O, Fd", size=17, fill=MUTED))
    draw_matrix(p, x=left_x, y=top_y, cell=cell, labels_x=FRAME_LABELS, labels_y=FRAME_LABELS, kind="self")

    p.append(svg_text(right_x, 160, "(b) Action-prefix cross-attention", size=22, weight="700"))
    p.append(svg_text(right_x, 190, "O -> T5;  Fd -> T5 + A1...Ad", size=17, fill=MUTED))
    draw_matrix(p, x=right_x, y=top_y, cell=cell, labels_x=CONTEXT_LABELS, labels_y=FRAME_LABELS, kind="cross")

    # Compact semantic arrows below the matrices.
    y = 850
    p.append(svg_text(90, y, "Packed latent", size=17, weight="700"))
    p.append(svg_text(90, y + 34, "[O, F1, F2, F3, F4, F5, F6]", size=19, fill=INK))
    p.append(arrow(390, y + 25, 570, y + 25, SOURCE))
    p.append(svg_text(590, y, "joint denoiser", size=17, weight="700"))
    p.append(svg_text(590, y + 34, "one forward; independent noise/timestep for each Fd", size=17, fill=MUTED))
    p.append(arrow(1220, y + 25, 1380, y + 25, ACTION))
    p.append(svg_text(1400, y, "decoded branches", size=17, weight="700"))
    p.append(svg_text(1400, y + 34, "six separate K1 clips, not one 30-frame video", size=17, fill=MUTED))

    # Legend and implementation note.
    legend_y = 970
    p.append(svg_text(90, legend_y, "Legend", size=17, weight="700"))
    legend = [(SOURCE, "shared source O / base T5"), (SELF, "visible self-attention"), (ACTION, "visible action prefix"), (MASKED, "masked / -inf")]
    for i, (color, label) in enumerate(legend):
        lx = 190 + i * 285
        p.append(rect(lx, legend_y - 17, 22, 22, color, stroke=GRID, sw=1))
        p.append(svg_text(lx + 32, legend_y, label, size=16, fill=MUTED))
    p.append(svg_text(90, 1025, "Self cells expand to (HpWp)x(HpWp); cross cells are HpWp x L_group. T5 denotes all base text tokens; no PAD key is materialized.", size=16, fill=MUTED))
    p.append("</svg>")
    return "\n".join(p) + "\n"


def svg_to_pdf(svg: str, output: Path, *, width: int = 1800, height: int = 1070) -> None:
    """Render the SVG to a vector PDF through the system librsvg/Cairo."""

    class RsvgRectangle(ctypes.Structure):
        _fields_ = [
            ("x", ctypes.c_double),
            ("y", ctypes.c_double),
            ("width", ctypes.c_double),
            ("height", ctypes.c_double),
        ]

    rsvg_name = ctypes.util.find_library("rsvg-2")
    cairo_name = ctypes.util.find_library("cairo")
    gobject_name = ctypes.util.find_library("gobject-2.0")
    if not rsvg_name or not cairo_name or not gobject_name:
        raise RuntimeError("PDF output requires the system librsvg and Cairo libraries")
    rsvg = ctypes.CDLL(rsvg_name)
    cairo = ctypes.CDLL(cairo_name)
    gobject = ctypes.CDLL(gobject_name)

    rsvg.rsvg_handle_new_from_data.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    rsvg.rsvg_handle_new_from_data.restype = ctypes.c_void_p
    rsvg.rsvg_handle_render_document.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(RsvgRectangle),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    rsvg.rsvg_handle_render_document.restype = ctypes.c_int
    cairo.cairo_pdf_surface_create.argtypes = [
        ctypes.c_char_p,
        ctypes.c_double,
        ctypes.c_double,
    ]
    cairo.cairo_pdf_surface_create.restype = ctypes.c_void_p
    cairo.cairo_create.argtypes = [ctypes.c_void_p]
    cairo.cairo_create.restype = ctypes.c_void_p
    cairo.cairo_show_page.argtypes = [ctypes.c_void_p]
    cairo.cairo_destroy.argtypes = [ctypes.c_void_p]
    cairo.cairo_surface_finish.argtypes = [ctypes.c_void_p]
    cairo.cairo_surface_destroy.argtypes = [ctypes.c_void_p]
    gobject.g_object_unref.argtypes = [ctypes.c_void_p]

    payload = svg.encode("utf-8")
    error = ctypes.c_void_p()
    handle = rsvg.rsvg_handle_new_from_data(payload, len(payload), ctypes.byref(error))
    if not handle:
        raise RuntimeError("librsvg could not parse the generated SVG")
    surface = cairo.cairo_pdf_surface_create(str(output).encode(), width, height)
    context = cairo.cairo_create(surface)
    viewport = RsvgRectangle(0.0, 0.0, float(width), float(height))
    try:
        rendered = rsvg.rsvg_handle_render_document(
            handle, context, ctypes.byref(viewport), ctypes.byref(error)
        )
        if not rendered:
            raise RuntimeError("librsvg could not render the generated SVG")
        cairo.cairo_show_page(context)
    finally:
        cairo.cairo_destroy(context)
        cairo.cairo_surface_finish(surface)
        cairo.cairo_surface_destroy(surface)
        gobject.g_object_unref(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("k6_attention_mask.svg"),
        help="output path ending in .svg or .pdf",
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    svg = build_svg()
    if args.output.suffix.lower() == ".svg":
        args.output.write_text(svg, encoding="utf-8")
    elif args.output.suffix.lower() == ".pdf":
        svg_to_pdf(svg, args.output)
    else:
        parser.error("output must end in .svg or .pdf")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
