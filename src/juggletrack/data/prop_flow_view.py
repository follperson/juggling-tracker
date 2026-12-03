"""Self-contained, source-bound visualization for reviewed prop feature flow."""

from __future__ import annotations

import base64
import html
import os
import tempfile
from pathlib import Path
from string import Template

from juggletrack.eval.focal_track import _read_hashed
from juggletrack.eval.prop_masks import _SourceGallery, _decode_png, _native_png


_COLORS = {
    "target": "#f4c542",
    "hand": "#4ec5ff",
    "background": "#a8b0bb",
    "other_prop": "#d58aff",
    "unmarked": "#ffffff",
}


def _frame_bytes(manifest: Path, row, report: dict, expected_digest: str) -> bytes:
    raw, digest = _native_png(manifest, row)
    if digest != expected_digest:
        raise ValueError("source PNG differs from the computed score frame digest")
    _decode_png(raw, report["width"], report["height"])
    return raw


def _svg_panel(
    raw: bytes,
    width: int,
    height: int,
    features: list[tuple[str, list[dict]]],
    *,
    destination: bool,
    absent: bool,
) -> str:
    image = base64.b64encode(raw).decode("ascii")
    items = []
    for klass, rows in features:
        color = _COLORS[klass]
        for row in rows:
            if destination:
                point = row.get("end_px")
                if point is None:
                    continue
                x, y = point[0] + 0.5, point[1] + 0.5
                label = row.get("endpoint_label") or "unmarked"
                mark_false = klass == "target" and absent
                if mark_false:
                    items.append(
                        f'<circle class="mark {klass}" cx="{x:.2f}" cy="{y:.2f}" r="8" '
                        f'fill="none" stroke="#ff3b30" stroke-width="2.5" stroke-dasharray="3 2" '
                        f'data-class="{klass}" data-label="false target point"><title>False target point: '
                        f"{html.escape(row['status'])} track, destination reviewed absent</title></circle>"
                    )
                symbol = "circle" if label in ("target", "hand") else "path"
                if symbol == "circle":
                    shape = f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5.5" fill="{_COLORS[label]}" stroke="#111" stroke-width="1.2"/>'
                else:
                    shape = f'<path d="M{x - 5:.2f},{y - 5:.2f} L{x + 5:.2f},{y + 5:.2f} M{x + 5:.2f},{y - 5:.2f} L{x - 5:.2f},{y + 5:.2f}" stroke="{_COLORS[label]}" stroke-width="3"/>'
                sx, sy = row["start_px"][0] + 0.5, row["start_px"][1] + 0.5
                items.append(
                    f'<g class="mark {klass}" data-class="{klass}" data-label="{html.escape(label)}">'
                    f'<line x1="{sx:.2f}" y1="{sy:.2f}" x2="{x:.2f}" y2="{y:.2f}" '
                    f'stroke="{color}" stroke-width="1.5" opacity=".85"/>{shape}'
                    f"<title>{klass} endpoint on {html.escape(label)}; movement from source position</title></g>"
                )
            else:
                x, y = row["start_px"][0] + 0.5, row["start_px"][1] + 0.5
                if row["status"] == "accepted":
                    shape = f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5.5" fill="{color}" stroke="#111" stroke-width="1.3"/>'
                else:
                    shape = f'<path d="M{x - 5:.2f},{y - 5:.2f} L{x + 5:.2f},{y + 5:.2f} M{x + 5:.2f},{y - 5:.2f} L{x - 5:.2f},{y + 5:.2f}" stroke="#ff3b30" stroke-width="2.5"/>'
                items.append(
                    f'<g class="mark {klass}" data-class="{klass}">{shape}'
                    f"<title>{klass} source feature: {html.escape(row['status'])}</title></g>"
                )
    return (
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Frame with feature tracks">'
        f'<image width="{width}" height="{height}" href="data:image/png;base64,{image}"/>'
        + "".join(items)
        + "</svg>"
    )


def write_prop_flow_view(out: Path, manifest: Path, report: dict) -> None:
    """Write a new, self-contained HTML paired-frame view, never overwriting output."""
    gallery, gallery_sha = _read_hashed(manifest, _SourceGallery)
    if gallery_sha != report["manifest_sha256"]:
        raise ValueError("manifest differs from the computed score")
    if gallery.source_sha256 != report["source_sha256"]:
        raise ValueError("manifest source differs from the computed score")
    if len(report["frames"]) != 2:
        raise ValueError("prop-flow score must contain exactly two frames")
    raw_frames = []
    for frame in report["frames"]:
        matches = [r for r in gallery.frames if r.frame_idx == frame["frame_idx"]]
        if len(matches) != 1:
            raise ValueError("need exactly one gallery entry for each scored frame")
        raw = _frame_bytes(manifest, matches[0], report, frame["frame_png_sha256"])
        raw_frames.append(raw)

    features = [(name, score["features"]) for name, score in report["classes"].items()]
    absent = report["frames"][1]["visibility"] == "absent"
    panels = [
        _svg_panel(
            raw_frames[0],
            report["width"],
            report["height"],
            features,
            destination=False,
            absent=False,
        ),
        _svg_panel(
            raw_frames[1],
            report["width"],
            report["height"],
            features,
            destination=True,
            absent=absent,
        ),
    ]
    scores = []
    for name, score in report["classes"].items():
        supported = score["flow_destinations"].get(name, 0)
        stationary = score["stationary_destinations"].get(name, 0)
        scores.append(
            f"<tr><th>{html.escape(name.title())}</th><td>{score['sampled']}</td>"
            f"<td>{score['accepted']}</td><td>{supported}</td><td>{stationary}</td></tr>"
        )
    relative = report["target_minus_hand"]
    support = (
        f"Target movement relative to the hand was {relative['dx_px']:.2f} px horizontally "
        f"and {relative['dy_px']:.2f} px vertically ({relative['distance_px']:.2f} px overall)."
        if relative
        else "Too few endpoints landed on both reviewed regions to measure relative motion."
    )
    first, last = report["frames"]
    template = Path(__file__).with_name("prop_flow_view.html").read_text(encoding="utf-8")
    page = Template(template).substitute(
        focal=html.escape(str(report["focal_id"])),
        first=first["frame_idx"],
        last=last["frame_idx"],
        start_pts=f"{first['source_pts_s']:.6f}",
        end_pts=f"{last['source_pts_s']:.6f}",
        width=report["width"],
        height=report["height"],
        source_image=panels[0],
        destination_image=panels[1],
        scores="".join(scores),
        support=support,
        scope=(
            "Pixels checked against the original video"
            if report.get("original_video_verified")
            else "Pixels checked against the gallery PNGs"
        ),
    )
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=out.parent, prefix=f".{out.name}.", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(page)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, out)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
