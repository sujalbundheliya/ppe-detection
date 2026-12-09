"""PDF report with ReportLab (pure Python, no system libraries needed)."""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

RED = colors.HexColor("#c62828")


def _img(path: Path, max_w: float, max_h: float) -> Image | Paragraph:
    from reportlab.lib.utils import ImageReader

    try:
        iw, ih = ImageReader(str(path)).getSize()
    except Exception:  # noqa: BLE001 - missing or unreadable image
        return Paragraph("(image missing)", getSampleStyleSheet()["Normal"])
    s = min(max_w / iw, max_h / ih)
    return Image(str(path), width=iw * s, height=ih * s)


def write_pdf(path: Path, s: dict, rows: list[dict], base: Path) -> None:
    st = getSampleStyleSheet()
    small = st["BodyText"].clone("small", fontSize=8.5, leading=11)
    doc = SimpleDocTemplate(
        str(path), pagesize=A4, leftMargin=14 * mm, rightMargin=14 * mm,
        topMargin=14 * mm, bottomMargin=14 * mm, title=f"VZON.AI PPE report: {s['source']}",
    )
    W = A4[0] - 28 * mm
    P = lambda t, style=small: Paragraph(escape(str(t)), style)  # noqa: E731

    title = Paragraph("VZON.AI · PPE violation report", st["Title"].clone("brandTitle", alignment=0))
    from . import LOGO

    if LOGO.is_file():
        logo = _img(LOGO, 16 * mm, 18 * mm)
        head = Table([[logo, [title, Paragraph("PPE Safety Monitor · Powered by Navisafe", st["Normal"])]]],
                     colWidths=[20 * mm, W - 20 * mm])
        head.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
        story = [head]
    else:
        story = [title]
    sub = f"{s['source']} · {s['duration']} · processed {s['processed_at']}"
    if s.get("recording_start"):
        sub += f" · recording started {s['recording_start']}"
    story += [P(sub, st["Normal"]), Spacer(1, 6 * mm)]

    rate = f"{round(s['compliance_rate'] * 100)}%" if s.get("compliance_rate") is not None else "n/a"
    by_item = ", ".join(f"{k}: {v}" for k, v in s["violations_by_item"].items()) or "none"
    facts = [
        ["Violations", str(s["violations_total"]), "People tracked", str(s["people_tracked"])],
        ["People with a violation", str(s["people_with_violation"]), "Compliance rate", rate],
        ["PPE checked", ", ".join(s["ppe_checked"]), "By item", by_item],
        ["Model", f"{s['model']} ({s['imgsz']} px, {s['device']})", "Video",
         f"{s['resolution']}, {s['frames_analysed']}/{s['frames_total']} frames"],
    ]
    t = Table([[P(c) for c in r] for r in facts], colWidths=[W * 0.2, W * 0.3, W * 0.18, W * 0.32])
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
        ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke),
        ("BACKGROUND", (2, 0), (2, -1), colors.whitesmoke),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story += [t, Spacer(1, 6 * mm)]

    if rows:
        story.append(Paragraph("Violations", st["Heading2"]))
        head = ["ID", "Worker", "Violation", "Video time", "Duration", "Conf."]
        body = [[r["id"], f"T-{r['track_id']}", r["items_label"], r["video_time"],
                 f"{r['duration_s']} s", f"{r['confidence']:.2f}"] for r in rows]
        tt = Table([[P(c) for c in head]] + [[P(c) for c in r] for r in body],
                   colWidths=[W * 0.1, W * 0.1, W * 0.3, W * 0.26, W * 0.12, W * 0.12], repeatRows=1)
        tt.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
            ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke),
            ("TEXTCOLOR", (2, 1), (2, -1), RED),
        ]))
        story += [tt, PageBreak(), Paragraph("Evidence", st["Heading2"])]
        for r in rows:
            title = Paragraph(
                f"<b>{escape(r['id'])}</b> · Worker T-{r['track_id']} · "
                f"<font color='#c62828'>{escape(r['items_label'])}</font>", st["Heading4"])
            meta = f"Video time {r['video_time']} ({r['duration_s']} s)"
            if r.get("wall_start"):
                meta += f" · {r['wall_start']}"
            meta += f" · evidence frame {r['evidence_frame']} at {r['evidence_time']} · confidence {r['confidence']:.2f}"
            imgs = []
            if r.get("full_rel"):
                imgs.append(_img(base / r["full_rel"], W * 0.64, 80 * mm))
            if r.get("crop_rel"):
                imgs.append(_img(base / r["crop_rel"], W * 0.32, 80 * mm))
            parts = [title, P(meta)]
            if imgs:
                it = Table([imgs], colWidths=[W * 0.66, W * 0.34][: len(imgs)])
                it.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
                parts.append(it)
            story += [KeepTogether(parts), Spacer(1, 5 * mm)]
    else:
        story.append(P("No violations found.", st["Normal"]))

    story += [Spacer(1, 4 * mm), P("Automated detection. Review each violation before acting on it. "
                                   "Workers are identified by track ID only.")]
    doc.build(story)
