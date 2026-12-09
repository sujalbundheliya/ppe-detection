"""Violation reports: JSON (machine-readable), HTML (browser) and PDF (to share or print)."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from ..classes import ITEM_LABELS

TEMPLATES = Path(__file__).parent / "templates"
LOGO = Path(__file__).resolve().parents[1] / "server" / "static" / "logo.png"  # the Navisafe shield


def logo_data_uri() -> str | None:
    """The logo inside the HTML report itself, so the report still shows it when copied elsewhere."""
    if not LOGO.is_file():
        return None
    return "data:image/png;base64," + base64.b64encode(LOGO.read_bytes()).decode("ascii")


def _rel(path: str | None, base: Path) -> str | None:
    if not path:
        return None
    return Path(os.path.relpath(path, base)).as_posix()


def report_rows(result) -> list[dict]:
    from ..video import fmt_t

    rows = []
    for e in result.events:
        d = e.to_dict()
        d["items_label"] = ", ".join(
            "No " + ITEM_LABELS.get(i, i).lower() + (f" ({e.notes[i]})" if e.notes.get(i) else "") for i in e.items
        )
        d["video_time"] = f"{fmt_t(e.start_t)} to {fmt_t(e.end_t)}"
        d["evidence_time"] = fmt_t(e.evidence.t)
        d["full_rel"] = _rel(d["evidence_full"], result.out_dir)
        d["crop_rel"] = _rel(d["evidence_crop"], result.out_dir)
        rows.append(d)
    return rows


def write_reports(result) -> None:
    out = Path(result.out_dir)
    rows = report_rows(result)
    data = {"summary": result.summary, "violations": [
        {k: v for k, v in r.items() if k not in ("full_rel", "crop_rel")} | {
            "evidence_full": r["full_rel"], "evidence_crop": r["crop_rel"]}
        for r in rows
    ]}
    result.report_json = out / "report.json"
    result.report_json.write_text(json.dumps(data, indent=2), encoding="utf-8")

    env = Environment(loader=FileSystemLoader(str(TEMPLATES)), autoescape=select_autoescape(["html"]))
    html = env.get_template("report.html.j2").render(s=result.summary, rows=rows, logo=logo_data_uri())
    result.report_html = out / "report.html"
    result.report_html.write_text(html, encoding="utf-8")

    from .pdf import write_pdf

    result.report_pdf = out / "report.pdf"
    write_pdf(result.report_pdf, result.summary, rows, out)
