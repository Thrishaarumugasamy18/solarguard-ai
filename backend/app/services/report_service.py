"""PDF (single inspection) and CSV (batch / history) exports built from real saved/analysed data."""
from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from ..config import settings
from .recommendations import DISCLAIMER, GRADCAM_EXPLANATION, SEVERITY_UNAVAILABLE

NAVY = colors.HexColor("#12263f")
GREEN = colors.HexColor("#1f6f4a")
TIER_COLORS = {"normal": "#1f6f4a", "mild": "#9a7b00", "moderate": "#c2570c", "critical": "#b42318",
               "unrated": "#475467"}

CSV_COLUMNS = [
    ("id", "Inspection ID"), ("created_at", "Timestamp (UTC)"), ("filename", "Filename"),
    ("batch_name", "Batch"), ("predicted_class", "Predicted class"), ("confidence", "Confidence"),
    ("defect_class", "Defect class"), ("defect_confidence", "Defect confidence"),
    ("severity_class", "Severity class"), ("severity_confidence", "Severity confidence"),
    ("tier", "Priority tier"), ("recommendation", "Recommendation"),
    ("review_status", "Review status"), ("maintenance_status", "Maintenance status"),
    ("planned_date", "Planned inspection date"), ("notes", "Notes"),
]


def _safe_cell(value: Any) -> Any:
    """Neutralise spreadsheet formula injection (filenames and notes are user-controlled)."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def rows_to_csv(rows: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow([label for _, label in CSV_COLUMNS])
    for r in rows:
        line = []
        for key, _ in CSV_COLUMNS:
            v = r.get(key)
            if key in ("confidence", "defect_confidence", "severity_confidence") and v is not None:
                v = f"{v:.4f}"
            if key in ("severity_class",) and not r.get("severity_available"):
                v = "Not available"
            line.append(_safe_cell("" if v is None else v))
        w.writerow(line)
    return buf.getvalue()


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v * 100:.1f}%"


def _image(path: Path | None, width: float) -> RLImage | None:
    if not path or not path.is_file():
        return None
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
    return RLImage(str(path), width=width, height=width * h / w)


def build_pdf(row: dict[str, Any], image_paths: dict[str, Path | None]) -> bytes:
    """row = repository row (saved inspection). image_paths keys: display, heatmap, overlay."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm,
                            title=f"Inspection report {row['id']}", author=settings.app_name)
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=NAVY, fontSize=20, alignment=0, spaceAfter=2)
    sub = ParagraphStyle("sub", parent=ss["Normal"], textColor=colors.HexColor("#475467"), fontSize=9)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=GREEN, fontSize=12, spaceBefore=10, spaceAfter=4)
    body = ParagraphStyle("body", parent=ss["Normal"], fontSize=9.5, leading=13)
    small = ParagraphStyle("small", parent=body, fontSize=8, textColor=colors.HexColor("#475467"))

    def P(text: str, style=body) -> Paragraph:
        from xml.sax.saxutils import escape
        return Paragraph(escape(str(text)).replace("\n", "<br/>"), style)

    tier = row["tier"]
    tier_label = {"normal": "Normal", "mild": "Mild", "moderate": "Moderate", "critical": "Critical",
                  "unrated": "Defective - severity not estimated"}.get(tier, tier)
    story: list[Any] = [
        P(settings.app_name, h1),
        P(f"{settings.app_subtitle}", sub),
        P(settings.project_title, sub),
        Spacer(1, 6),
    ]

    meta = [
        ["Inspection ID", row["id"], "Timestamp (UTC)", row["created_at"]],
        ["Image file", row["filename"], "Model", row.get("model_name") or "n/a"],
        ["Batch", row.get("batch_name") or "Single inspection", "Review status", row["review_status"].replace("_", " ")],
    ]
    t = Table([[P(c, small if i % 2 == 0 else body) for i, c in enumerate(r)] for r in meta],
              colWidths=[28 * mm, 58 * mm, 30 * mm, 58 * mm])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d0d5dd")),
                           ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f2f4f7")),
                           ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#f2f4f7")),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    story += [t, P("AI prediction", h2)]

    pred = [["Task", "Result", "Model probability"]]
    pred.append(["Defect class",
                 row["defect_class"] if row["defect_available"] else "Not available for this model",
                 _pct(row["defect_confidence"]) if row["defect_available"] else "-"])
    pred.append(["Severity",
                 row["severity_class"] if row["severity_available"] else SEVERITY_UNAVAILABLE,
                 _pct(row["severity_confidence"]) if row["severity_available"] else "-"])
    if row.get("severity_dataset_label"):
        pred.append(["Dataset label of predicted severity class", row["severity_dataset_label"], "-"])
    pt = Table([[P(c) for c in r] for r in pred], colWidths=[50 * mm, 84 * mm, 40 * mm])
    pt.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d0d5dd"))]))
    # header row text must be white: rebuild header cells with a white style
    white = ParagraphStyle("w", parent=body, textColor=colors.white)
    pt._cellvalues[0] = [P(c, white) for c in pred[0]]
    story += [pt, Spacer(1, 4)]

    story.append(Table([[P(f"Priority: {tier_label}", ParagraphStyle(
        "tier", parent=body, textColor=colors.white, fontSize=11, leading=14))]],
        colWidths=[174 * mm], style=TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(TIER_COLORS.get(tier, "#475467"))),
            ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5)])))
    story += [P("Maintenance recommendation", h2), P(row.get("recommendation") or "-"),
              P("This is a suggestion, not an engineering decision.", small)]
    if row.get("explanation"):
        story += [P("Explanation", h2), P(row["explanation"])]
    for w in row.get("warnings") or []:
        story.append(P(f"Note: {w}", small))

    imgs = [("Original image", image_paths.get("display")), ("Grad-CAM heatmap", image_paths.get("heatmap")),
            ("Grad-CAM overlay", image_paths.get("overlay"))]
    imgs = [(label, _image(p, 46 * mm)) for label, p in imgs if p]
    story.append(P("Images and explainability", h2))
    if imgs:
        cells = [[i for _, i in imgs], [P(label, small) for label, _ in imgs]]
        it = Table(cells, colWidths=[58 * mm] * len(imgs))
        it.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story.append(it)
        if row.get("gradcam_available"):
            story += [Spacer(1, 3), P(GRADCAM_EXPLANATION, small)]
        else:
            story.append(P("No Grad-CAM visualisation was generated for this inspection.", small))
    else:
        story.append(P("Images were not stored for this inspection (storage was switched off or the images were "
                       "deleted), so none can be shown here.", small))

    story += [P("Engineer notes", h2),
              P(row.get("notes") or "No notes recorded."),
              P(f"Maintenance status: {row['maintenance_status'].replace('_', ' ')}"
                + (f"  |  Planned inspection date: {row['planned_date']}" if row.get("planned_date") else ""), body)]
    if row.get("maintenance_notes"):
        story.append(P(f"Maintenance notes: {row['maintenance_notes']}", body))
    story.append(KeepTogether([Spacer(1, 6), P("AI assessment disclaimer", h2), P(DISCLAIMER, small)]))

    def footer(canvas, _doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#667085"))
        canvas.drawString(18 * mm, 9 * mm, f"{settings.app_name} - report for {row['id']}")
        canvas.drawRightString(A4[0] - 18 * mm, 9 * mm, f"Page {_doc.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()
