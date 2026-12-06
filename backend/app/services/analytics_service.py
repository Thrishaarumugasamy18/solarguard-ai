"""Aggregations over *saved* inspection records. Nothing here invents or estimates data."""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from .recommendations import TIER_INFO, TIER_ORDER


def compute(rows: list[dict[str, Any]], model_status: dict[str, Any] | None = None) -> dict[str, Any]:
    total = len(rows)
    by_tier = Counter(r["tier"] for r in rows)

    def is_defective(r) -> bool:
        return r["tier"] != "normal"

    defective = sum(1 for r in rows if is_defective(r))
    critical = by_tier.get("critical", 0)

    class_counts = Counter(r["predicted_class"] or "Unknown" for r in rows)
    tier_dist = [{"tier": t, "label": TIER_INFO[t]["label"], "count": by_tier.get(t, 0)}
                 for t in TIER_ORDER if by_tier.get(t, 0) or t in ("normal", "mild", "moderate", "critical")]

    daily: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "defective": 0, "critical": 0})
    for r in rows:
        day = r["created_at"][:10]
        daily[day]["total"] += 1
        daily[day]["defective"] += 1 if is_defective(r) else 0
        daily[day]["critical"] += 1 if r["tier"] == "critical" else 0
    trend = [{"date": d, **v} for d, v in sorted(daily.items())]

    batches: dict[str, dict[str, Any]] = {}
    for r in rows:
        key = r["batch_id"] or "single"
        b = batches.setdefault(key, {"batch_id": r["batch_id"], "name": r["batch_name"] or "Single inspections",
                                     "total": 0, "normal": 0, "defective": 0, "critical": 0, "moderate": 0,
                                     "mild": 0, "unrated": 0, "last_at": r["created_at"]})
        b["total"] += 1
        b["last_at"] = max(b["last_at"], r["created_at"])
        if r["tier"] == "normal":
            b["normal"] += 1
        else:
            b["defective"] += 1
            b[r["tier"]] = b.get(r["tier"], 0) + 1
    batch_list = sorted(batches.values(), key=lambda b: b["last_at"], reverse=True)
    for b in batch_list:
        b["defect_rate"] = round(b["defective"] / b["total"], 4) if b["total"] else 0.0

    maint = Counter(r["maintenance_status"] for r in rows)
    review = Counter(r["review_status"] for r in rows)

    priority = [r for r in rows if r["tier"] in ("critical", "moderate", "unrated")
                and r["maintenance_status"] in ("pending", "under_maintenance")]
    priority.sort(key=lambda r: (TIER_ORDER.index(r["tier"]), r["created_at"]), reverse=False)
    priority_list = [{"id": r["id"], "filename": r["filename"], "tier": r["tier"],
                      "tier_label": TIER_INFO[r["tier"]]["label"], "predicted_class": r["predicted_class"],
                      "confidence": r["confidence"], "maintenance_status": r["maintenance_status"],
                      "planned_date": r["planned_date"], "created_at": r["created_at"]}
                     for r in priority[:8]]

    recent = [{"id": r["id"], "filename": r["filename"], "tier": r["tier"],
               "tier_label": TIER_INFO[r["tier"]]["label"], "predicted_class": r["predicted_class"],
               "confidence": r["confidence"], "created_at": r["created_at"],
               "review_status": r["review_status"]} for r in rows[:8]]

    return {
        "total": total,
        "normal": by_tier.get("normal", 0),
        "defective": defective,
        "critical": critical,
        "defect_rate": round(defective / total, 4) if total else None,
        "class_distribution": [{"name": k, "count": v} for k, v in class_counts.most_common()],
        "severity_distribution": tier_dist,
        "severity_model_used": any(r["severity_available"] for r in rows),
        "trend": trend,
        "batches": batch_list,
        "maintenance_status": [{"status": k, "count": v} for k, v in sorted(maint.items())],
        "review_status": [{"status": k, "count": v} for k, v in sorted(review.items())],
        "priority_list": priority_list,
        "recent": recent,
        "last_inspection_at": rows[0]["created_at"] if rows else None,
        "model": model_status,
        "data_source": "saved_inspections",
        "note": ("All figures are counts of saved model predictions. They are not measurements of energy loss, "
                 "power loss or financial impact."),
    }
