"""Field normalizers. Used both when storing values and when evaluating
extraction (exact match *after* normalization)."""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any

_DATE_FORMATS = ["%Y-%m-%d", "%m/%d/%Y", "%m-%d-%Y", "%B %d, %Y", "%B %d %Y", "%b %d, %Y", "%b %d %Y", "%d %B %Y"]


def norm_date(v: str) -> str | None:
    s = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", str(v).strip().rstrip("."))
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def norm_phone(v: str) -> str | None:
    d = re.sub(r"\D", "", str(v))
    if len(d) == 11 and d.startswith("1"):
        d = d[1:]
    return f"({d[:3]}) {d[3:6]}-{d[6:]}" if len(d) == 10 else None


def norm_text(v: str) -> str:
    return re.sub(r"\s+", " ", str(v)).strip().lower().rstrip(".")


def norm_list(v: Any) -> list[str]:
    items = v if isinstance(v, list) else [v]
    return sorted({norm_text(i) for i in items if str(i).strip()})


NORMALIZERS = {
    "dob": norm_date,
    "phone": norm_phone,
    "needs": norm_list,
    "symptoms_mentioned": norm_list,
}


def normalize(key: str, value: Any) -> Any:
    if value is None:
        return None
    fn = NORMALIZERS.get(key)
    if fn:
        return fn(value)
    return norm_text(value)
