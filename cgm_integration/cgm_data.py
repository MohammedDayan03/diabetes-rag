"""Vendor-neutral CGM export ingestion and descriptive summaries.

This module does not diagnose, recommend treatment, or infer clinical events.
It accepts timestamped glucose measurements from an exported CSV file.
Required CSV columns: timestamp, glucose, unit. Optional: device, source,
patient_id. Timestamps must include an explicit UTC offset or be UTC ('Z').
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, pstdev
from typing import Iterable, Optional


class CGMDataError(ValueError):
    """Raised when a CGM export is malformed or unsafe to interpret."""


@dataclass(frozen=True)
class GlucoseReading:
    timestamp: datetime
    glucose_mg_dl: float
    unit_original: str
    device: Optional[str] = None
    source: Optional[str] = None
    patient_id: Optional[str] = None


def _parse_timestamp(value: str) -> datetime:
    raw = value.strip()
    if not raw:
        raise CGMDataError("Timestamp is empty")
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise CGMDataError(f"Invalid ISO-8601 timestamp: {value!r}") from exc
    if parsed.tzinfo is None:
        raise CGMDataError("Timestamp must include timezone/UTC offset; naive local times are rejected")
    return parsed.astimezone(timezone.utc)


def _to_mg_dl(value: str, unit: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise CGMDataError(f"Invalid glucose value: {value!r}") from exc
    if not math.isfinite(number) or number <= 0:
        raise CGMDataError("Glucose must be a finite positive number")
    normalized = unit.strip().lower().replace(" ", "")
    if normalized in {"mg/dl", "mgdl"}:
        result = number
    elif normalized in {"mmol/l", "mmoll"}:
        result = number * 18.0182
    else:
        raise CGMDataError(f"Unsupported glucose unit: {unit!r}")
    if not 10 <= result <= 1000:
        raise CGMDataError("Glucose value outside broad plausibility bounds; check source units/data")
    return result


def read_cgm_csv(path: str | Path, *, expected_patient_id: str | None = None) -> list[GlucoseReading]:
    """Read and validate a CGM CSV; sort chronologically and reject duplicates."""
    readings: list[GlucoseReading] = []
    with Path(path).open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"timestamp", "glucose", "unit"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise CGMDataError("CSV must contain timestamp, glucose, and unit columns")
        for line_no, row in enumerate(reader, start=2):
            try:
                patient_id = (row.get("patient_id") or "").strip() or None
                if expected_patient_id is not None and patient_id != expected_patient_id:
                    raise CGMDataError("Patient identifier missing or does not match expected patient")
                unit = (row.get("unit") or "").strip()
                readings.append(GlucoseReading(
                    timestamp=_parse_timestamp(row.get("timestamp") or ""),
                    glucose_mg_dl=_to_mg_dl(row.get("glucose") or "", unit),
                    unit_original=unit,
                    device=(row.get("device") or "").strip() or None,
                    source=(row.get("source") or "").strip() or "csv_import",
                    patient_id=patient_id,
                ))
            except CGMDataError as exc:
                raise CGMDataError(f"CSV line {line_no}: {exc}") from exc
    readings.sort(key=lambda item: item.timestamp)
    timestamps = [item.timestamp for item in readings]
    if len(timestamps) != len(set(timestamps)):
        raise CGMDataError("Duplicate timestamps found; resolve duplicates at source before analysis")
    return readings


def summarize_readings(readings: Iterable[GlucoseReading], *, gap_threshold_minutes: int = 20) -> dict:
    """Return descriptive statistics and data-quality indicators only."""
    items = sorted(list(readings), key=lambda item: item.timestamp)
    if not items:
        raise CGMDataError("No valid glucose readings available")
    values = [item.glucose_mg_dl for item in items]
    intervals = [(b.timestamp - a.timestamp).total_seconds() / 60 for a, b in zip(items, items[1:])]
    gaps = [minutes for minutes in intervals if minutes > gap_threshold_minutes]
    return {
        "reading_count": len(items),
        "start_utc": items[0].timestamp.isoformat(),
        "end_utc": items[-1].timestamp.isoformat(),
        "mean_glucose_mg_dl": round(mean(values), 2),
        "median_glucose_mg_dl": round(sorted(values)[len(values)//2] if len(values)%2 else (sorted(values)[len(values)//2-1]+sorted(values)[len(values)//2])/2, 2),
        "min_glucose_mg_dl": round(min(values), 2),
        "max_glucose_mg_dl": round(max(values), 2),
        "standard_deviation_mg_dl": round(pstdev(values), 2) if len(values) > 1 else 0.0,
        "largest_sampling_gap_minutes": round(max(intervals), 2) if intervals else None,
        "gaps_over_threshold": len(gaps),
        "gap_threshold_minutes": gap_threshold_minutes,
        "units_normalized_to": "mg/dL",
        "interpretation": "Descriptive data summary only; not a diagnosis or treatment recommendation.",
    }


def summary_for_rag(summary: dict) -> str:
    """Serialize a compact, provenance-aware context block for retrieval."""
    fields = (
        "reading_count", "start_utc", "end_utc", "mean_glucose_mg_dl",
        "median_glucose_mg_dl", "min_glucose_mg_dl", "max_glucose_mg_dl",
        "standard_deviation_mg_dl", "largest_sampling_gap_minutes",
        "gaps_over_threshold", "gap_threshold_minutes",
    )
    lines = ["CGM EXPORT SUMMARY (descriptive; not a diagnosis or treatment instruction):"]
    lines.extend(f"- {key}: {summary.get(key)}" for key in fields)
    lines.append("- Values are normalized to mg/dL; source timestamps normalized to UTC.")
    lines.append("- Do not infer medication changes, diagnosis, or clinical events from this summary.")
    return "\n".join(lines)
