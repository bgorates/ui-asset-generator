"""Benchmark logging utilities for thesis evaluation and performance tracking."""

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BENCHMARK_DIR = Path(__file__).resolve().parent.parent / "benchmarks"
BENCHMARK_CSV = BENCHMARK_DIR / "generation_log.csv"

FIELDNAMES = [
    "timestamp_utc",
    "model_id",
    "model_repo",
    "style_id",
    "prompt",
    "width",
    "height",
    "steps",
    "guidance_scale",
    "seed",
    "remove_bg",
    "vectorize_svg",
    "generation_time_s",
    "postprocess_time_s",
    "total_time_s",
    "peak_vram_mb",
]


def log_generation(record: dict[str, Any]) -> None:
    """Append a single generation telemetry record to benchmarks/generation_log.csv."""
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    file_exists = BENCHMARK_CSV.exists() and BENCHMARK_CSV.stat().st_size > 0

    row = {field: record.get(field, "") for field in FIELDNAMES}
    if not row["timestamp_utc"]:
        row["timestamp_utc"] = datetime.now(timezone.utc).isoformat()

    with BENCHMARK_CSV.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def read_benchmarks(limit: int = 50) -> dict[str, Any]:
    """Read recent benchmark entries and compute per-model summary statistics."""
    if not BENCHMARK_CSV.exists():
        return {"total_runs": 0, "summary_by_model": {}, "recent": []}

    rows: list[dict[str, str]] = []
    with BENCHMARK_CSV.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    by_model: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_model.setdefault(row["model_id"], []).append(row)

    summary: dict[str, dict[str, Any]] = {}
    for model_id, m_rows in by_model.items():
        gen_times = [float(r["generation_time_s"]) for r in m_rows if r.get("generation_time_s")]
        vrams = [float(r["peak_vram_mb"]) for r in m_rows if r.get("peak_vram_mb")]
        summary[model_id] = {
            "runs": len(m_rows),
            "avg_generation_time_s": round(sum(gen_times) / len(gen_times), 3) if gen_times else 0.0,
            "avg_peak_vram_mb": round(sum(vrams) / len(vrams), 1) if vrams else 0.0,
            "max_peak_vram_mb": round(max(vrams), 1) if vrams else 0.0,
        }

    return {
        "total_runs": len(rows),
        "summary_by_model": summary,
        "recent": list(reversed(rows[-limit:])),
    }
