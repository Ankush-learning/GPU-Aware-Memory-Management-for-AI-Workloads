"""Research report generator producing JSON and Markdown summaries from real experiment data."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.core.config import RESULTS_DASHBOARD_DIR, RESULTS_PROCESSED_DIR
from backend.services.results_parser import (
    CATEGORY_FILES,
    compute_comparison_findings,
    load_category_analytics,
    parse_csv_file,
    parse_json_file,
)


def generate_experiment_report(experiment_id: str) -> dict[str, Any]:
    """Generate a structured research report for a dashboard run or 'baseline'."""
    if experiment_id == "baseline":
        alloc = load_category_analytics("allocation", "baseline")["rows"]
        frag = load_category_analytics("fragmentation", "baseline")["rows"]
        reuse = load_category_analytics("reuse", "baseline")["rows"]
        conc = load_category_analytics("concurrent", "baseline")["rows"]
        train = load_category_analytics("training", "baseline")["rows"]
        env_report = parse_json_file(RESULTS_PROCESSED_DIR / "environment_report.json") or {}
        findings = compute_comparison_findings(alloc, frag, reuse, conc, train)
        return {
            "report_id": "baseline",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "Full 5-Benchmark Repository Baseline",
            "environment": env_report,
            "sections": {
                "allocation": alloc,
                "fragmentation": frag,
                "reuse": reuse,
                "concurrent": conc,
                "training": train,
            },
            "findings": findings,
        }

    exp_dir = RESULTS_DASHBOARD_DIR / experiment_id
    meta_path = exp_dir / "metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Experiment '{experiment_id}' not found.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    exp_type = meta["experiment_type"]
    csv_name = CATEGORY_FILES[exp_type][0]
    rows = parse_csv_file(exp_dir / "processed" / csv_name)

    return {
        "report_id": experiment_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": f"Experiment: {exp_type}",
        "metadata": meta,
        "rows": rows,
    }


def render_report_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# GPU-Aware Memory Management Research Report ({report['report_id']})",
        "",
        f"- **Generated (UTC):** {report['generated_at_utc']}",
        f"- **Scope:** {report['scope']}",
        "",
    ]

    if "metadata" in report:
        meta = report["metadata"]
        env = meta.get("environment", {})
        lines.extend([
            "## Reproducibility Metadata",
            f"- **Experiment Type:** `{meta.get('experiment_type')}`",
            f"- **Allocators:** `{', '.join(meta.get('allocators', []))}`",
            f"- **Parameters:** `{json.dumps(meta.get('parameters', {}))}`",
            f"- **Status:** `{meta.get('status')}` (duration: `{meta.get('duration_seconds')}s`)",
            f"- **GPU:** `{env.get('gpu_model')}` (Driver `{env.get('driver_version')}`)",
            f"- **Runtime:** Python `{env.get('python_version')}`, PyTorch `{env.get('pytorch_version')}`, CUDA `{env.get('cuda_version')}`",
            f"- **Git Commit:** `{env.get('git_commit')}`",
            "",
            "## Measured Results",
            "",
        ])
        rows = report.get("rows", [])
        if rows:
            headers = list(rows[0].keys())
            lines.append("| " + " | ".join(headers) + " |")
            lines.append("| " + " | ".join("---" for _ in headers) + " |")
            for r in rows:
                lines.append("| " + " | ".join(str(r.get(h, "")) for h in headers) + " |")
        else:
            lines.append("_No CSV rows recorded for this experiment._")
    else:
        findings = report.get("findings", {})
        lines.append("## Key Findings (Calculated from Measured CSVs)")
        for title, key in (
            ("Where `gpu_aware` Performs Better", "gpu_aware_advantages"),
            ("Where `pytorch_native` Performs Better", "pytorch_native_advantages"),
            ("Where `naive_cuda` Performs Worse", "naive_cuda_bottlenecks"),
            ("Performance Trade-offs", "trade_offs"),
            ("Experimental Limitations", "limitations"),
        ):
            lines.append(f"### {title}")
            for item in findings.get(key, []):
                lines.append(f"- {item}")
            lines.append("")

        for sec_name, rows in report.get("sections", {}).items():
            lines.append(f"## Section: {sec_name.title()}")
            if rows:
                headers = list(rows[0].keys())
                lines.append("| " + " | ".join(headers) + " |")
                lines.append("| " + " | ".join("---" for _ in headers) + " |")
                for r in rows:
                    lines.append("| " + " | ".join(str(r.get(h, "")) for h in headers) + " |")
            lines.append("")

    return "\n".join(lines)
