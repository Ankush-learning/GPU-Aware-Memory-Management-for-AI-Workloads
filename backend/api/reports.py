"""Research report generation, CSV/JSON/Markdown export, and baseline figure serving."""

import json
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse, Response

from backend.core.config import RESULTS_DASHBOARD_DIR, RESULTS_GRAPHS_DIR
from backend.core.security import ensure_safe_subpath, validate_experiment_id, validate_safe_filename
from backend.services.report_generator import generate_experiment_report, render_report_markdown
from backend.services.results_parser import CATEGORY_FILES

router = APIRouter(prefix="/api/reports", tags=["Reports"])


@router.get("/graphs/list")
def list_research_graphs() -> list[str]:
    if not RESULTS_GRAPHS_DIR.is_dir():
        return []
    return sorted(f.name for f in RESULTS_GRAPHS_DIR.iterdir() if f.is_file() and f.suffix.lower() == ".png")


@router.get("/graphs/{filename}")
def get_research_graph(filename: str) -> FileResponse:
    validate_safe_filename(filename)
    target = ensure_safe_subpath(RESULTS_GRAPHS_DIR, RESULTS_GRAPHS_DIR / filename)
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"Graph '{filename}' not found.")
    return FileResponse(path=target, media_type="image/png", filename=filename)


@router.get("/{experiment_id}")
def get_report(experiment_id: str) -> dict:
    if experiment_id != "baseline":
        validate_experiment_id(experiment_id)
    try:
        return generate_experiment_report(experiment_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{experiment_id}/export")
def export_report(
    experiment_id: str,
    format: str = Query(default="json", pattern="^(json|csv|markdown)$"),
) -> Response:
    if experiment_id != "baseline":
        validate_experiment_id(experiment_id)

    if format == "csv":
        if experiment_id == "baseline":
            raise HTTPException(status_code=400, detail="Select a specific experiment_id for single-CSV export, or use json/markdown for baseline.")
        exp_dir = ensure_safe_subpath(RESULTS_DASHBOARD_DIR, RESULTS_DASHBOARD_DIR / experiment_id)
        meta_path = exp_dir / "metadata.json"
        if not meta_path.is_file():
            raise HTTPException(status_code=404, detail=f"Experiment '{experiment_id}' not found.")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        csv_name = CATEGORY_FILES[meta["experiment_type"]][0]
        csv_path = exp_dir / "processed" / csv_name
        if not csv_path.is_file():
            raise HTTPException(status_code=404, detail="CSV results not found for this experiment.")
        return FileResponse(path=csv_path, media_type="text/csv", filename=f"{experiment_id}_{csv_name}")

    try:
        report = generate_experiment_report(experiment_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if format == "markdown":
        md = render_report_markdown(report)
        return PlainTextResponse(
            content=md,
            media_type="text/markdown",
            headers={"Content-Disposition": f'attachment; filename="report_{experiment_id}.md"'},
        )

    return Response(
        content=json.dumps(report, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="report_{experiment_id}.json"'},
    )
