"""Input validation and path-traversal guards."""

import re
from pathlib import Path
from fastapi import HTTPException

from .config import ALLOWED_ALLOCATORS

_EXPERIMENT_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{3,96}$")
_SAFE_FILENAME_RE = re.compile(r"^[a-zA-Z0-9._-]{1,128}$")


def validate_experiment_id(experiment_id: str) -> str:
    if not _EXPERIMENT_ID_RE.match(experiment_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid experiment_id format. Only alphanumeric characters, underscores, and hyphens are allowed.",
        )
    return experiment_id


def validate_safe_filename(filename: str) -> str:
    if not _SAFE_FILENAME_RE.match(filename) or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    return filename


def validate_allocator_name(name: str) -> str:
    if name not in ALLOWED_ALLOCATORS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported allocator '{name}'. Must be one of: {', '.join(ALLOWED_ALLOCATORS)}.",
        )
    return name


def ensure_safe_subpath(base: Path, target: Path) -> Path:
    resolved_base = base.resolve()
    resolved_target = target.resolve()
    if resolved_base != resolved_target and resolved_base not in resolved_target.parents:
        raise HTTPException(status_code=403, detail="Access outside permitted directory is forbidden.")
    return resolved_target
