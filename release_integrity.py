"""Frozen-file integrity helpers; no dataset or private backup is required."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def manifest():
    return json.loads((ROOT / "MODEL_MANIFEST.json").read_text(encoding="utf-8"))["models"]


def matches_release(relative):
    metadata = manifest()[relative]
    path = ROOT / relative
    if not path.is_file() or path.stat().st_size != metadata["bytes"]:
        return False
    return hashlib.sha256(path.read_bytes()).hexdigest() == metadata["sha256"]


def verify_weights():
    bad = [name for name in manifest() if not matches_release(name)]
    if bad:
        raise RuntimeError(f"Missing or changed frozen models: {bad}")
    return len(manifest())
