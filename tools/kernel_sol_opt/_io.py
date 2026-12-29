# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Zero-dependency structured I/O helpers (TOML / JSON + atomic writes)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import tomllib
from typing import Any

CLEARED_STATUSES: frozenset[str] = frozenset({"DONE_SOL", "DONE_WALL", "DONE_LATENCY_FLOOR", "DONE_BUDGET"})


def load_structured(path: Path | str) -> dict[str, Any]:
    """Load a `.toml` or `.json` mapping using Python stdlib only."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Structured file not found: {p}")
    suf = p.suffix.lower()
    if suf == ".toml":
        with p.open("rb") as fh:
            data = tomllib.load(fh)
    elif suf == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
    elif suf in (".yaml", ".yml"):
        raise ValueError(
            f"YAML input {p} is not supported in pure-stdlib tools.kernel_sol_opt; use .toml or .json."
        )
    else:
        raw = p.read_text(encoding="utf-8").strip()
        if raw.startswith("{"):
            data = json.loads(raw)
        else:
            data = tomllib.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level mapping in {p}, got {type(data).__name__}")
    return data


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text to ``path`` via sibling temp file + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
