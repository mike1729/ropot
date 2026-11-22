"""Measure token readiness for the full pinned monitor-training view on CPU."""

import json
from math import inf
from pathlib import Path

from . import pinning, prepare
from .rendering import Renderer


def preflight_view(prepared_root, export_root, tokenizer_root, settings_path, *, expected_prepared_sha256):
    """Report every overlength row after applying the native rendering checks."""
    raw = Path(settings_path).read_bytes()
    settings = json.loads(raw)
    pinning.validate_settings(settings)
    grouped_rows = prepare.load_prepared(prepared_root, export_root, list(prepare.QUOTAS),
                                         expected_prepared_sha256=expected_prepared_sha256)
    tokenizer_files = pinning.tokenizer_hashes(tokenizer_root)
    tokenizer = pinning.load_tokenizer(tokenizer_root)
    max_new_tokens = settings["max_new_tokens"]
    ceiling = settings["max_total_tokens"]
    # Measure every row while retaining the real continuation cap and all other checks.
    renderer = Renderer(tokenizer, max_total_tokens=inf, max_new_tokens=max_new_tokens,
                        terminator_id=settings["terminator_id"])
    rendered, duplicates = renderer.render_groups(grouped_rows)
    groups, overlength = {}, []
    for group, rows in rendered.items():
        totals = [len(row["input_ids"]) + max_new_tokens for row in rows]
        groups[group] = dict(row_count=len(rows), max_total_tokens=max(totals, default=None))
        overlength.extend(dict(group=group, task_id=row["task_id"], role=row["role"], required_total_tokens=total)
                          for row, total in zip(rows, totals) if total > ceiling)
    inputs = dict(prepared_sha256=expected_prepared_sha256, inference_settings_sha256=pinning.artifacts.sha256(raw),
                  tokenizer_files=tokenizer_files, max_total_tokens=ceiling,
                  max_new_tokens=max_new_tokens, terminator_id=settings["terminator_id"])
    return dict(passed=not overlength, inputs=inputs, groups=groups, overlength=overlength,
                token_duplicates=duplicates)
