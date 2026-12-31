"""Explain fitted drop candidates without changing a saved analysis.

    python scripts/diagnose_drops.py path/to/analysis.json --out trace.json

Recorded events and diagnostic re-derivations are separate: this is neither a
source review nor a corrected catch/drop report. Run it with this checkout on
PYTHONPATH when invoking Python directly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

from juggletrack.events.drops import detect_drops
from juggletrack.types import Arc, ColorRecoveredRun, SessionResult


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if (args.analysis.resolve() == args.out.resolve()
            or (args.out.exists() and args.analysis.samefile(args.out))):
        parser.error("--out must not replace the input analysis")
    raw = args.analysis.read_bytes()
    saved = json.loads(raw)
    arcs = [Arc.model_validate(a) for a in saved["arcs"]]
    session = SessionResult.model_validate(saved)
    indexed_runs = [(i, r) for i, r in enumerate(session.runs)
                    if not isinstance(r, ColorRecoveredRun)]
    runs = [r for _, r in indexed_runs]
    diagnostics = []
    drops, updated = detect_drops(
        arcs, runs, saved["hand_line_y"], diagnostics=diagnostics,
    )
    report = {
        "purpose": "Fitted-arc diagnostics only; no physical contact adjudication.",
        "input_path": str(args.analysis.resolve()),
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "recorded_drops": saved["drops"],
        "recorded_runs": saved["runs"],
        "scope": {
            "estimated_run_indices": [i for i, _ in indexed_runs],
            "skipped_local_height_run_indices": [
                i for i, r in enumerate(session.runs) if isinstance(r, ColorRecoveredRun)
            ],
            "limitation": (
                "Standard-run estimates use saved spans and the session hand height. "
                "A saved drop may already truncate a span. The bounce search covers all "
                "flights of the run. "
                "Recovered runs with local hand heights are not re-derived. "
                "Recorded events are retained verbatim; estimates are not corrections."
            ),
        },
        "diagnostic_rederived_drops": [d.model_dump() for d in drops],
        "diagnostic_rederived_run_ends": [
            {"run_index": indexed_runs[j][0], "end_t": r.end_t, "end_reason": r.end_reason}
            for j, r in enumerate(updated)
        ],
        "candidates": [asdict(replace(d, run_index=indexed_runs[d.run_index][0]))
                       for d in diagnostics],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=args.out.parent, prefix=".drop-trace-", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(report, indent=2) + "\n")
        os.replace(temporary, args.out)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"{len(diagnostics)} fitted candidates; report: {args.out.resolve()}")


if __name__ == "__main__":
    main()
