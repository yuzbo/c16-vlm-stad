#!/usr/bin/env python3
"""Validate one C16 PRE_RUN/POST_RUN admission manifest and emit its audit."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

from c16_stad.result_admission import validate_result_admission_packet


def _atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    args = parser.parse_args()
    packet = json.loads(args.packet.read_text(encoding="utf-8"))
    audit = validate_result_admission_packet(
        packet, evidence_root=args.evidence_root
    ).to_mapping()
    _atomic_json(args.audit_output, audit)
    print(json.dumps(audit, ensure_ascii=False, sort_keys=True))
    return 0 if audit["status"] in {"PRE_RUN_READY", "POST_RUN_ADMITTED"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
