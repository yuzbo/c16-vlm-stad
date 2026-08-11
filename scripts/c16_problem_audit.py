#!/usr/bin/env python3
"""Emit the aggregate, train-only C16 problem-existence diagnostic."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

from c16_stad.problem_audit import (
    C16ProblemAuditError,
    audit_pinned_multisports_train,
    canonical_sha256,
)


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> int:
    try:
        args = _parser().parse_args()
        payload = dict(audit_pinned_multisports_train(args.annotation.resolve()))
        payload["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
        payload["implementation"] = {
            "script": Path(__file__).as_posix(),
            "script_sha256": _sha256_file(Path(__file__).resolve()),
        }
        payload["canonical_payload_sha256"] = canonical_sha256(payload)
        _atomic_json(args.output.resolve(), payload)
        print(
            json.dumps(
                {
                    "status": payload["status"],
                    "output": args.output.resolve().as_posix(),
                    "canonical_payload_sha256": payload["canonical_payload_sha256"],
                },
                sort_keys=True,
            )
        )
        return 0 if str(payload["status"]).startswith("PASS_") else 2
    except C16ProblemAuditError as exc:
        print(f"C16 PROBLEM AUDIT STOP: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(
            f"C16 PROBLEM AUDIT STOP: fail-closed on {type(exc).__name__}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
