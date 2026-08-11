#!/usr/bin/env python3
"""Freeze the C16 label-blind MultiSports train partition as canonical JSON."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

from c16_stad.real_video_manifest import build_real_video_split_manifest_from_pinned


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
    parser.add_argument("--trainval-pkl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = build_real_video_split_manifest_from_pinned(args.trainval_pkl)
    _atomic_json(args.output, manifest)
    print(
        json.dumps(
            {
                "output": args.output.as_posix(),
                "manifest_sha256": manifest["manifest_sha256"],
                "counts": manifest["counts"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
