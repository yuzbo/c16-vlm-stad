#!/usr/bin/env python3
"""Hash/decode exactly the two frozen real MultiSports preflight videos."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

from c16_stad.real_video_preflight import build_real_video_media_receipt


def _atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"admission output already exists; overwrite refused: {path}")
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
        os.link(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--media-root", type=Path, required=True)
    parser.add_argument("--sample-count", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(
            f"admission output already exists; overwrite refused: {args.output}"
        )
    split_manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    receipt = build_real_video_media_receipt(
        split_manifest,
        split_manifest_path=args.split_manifest.resolve(),
        media_root=args.media_root.resolve(),
        sample_count=args.sample_count,
    )
    _atomic_json(args.output, receipt)
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
