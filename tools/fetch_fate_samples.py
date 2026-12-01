#!/usr/bin/env python3
"""Fetches the FFmpeg FATE samples that IronAV's comparison tests read, and checks each one.

    python tools/fetch_fate_samples.py DEST [--github-env]

The files and their SHA-256 are listed in crates/ironav-formats/tests/data/fate/SHA256SUMS. A file
already in DEST with the right hash is kept; any other is fetched from https://fate-suite.ffmpeg.org,
FFmpeg's public sample server, and refused unless its hash matches. The tests read the directory from
IRONAV_FATE_SAMPLES and skip what is missing. With --github-env (CI), that variable is written to
$GITHUB_ENV only when every file is present and verified.
"""

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

BASE = "https://fate-suite.ffmpeg.org/"
LIST = Path(__file__).resolve().parent.parent / "crates/ironav-formats/tests/data/fate/SHA256SUMS"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        sys.exit(__doc__)
    dest = Path(args[0]).resolve()
    wanted = []
    for line in LIST.read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            wanted.append((digest.lower(), name.lstrip("*").removeprefix("./")))
    failed = 0
    for digest, name in wanted:
        # the names come from the list in this repository; still, nothing may leave DEST
        target = (dest / name).resolve()
        if dest not in target.parents:
            sys.exit(f"refused: {name} is outside {dest}")
        if target.is_file() and sha256(target) == digest:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        try:
            request = urllib.request.Request(BASE + name, headers={"User-Agent": "ironav-ci"})
            with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as out:
                while block := response.read(1 << 16):
                    out.write(block)
        except OSError as e:
            print(f"{name}: download failed: {e}", file=sys.stderr)
            part.unlink(missing_ok=True)
            failed += 1
            continue
        if sha256(part) != digest:
            print(f"{name}: SHA-256 mismatch, refused", file=sys.stderr)
            part.unlink()
            failed += 1
            continue
        part.replace(target)
    print(f"{len(wanted) - failed} of {len(wanted)} FATE samples in {dest}")
    if failed:
        sys.exit(1)
    if "--github-env" in sys.argv[1:]:
        with open(os.environ["GITHUB_ENV"], "a", encoding="utf-8") as env:
            env.write(f"IRONAV_FATE_SAMPLES={dest}\n")


if __name__ == "__main__":
    main()
