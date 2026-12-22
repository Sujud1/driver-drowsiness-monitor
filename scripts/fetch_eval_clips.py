"""Download the evaluation clips listed in eval/clips.json into eval/clips/ and verify their SHA-256.

The clips are openly licensed (see SOURCES.md) but are NOT stored in the
repository: this script fetches them from Wikimedia Commons on demand.

    python scripts/fetch_eval_clips.py            # all clips
    python scripts/fetch_eval_clips.py blinking   # selected clip ids
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "eval" / "clips.json"
OUT = ROOT / "eval" / "clips"
UA = {"User-Agent": "driver-drowsiness-monitor-eval/0.1 (open-source research; fetches CC/PD clips)"}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fetch(url: str, retries: int = 4) -> bytes:
    for i in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r:
                return r.read()
        except Exception as e:  # rate limits (HTTP 429) are common on Commons
            if i == retries - 1:
                raise
            print(f"  retry after error: {e}")
            time.sleep(5 * (i + 1))
    raise RuntimeError("unreachable")


def main(argv: list[str]) -> int:
    clips = json.loads(MANIFEST.read_text(encoding="utf-8"))["clips"]
    wanted = set(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    bad = 0
    for c in clips:
        if wanted and c["id"] not in wanted:
            continue
        p = OUT / c["file"]
        if p.is_file() and sha256(p) == c["sha256"]:
            print(f"ok      {c['file']}")
            continue
        print(f"fetch   {c['file']}  ({c['license']}, {c['author']})")
        data = fetch(c["url"])
        if hashlib.sha256(data).hexdigest() != c["sha256"]:
            print(f"  SHA-256 mismatch for {c['file']} - the upstream file changed; not saved")
            bad += 1
            continue
        p.write_bytes(data)
        time.sleep(1)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
