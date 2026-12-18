#!/usr/bin/env python3
"""Provenance / rebuild script for the hidden test text (eval/test/data/).

Picks 32 books from the PG-19 *test* split (Rae et al., 2019; DeepMind's public
bucket), cuts one 100k-character segment from each at a seeded position and
writes eval/test/data/pg19_test_segments.json. The hidden test evaluator only
reads that JSON; this script is here so the file can be regenerated and
audited. It lives in eval/test/ because it can regenerate the test inputs.

Usage (needs internet; stdlib only):
    python -I eval/test/build_test_segments.py --download-dir /tmp/pg19_test_books
"""

from __future__ import annotations

import argparse
import json
import random
import urllib.request
from pathlib import Path

BUCKET = "https://storage.googleapis.com/deepmind-gutenberg"
LISTING = "https://storage.googleapis.com/storage/v1/b/deepmind-gutenberg/o?prefix=test/&fields=items(name,size)"
SELECTION_SEED = 20261218
N_BOOKS = 32
MIN_BOOK_BYTES = 150_000
SEG_CHARS = 100_000
OUT = Path(__file__).resolve().parent / "data" / "pg19_test_segments.json"


def cut_segment(text: str, rng: random.Random) -> tuple[int, str]:
    lo = int(0.05 * len(text))
    hi = len(text) - SEG_CHARS - 1
    start = rng.randint(lo, max(lo, hi))
    nxt = text.find("\n\n", start, start + 5000)
    if nxt != -1 and nxt + 2 + SEG_CHARS <= len(text):
        start = nxt + 2
    return start, text[start : start + SEG_CHARS]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-dir", required=True)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    dl = Path(args.download_dir)
    dl.mkdir(parents=True, exist_ok=True)

    with urllib.request.urlopen(LISTING, timeout=60) as resp:
        items = json.loads(resp.read().decode("utf-8"))["items"]
    eligible = sorted(
        (it["name"].split("/")[1].split(".")[0] for it in items if int(it["size"]) >= MIN_BOOK_BYTES),
        key=int,
    )
    rng = random.Random(SELECTION_SEED)
    chosen = sorted(rng.sample(eligible, N_BOOKS), key=int)

    segments = []
    for book_id in chosen:
        path = dl / f"{book_id}.txt"
        if not path.exists():
            urllib.request.urlretrieve(f"{BUCKET}/test/{book_id}.txt", path)
        text = path.read_text(encoding="utf-8", errors="replace")
        start, seg = cut_segment(text, rng)
        segments.append({"book_id": book_id, "split": "test", "start_char": start, "text": seg})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"source": "PG-19 test split", "seed": SELECTION_SEED, "segments": segments}), encoding="utf-8")
    print(f"wrote {len(segments)} segments to {out}")


if __name__ == "__main__":
    main()
