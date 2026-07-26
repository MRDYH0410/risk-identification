"""Versioned rebuild of sentence inputs from all existing and new transcripts.

The original ``calculate_distance.py`` contains the paper's sentence splitting
and SCRisk-style distance logic.  This wrapper applies that unchanged logic to
the union of ``grasp_data/output/Type_1``, ``Type_2`` and ``Type_3`` while
recording content hashes.  New transcripts are therefore processed together
with the old corpus, and unchanged files can be reused without silently mixing
different corpus versions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from calculate_distance import (
    build_first_token_index,
    load_term_sequences,
    process_one_file,
)


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
RAW_ROOT = PROJECT_ROOT / "grasp_data" / "output"
OUTPUT_ROOT = HERE / "output"
LEXICON = HERE / "risk_lexicons.json"
MANIFEST = OUTPUT_ROOT / "corpus_manifest.csv"
FINGERPRINT = OUTPUT_ROOT / "corpus_fingerprint.json"
SUMMARY = OUTPUT_ROOT / "sentence_rebuild_summary.json"
IN_PROGRESS = OUTPUT_ROOT / "REBUILD_IN_PROGRESS.json"

SOURCE_TYPES = ("Type_1", "Type_2", "Type_3")
WINDOW = 10
MIN_TOKENS = 3
MIN_CHARS = 10


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sentence_count(path: Path) -> int:
    if not path.exists() or path.stat().st_size == 0:
        return 0
    with path.open("rb") as handle:
        return max(sum(chunk.count(b"\n") for chunk in handle), 1) - 1


def _load_previous() -> dict[tuple[str, str], dict[str, object]]:
    if not MANIFEST.exists():
        return {}
    old = pd.read_csv(MANIFEST, dtype=str).fillna("")
    required = {"source_type", "raw_filename", "raw_sha256"}
    if not required.issubset(old.columns):
        return {}
    return {
        (str(row.source_type), str(row.raw_filename)): row._asdict()
        for row in old.itertuples(index=False)
    }


def _corpus_fingerprint(rows: list[dict[str, object]]) -> str:
    digest = hashlib.sha256()
    for row in sorted(
        rows, key=lambda item: (str(item["source_type"]), str(item["raw_filename"]))
    ):
        digest.update(
            (
                f"{row['source_type']}|{row['raw_filename']}|"
                f"{row['raw_sha256']}\n"
            ).encode("utf-8")
        )
    return digest.hexdigest()


def rebuild(force: bool = False) -> dict[str, object]:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    IN_PROGRESS.write_text(
        json.dumps(
            {
                "status": "in_progress",
                "warning": (
                    "Do not run identification until this marker is removed "
                    "by a successful complete rebuild."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    previous = _load_previous()
    supply, risk = load_term_sequences(str(LEXICON))
    supply_index = build_first_token_index(supply)
    risk_index = build_first_token_index(risk)

    rows: list[dict[str, object]] = []
    processed = reused = 0
    for source_type in SOURCE_TYPES:
        raw_dir = RAW_ROOT / source_type
        output_dir = OUTPUT_ROOT / source_type
        output_dir.mkdir(parents=True, exist_ok=True)
        if not raw_dir.exists():
            raise FileNotFoundError(f"Missing raw transcript directory: {raw_dir}")
        for raw_path in sorted(raw_dir.glob("*.txt")):
            raw_hash = _sha256(raw_path)
            output_path = output_dir / f"{raw_path.name}.sentences.csv"
            old = previous.get((source_type, raw_path.name))
            unchanged = (
                not force
                and old is not None
                and old.get("raw_sha256") == raw_hash
                and output_path.exists()
                and output_path.stat().st_size > 0
            )
            if unchanged:
                reused += 1
                status = "reused"
            else:
                temporary = output_path.with_suffix(output_path.suffix + ".tmp")
                process_one_file(
                    str(raw_path),
                    str(temporary),
                    supply_index,
                    risk_index,
                    window=WINDOW,
                    merge_short=True,
                    min_tokens=MIN_TOKENS,
                    min_chars=MIN_CHARS,
                )
                os.replace(temporary, output_path)
                processed += 1
                status = "processed"
            rows.append(
                {
                    "source_type": source_type,
                    "raw_filename": raw_path.name,
                    "doc_id": raw_path.stem,
                    "raw_sha256": raw_hash,
                    "raw_bytes": raw_path.stat().st_size,
                    "short_raw_lt_200_bytes": raw_path.stat().st_size < 200,
                    "sentence_output": str(output_path),
                    "sentence_rows": _sentence_count(output_path),
                    "status": status,
                }
            )

    frame = pd.DataFrame(rows)
    duplicate_hash_count = int(
        frame.loc[frame.duplicated("raw_sha256", keep=False), "raw_sha256"].nunique()
    )
    corpus_hash = _corpus_fingerprint(rows)
    frame.to_csv(MANIFEST, index=False, encoding="utf-8-sig")
    FINGERPRINT.write_text(
        json.dumps(
            {
                "corpus_sha256": corpus_hash,
                "document_count": int(len(frame)),
                "source_type_counts": frame["source_type"].value_counts().to_dict(),
                "short_raw_lt_200_bytes": int(
                    frame["short_raw_lt_200_bytes"].sum()
                ),
                "duplicate_content_hashes": duplicate_hash_count,
                "lexicon_sha256": _sha256(LEXICON),
                "window": WINDOW,
                "min_tokens": MIN_TOKENS,
                "min_chars": MIN_CHARS,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    summary = {
        "corpus_sha256": corpus_hash,
        "documents": int(len(frame)),
        "processed": int(processed),
        "reused": int(reused),
        "sentence_rows": int(frame["sentence_rows"].sum()),
        "short_raw_lt_200_bytes": int(frame["short_raw_lt_200_bytes"].sum()),
        "duplicate_content_hashes": duplicate_hash_count,
        "manifest": str(MANIFEST),
    }
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    IN_PROGRESS.unlink(missing_ok=True)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rebuild wordbag sentence inputs from all Type_1/2/3 text."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reprocess every transcript even when its content hash is unchanged.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = rebuild(force=args.force)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
