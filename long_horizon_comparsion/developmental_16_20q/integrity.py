"""Read-only integrity guard for the frozen RQ1 assets."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

from .config import DOCUMENT_ROOT, PROJECT_ROOT


RQ1_GROUPS: dict[str, tuple[Path, str]] = {
    "rq1_finance_code": (
        PROJECT_ROOT / "finance_identification",
        "python_only",
    ),
    "rq1_text_code": (
        PROJECT_ROOT / "identification",
        "python_only",
    ),
    "rq1_combination_code": (
        PROJECT_ROOT / "combine_identification",
        "python_only",
    ),
    "rq1_comparison_code_and_outputs": (
        PROJECT_ROOT / "compare_prediction",
        "all",
    ),
}

RQ1_KEY_FILES = (
    PROJECT_ROOT
    / "identification"
    / "output"
    / "sentences_scored_llm_ctx_finbert.csv",
    PROJECT_ROOT
    / "finance_identification"
    / "output"
    / "data_contract.csv",
)

RQ1_REPORTS = (
    DOCUMENT_ROOT
    / "codex sec round"
    / "three_learner_update"
    / "4. Prediction_Module_Evaluation_Report_updated_final.docx",
    DOCUMENT_ROOT
    / "codex sec round"
    / "three_learner_update"
    / "5. Attribution_Analysis_Report_updated_final.docx",
    DOCUMENT_ROOT
    / "codex sec round"
    / "single_ensemble_attribution"
    / "6.Single_Model_Attribution_Analysis_Report_updated.docx",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _eligible_files(root: Path, mode: str) -> Iterable[Path]:
    if not root.exists():
        return ()
    return (
        path
        for path in root.rglob("*")
        if path.is_file()
        and "__pycache__" not in path.parts
        and path.suffix.lower() != ".pyc"
        and (mode != "python_only" or path.suffix.lower() == ".py")
    )


def snapshot_rq1() -> dict[str, object]:
    """Hash all frozen RQ1 code/results plus the three formal RQ1 reports."""
    snapshot: dict[str, object] = {
        "groups": {},
        "key_files": {},
        "reports": {},
    }
    for name, (root, mode) in RQ1_GROUPS.items():
        records: list[dict[str, object]] = []
        for path in sorted(_eligible_files(root, mode)):
            stat = path.stat()
            records.append({
                "path": path.relative_to(PROJECT_ROOT).as_posix(),
                "bytes": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
                "sha256": sha256_file(path),
            })
        digest = hashlib.sha256()
        for record in records:
            digest.update(
                (
                    f"{record['path']}\t{record['sha256']}\t"
                    f"{record['bytes']}\t{record['mtime_ns']}\n"
                ).encode("utf-8")
            )
        snapshot["groups"][name] = {
            "root": str(root),
            "files": len(records),
            "bytes": int(sum(item["bytes"] for item in records)),
            "manifest_sha256": digest.hexdigest(),
            "records": records,
        }
    for path in RQ1_KEY_FILES:
        if path.exists():
            stat = path.stat()
            snapshot["key_files"][path.name] = {
                "path": str(path),
                "bytes": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
                "sha256": sha256_file(path),
            }
        else:
            snapshot["key_files"][path.name] = {
                "path": str(path),
                "missing": True,
            }
    for path in RQ1_REPORTS:
        if path.exists():
            stat = path.stat()
            snapshot["reports"][path.name] = {
                "path": str(path),
                "bytes": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
                "sha256": sha256_file(path),
            }
        else:
            snapshot["reports"][path.name] = {
                "path": str(path),
                "missing": True,
            }
    return snapshot


def compare_snapshots(
    before: dict[str, object],
    after: dict[str, object],
) -> dict[str, object]:
    unchanged = before == after
    changed_groups = [
        name
        for name in sorted(
            set(before.get("groups", {}))
            | set(after.get("groups", {}))
        )
        if before.get("groups", {}).get(name)
        != after.get("groups", {}).get(name)
    ]
    changed_reports = [
        name
        for name in sorted(
            set(before.get("reports", {}))
            | set(after.get("reports", {}))
        )
        if before.get("reports", {}).get(name)
        != after.get("reports", {}).get(name)
    ]
    changed_key_files = [
        name
        for name in sorted(
            set(before.get("key_files", {}))
            | set(after.get("key_files", {}))
        )
        if before.get("key_files", {}).get(name)
        != after.get("key_files", {}).get(name)
    ]
    return {
        "status": "PASS" if unchanged else "FAIL",
        "rq1_unchanged": unchanged,
        "changed_groups": changed_groups,
        "changed_key_files": changed_key_files,
        "changed_reports": changed_reports,
        "before": before,
        "after": after,
    }
