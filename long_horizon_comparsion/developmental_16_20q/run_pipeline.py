"""One-command runner for the complete developmental 16--20Q RQ2 package."""
from __future__ import annotations

import argparse
import json

from .config import RQ1_INTEGRITY_FILE, ensure_output_dirs
from .experiment import build_consensus, fit_heldout_predictions
from .figures import generate_figures
from .inference import run_inference
from .integrity import compare_snapshots, snapshot_rq1
from .verify import verify_outputs


def run_pipeline(
    rebuild_models: bool = False,
    make_figures: bool = True,
) -> dict[str, object]:
    """Run modeling, inference, figure generation, and integrity checks."""
    ensure_output_dirs()
    before = snapshot_rq1()
    predictions, _, _ = fit_heldout_predictions(
        rebuild=rebuild_models
    )
    consensus, _, _, _ = build_consensus(predictions)
    _, conclusion = run_inference(consensus)
    if make_figures:
        generate_figures()
    after = snapshot_rq1()
    integrity = compare_snapshots(before, after)
    RQ1_INTEGRITY_FILE.write_text(
        json.dumps(integrity, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if not integrity["rq1_unchanged"]:
        raise RuntimeError(
            "RQ1 integrity guard failed: "
            f"{integrity['changed_groups']} "
            f"{integrity['changed_key_files']} "
            f"{integrity['changed_reports']}"
        )
    verification = verify_outputs() if make_figures else {
        "status": "FIGURES_SKIPPED",
    }
    return {
        "analysis": "developmental_rq2_current_only_16_20q",
        "conclusion": conclusion["classification"],
        "verification": verification,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run the isolated developmental 16--20Q Model A/B/C analysis"
        )
    )
    parser.add_argument(
        "--rebuild-models",
        action="store_true",
        help="Ignore the hash-validated prediction cache and refit all models.",
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Run estimation and inference without regenerating figures.",
    )
    args = parser.parse_args()
    result = run_pipeline(
        rebuild_models=args.rebuild_models,
        make_figures=not args.skip_figures,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

