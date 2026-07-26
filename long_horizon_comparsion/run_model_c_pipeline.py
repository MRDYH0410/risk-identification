"""One-command entry point for the active Model C-centred RQ2 analysis."""
from __future__ import annotations

import argparse
import json

from .build_coverage_aware_panel import build_coverage_aware_panel
from .evaluate_model_c_advantage import (
    BOOTSTRAP_ITERATIONS,
    evaluate_model_c_advantage,
)
from .fit_model_c_models import run_model_c_models
from .plot_model_c_advantage import plot_model_c_advantage
from .run_model_c_sensitivities import run_model_c_sensitivities


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild-panel", action="store_true")
    parser.add_argument("--rebuild-models", action="store_true")
    parser.add_argument("--rebuild-evaluation", action="store_true")
    parser.add_argument(
        "--bootstrap-iterations",
        type=int,
        default=BOOTSTRAP_ITERATIONS,
    )
    args = parser.parse_args()

    build_coverage_aware_panel(rebuild=args.rebuild_panel)
    run_model_c_models(rebuild=args.rebuild_models)
    _, _, conclusion = evaluate_model_c_advantage(
        rebuild=args.rebuild_evaluation or args.rebuild_models,
        iterations=args.bootstrap_iterations,
    )
    _, _, sensitivity_conclusion = run_model_c_sensitivities(
        rebuild=args.rebuild_models
    )
    plot_model_c_advantage()
    print("Active RQ2 Model C pipeline completed successfully.")
    print(json.dumps(conclusion, ensure_ascii=False, indent=2))
    print(json.dumps(
        sensitivity_conclusion,
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
