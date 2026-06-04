"""
CLI script to compare two experiment runs and generate a report.

Usage::

    python -m scripts.compare_experiments \\
        --baseline ./data/experiments/run_baseline.json \\
        --candidate ./data/experiments/run_candidate.json \\
        --output comparison_report.json \\
        --regression-threshold -0.05
"""

import argparse
import json
import sys
from pathlib import Path
from uuid import UUID

import structlog

logger = structlog.get_logger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare two experiment runs and detect regressions."
    )
    parser.add_argument(
        "--baseline", type=str, required=True,
        help="Path to baseline experiment run JSON.",
    )
    parser.add_argument(
        "--candidate", type=str, required=True,
        help="Path to candidate experiment run JSON.",
    )
    parser.add_argument(
        "--output", type=str, default="comparison_report.json",
        help="Path to save comparison report JSON.",
    )
    parser.add_argument(
        "--regression-threshold", type=float, default=-0.05,
        help="Metric delta below which a regression is declared (default: -0.05 = -5%%).",
    )

    args = parser.parse_args()

    # ---- Load run files ---------------------------------------------------
    def _load_run(path_str: str) -> dict:
        p = Path(path_str)
        if not p.exists():
            logger.error("run_file_not_found", path=path_str)
            sys.exit(1)
        with open(p, encoding="utf-8") as f:
            return json.load(f)

    baseline_data = _load_run(args.baseline)
    candidate_data = _load_run(args.candidate)

    # ---- Build ExperimentRun objects from JSON ----------------------------
    from packages.observability.experiments.schemas import ExperimentRun, ComponentVersions
    from packages.observability.experiments.tracker import ExperimentTracker

    def _build_run(data: dict) -> ExperimentRun:
        """Construct an ExperimentRun from a plain JSON dict."""
        run = ExperimentRun(
            run_id=UUID(data["run_id"]) if "run_id" in data else None,  # type: ignore[arg-type]
            experiment_id=UUID(data.get("experiment_id", "00000000-0000-0000-0000-000000000000")),
            name=data.get("name", "unknown"),
            component_versions=ComponentVersions(**data.get("component_versions", {})),
            dataset_name=data.get("dataset_name"),
            status=data.get("status", "completed"),
            notes=data.get("notes", ""),
        )
        run.metrics = data.get("metrics", {})
        run.pass_rates = data.get("pass_rates", {})
        run.num_samples = data.get("num_samples", 0)
        return run

    baseline_run = _build_run(baseline_data)
    candidate_run = _build_run(candidate_data)

    # ---- Register runs in a temporary tracker ----------------------------
    tracker = ExperimentTracker()
    from uuid import uuid4
    exp_id = uuid4()
    exp = tracker.create_experiment(name="comparison", description="CLI comparison")
    exp.experiment_id = exp_id
    tracker._experiments[exp_id] = exp

    tracker._runs[baseline_run.run_id] = baseline_run
    tracker._runs[candidate_run.run_id] = candidate_run

    # ---- Compare ----------------------------------------------------------
    comparison = tracker.compare_runs(
        baseline_run_id=baseline_run.run_id,
        candidate_run_id=candidate_run.run_id,
        regression_threshold=args.regression_threshold,
    )

    # ---- Build report dict ------------------------------------------------
    report = {
        "baseline": {
            "run_id": str(baseline_run.run_id),
            "name": baseline_run.name,
            "metrics": baseline_run.metrics,
        },
        "candidate": {
            "run_id": str(candidate_run.run_id),
            "name": candidate_run.name,
            "metrics": candidate_run.metrics,
        },
        "metric_deltas": comparison.metric_deltas,
        "is_regression": comparison.is_regression,
        "regressions": comparison.regressions,
        "improvements": comparison.improvements,
        "summary": comparison.summary,
        "regression_threshold": args.regression_threshold,
    }

    # ---- Save -------------------------------------------------------------
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # ---- Print to stdout --------------------------------------------------
    print("\n" + "=" * 65)
    print(f"Experiment Comparison")
    print(f"  Baseline:  {baseline_run.name} ({baseline_run.run_id})")
    print(f"  Candidate: {candidate_run.name} ({candidate_run.run_id})")
    print("-" * 65)
    print("Metric Deltas:")
    for metric, delta in sorted(comparison.metric_deltas.items()):
        base_val = baseline_run.metrics.get(metric, 0.0)
        cand_val = candidate_run.metrics.get(metric, 0.0)
        flag = "🔴" if delta < args.regression_threshold else ("🟢" if delta > 0.01 else "⚪")
        print(f"  {flag} {metric:<35} {base_val:.4f} → {cand_val:.4f}  (Δ{delta:+.4f})")

    print("-" * 65)
    if comparison.is_regression:
        print(f"🔴 REGRESSION DETECTED ({len(comparison.regressions)} metric(s))")
        for r in comparison.regressions:
            print(f"   • {r}")
    else:
        print("🟢 No regression detected.")

    if comparison.improvements:
        print(f"\nImprovements ({len(comparison.improvements)}):")
        for imp in comparison.improvements:
            print(f"   • {imp}")

    print("=" * 65)
    print(f"Report saved to: {output_path}\n")

    # Exit 1 if regression detected (useful for CI/CD)
    return 1 if comparison.is_regression else 0


if __name__ == "__main__":
    sys.exit(main())

import argparse
import sys
from uuid import UUID

import structlog
from packages.observability.experiments import ExperimentTracker

logger = structlog.get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Compare two experiment runs.")
    parser.add_argument("--baseline", type=str, required=True, help="Baseline Run ID")
    parser.add_argument("--candidate", type=str, required=True, help="Candidate Run ID")
    
    args = parser.parse_args()
    
    tracker = ExperimentTracker()
    # Note: In a real scenario, we'd load existing experiments from storage
    # For this script, we assume the tracker can access the runs by ID
    
    try:
        baseline_id = UUID(args.baseline)
        candidate_id = UUID(args.candidate)
        
        comparison = tracker.compare_runs(baseline_id, candidate_id)
        
        print("\n=== Experiment Comparison ===")
        print(f"Baseline:  {args.baseline}")
        print(f"Candidate: {args.candidate}")
        print(f"Summary:   {comparison.summary}")
        
        print("\n--- Metric Deltas ---")
        for metric, delta in comparison.metric_deltas.items():
            print(f"{metric:20}: {delta:+.4f}")
            
        if comparison.regressions:
            print("\n🚨 REGRESSIONS DETECTED:")
            for reg in comparison.regressions:
                print(f"  - {reg}")
                
        if comparison.improvements:
            print("\n✅ IMPROVEMENTS:")
            for imp in comparison.improvements:
                print(f"  - {imp}")
                
        if comparison.is_regression:
            print("\n❌ Candidate failed regression check.")
            sys.exit(1)
        else:
            print("\n✅ Candidate passed regression check.")
            
    except Exception as exc:
        logger.error("comparison_failed", error=str(exc))
        sys.exit(1)


if __name__ == "__main__":
    main()
