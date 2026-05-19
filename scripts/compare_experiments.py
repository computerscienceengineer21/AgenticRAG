"""
CLI script to compare two experiment runs.
"""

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
