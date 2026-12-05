import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

from core.complexity import estimate_complexity
from core.router import select_route
from core.executor import execute_route
from core.cost_tracker import start_timer, stop_timer, calculate_cost


STRATEGIES = [
    "direct",
    "reasoned",
    "advanced"
]

SUCCESS_STATUSES = {
    "completed",
    "completed_after_retry"
}

REPORT_DIRECTORY = Path(__file__).resolve().parent / "reports"



def _latency_statistics(values):
    """Return descriptive statistics for measured latency values."""
    valid = sorted(
        value for value in values
        if isinstance(value, (int, float))
    )

    if not valid:
        return {
            "median_seconds": None,
            "minimum_seconds": None,
            "maximum_seconds": None,
            "standard_deviation_seconds": None
        }

    return {
        "median_seconds": round(statistics.median(valid), 3),
        "minimum_seconds": round(min(valid), 3),
        "maximum_seconds": round(max(valid), 3),
        "standard_deviation_seconds": round(
            statistics.pstdev(valid), 3
        ) if len(valid) > 1 else 0.0
    }


def _save_report(report, report_type):
    """Save a benchmark report as timestamped JSON."""

    try:
        REPORT_DIRECTORY.mkdir(
            parents=True,
            exist_ok=True
        )

        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%d_%H%M%S_%f")

        filename = f"{report_type}_{timestamp}.json"
        report_path = REPORT_DIRECTORY / filename

        report["created_at_utc"] = datetime.now(
            timezone.utc
        ).isoformat()

        with open(
            report_path,
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                report,
                file,
                indent=4,
                ensure_ascii=False
            )

        return str(report_path)

    except (OSError, TypeError, ValueError):
        return None


def _extract_metrics(result):
    """Extract execution, computational, and token metrics."""

    quality = result.get("quality") or {}
    confidence = result.get("confidence") or {}
    token_usage = result.get("token_usage") or {}

    answer_generation_calls = result.get("answer_generation_calls", 0)
    verification_checks = result.get("verification_checks", 0)
    verification_model_calls = result.get("verification_model_calls", 0)
    total_model_calls = result.get(
        "total_model_calls",
        answer_generation_calls + verification_model_calls
    )

    return {
        "quality_score": quality.get("quality_score", 0),
        "confidence_score": confidence.get("confidence_score", 0),
        "execution_status": result.get("execution_status", "unknown"),
        "selected_model": result.get("selected_model", "unknown"),
        "retry_attempted": result.get("retry_attempted", False),
        "retry_improved": result.get("retry_improved", False),

        "answer_generation_calls": answer_generation_calls,
        "verification_checks": verification_checks,
        "verification_model_calls": verification_model_calls,
        "total_model_calls": total_model_calls,

        "generation_calls": answer_generation_calls,
        "verification_calls": verification_checks,

        # Actual token counts reported by Ollama.
        "prompt_tokens": token_usage.get(
            "prompt_tokens", result.get("prompt_tokens")
        ),
        "generated_tokens": token_usage.get(
            "generated_tokens", result.get("generated_tokens")
        ),
        "total_tokens": token_usage.get(
            "total_tokens", result.get("total_tokens")
        )
    }

def _summarize_runs(runs):
    """Calculate aggregate metrics without hiding failed runs."""

    successful = [
        run for run in runs
        if run.get("execution_status") in SUCCESS_STATUSES
    ]
    review = [
        run for run in runs
        if run.get("execution_status") == "needs_review"
    ]
    stopped = [
        run for run in runs
        if run.get("execution_status") == "stopped"
    ]
    failed = [
        run for run in runs
        if run.get("execution_status") == "failed"
    ]

    def average(items, field):
        values = [
            item[field]
            for item in items
            if isinstance(item.get(field), (int, float))
        ]
        if not values:
            return None
        return round(sum(values) / len(values), 2)

    cost_counts = {}
    for run in runs:
        tier = run.get("estimated_cost_level", "unknown")
        cost_counts[tier] = cost_counts.get(tier, 0) + 1

    model_counts = {}
    for run in runs:
        model = run.get("selected_model", "unknown")
        model_counts[model] = model_counts.get(model, 0) + 1

    return {
        "total_runs": len(runs),
        "successful_runs": len(successful),
        "needs_review_runs": len(review),
        "stopped_runs": len(stopped),
        "failed_runs": len(failed),
        "success_rate_percent": round(
            len(successful) / len(runs) * 100, 2
        ) if runs else 0,

        "average_quality": average(successful, "quality_score"),
        "average_confidence": average(successful, "confidence_score"),
        "average_latency_seconds": average(
            successful, "execution_time_seconds"
        ),

        "latency_statistics": _latency_statistics([
            run["execution_time_seconds"]
            for run in successful
            if isinstance(run.get("execution_time_seconds"), (int, float))
        ]),
        "all_run_latency_statistics": _latency_statistics([
            run["execution_time_seconds"]
            for run in runs
            if isinstance(run.get("execution_time_seconds"), (int, float))
        ]),
        "measured_latency_count": sum(
            1 for run in runs
            if isinstance(run.get("execution_time_seconds"), (int, float))
        ),

        "average_answer_generation_calls": average(
            runs, "answer_generation_calls"
        ),
        "average_verification_checks": average(
            runs, "verification_checks"
        ),
        "average_verification_model_calls": average(
            runs, "verification_model_calls"
        ),
        "average_total_model_calls": average(
            runs, "total_model_calls"
        ),
        "average_generation_calls": average(runs, "generation_calls"),
        "average_verification_calls": average(runs, "verification_calls"),

        # Token usage is reported only when Ollama supplied measurements.
        "measured_token_runs": sum(
            1 for run in runs
            if isinstance(run.get("total_tokens"), (int, float))
        ),
        "average_prompt_tokens": average(runs, "prompt_tokens"),
        "average_generated_tokens": average(runs, "generated_tokens"),
        "average_total_tokens": average(runs, "total_tokens"),

        "estimated_cost_distribution": cost_counts,
        "selected_model_distribution": model_counts,
        "retry_count": sum(
            1 for run in runs if run.get("retry_attempted")
        ),
        "retry_improvement_count": sum(
            1 for run in runs if run.get("retry_improved")
        )
    }

def _build_run_record(result, elapsed_time, cost):
    """Build a consistent benchmark record from executor output."""

    metrics = _extract_metrics(result)

    return {
        "response": result.get("response", ""),
        "execution_time_seconds": elapsed_time,
        "estimated_cost_level": cost["estimated_cost_level"],
        "quality_score": metrics["quality_score"],
        "confidence_score": metrics["confidence_score"],
        "execution_status": metrics["execution_status"],
        "selected_model": metrics["selected_model"],
        "retry_attempted": metrics["retry_attempted"],
        "retry_improved": metrics["retry_improved"],

        "answer_generation_calls": metrics["answer_generation_calls"],
        "verification_checks": metrics["verification_checks"],
        "verification_model_calls": metrics["verification_model_calls"],
        "total_model_calls": metrics["total_model_calls"],

        "generation_calls": metrics["generation_calls"],
        "verification_calls": metrics["verification_calls"],

        # Preserve actual Ollama token measurements in each run.
        "prompt_tokens": metrics["prompt_tokens"],
        "generated_tokens": metrics["generated_tokens"],
        "total_tokens": metrics["total_tokens"]
    }

def run_fixed_pipeline(user_input):
    """Run every request through the same fixed pipeline."""

    route = {
        "model": "qwen2.5:1.5b",
        "strategy": "advanced",
        "retrieval": False,
        "tools": [],
        "verification": False,
        "budget": "high",
        "description": "Fixed pipeline",
        "modality": "text"
    }

    start_time = start_timer()
    result = execute_route(user_input, route)
    elapsed_time = stop_timer(start_time)

    cost = calculate_cost(
        elapsed_time,
        route["budget"]
    )

    return _build_run_record(
        result,
        elapsed_time,
        cost
    )


def run_neuroroute(user_input):
    """Run a request through dynamic NeuroRoute routing."""

    complexity = estimate_complexity(user_input)

    route = select_route(
        complexity,
        modality="text",
        user_input=user_input
    )

    start_time = start_timer()
    result = execute_route(user_input, route)
    elapsed_time = stop_timer(start_time)

    cost = calculate_cost(
        elapsed_time,
        route.get("budget", "low")
    )

    record = _build_run_record(
        result,
        elapsed_time,
        cost
    )

    record["complexity"] = complexity
    record["route"] = route

    return record


def compare_pipelines(user_inputs, repetitions=2):
    """Repeatedly compare the fixed pipeline with NeuroRoute."""

    if not user_inputs:
        return {
            "message": "No benchmark prompts provided.",
            "total_runs": 0,
            "results": [],
            "summary": {}
        }

    if not isinstance(repetitions, int) or repetitions < 1:
        raise ValueError(
            "Repetitions must be a positive integer."
        )

    results = []
    fixed_runs = []
    neuroroute_runs = []

    for prompt_index, user_input in enumerate(user_inputs):

        for repetition in range(1, repetitions + 1):

            print(
                f"Prompt {prompt_index + 1}/{len(user_inputs)} | "
                f"Repetition {repetition}/{repetitions}"
            )

            try:
                if (prompt_index + repetition) % 2 == 0:
                    fixed_result = run_fixed_pipeline(user_input)
                    adaptive_result = run_neuroroute(user_input)
                else:
                    adaptive_result = run_neuroroute(user_input)
                    fixed_result = run_fixed_pipeline(user_input)

                fixed_result["prompt"] = user_input
                fixed_result["repetition"] = repetition

                adaptive_result["prompt"] = user_input
                adaptive_result["repetition"] = repetition

                fixed_runs.append(fixed_result)
                neuroroute_runs.append(adaptive_result)

                results.append({
                    "prompt": user_input,
                    "repetition": repetition,
                    "fixed_pipeline": fixed_result,
                    "neuroroute": adaptive_result
                })

            except Exception as error:
                results.append({
                    "prompt": user_input,
                    "repetition": repetition,
                    "error": str(error)
                })

    report = {
        "message": "Repeated pipeline comparison completed.",
        "benchmark_type": "fixed_vs_neuroroute",
        "prompts": user_inputs,
        "repetitions": repetitions,
        "total_prompt_pairs": len(results),
        "successful_comparisons": sum(
            1 for item in results
            if "fixed_pipeline" in item
            and "neuroroute" in item
        ),
        "failed_comparisons": sum(
            1 for item in results
            if "error" in item
        ),
        "results": results,
        "summary": {
            "fixed_pipeline": _summarize_runs(fixed_runs),
            "neuroroute": _summarize_runs(neuroroute_runs)
        }
    }

    report_path = _save_report(
        report,
        "pipeline_comparison"
    )

    if report_path:
        report["report_path"] = report_path
        print(f"\nBenchmark report saved: {report_path}")
    else:
        report["report_save_error"] = (
            "The benchmark completed, but its JSON report "
            "could not be saved."
        )
        print("\nWarning: Could not save benchmark report.")

    return report


def evaluate_strategy(user_input, strategy):
    """Evaluate one strategy using the same model and input."""

    complexity_result = estimate_complexity(user_input)
    complexity = complexity_result["complexity"]

    route = {
        "model": "qwen2.5:1.5b",
        "strategy": strategy,
        "retrieval": False,
        "tools": [],
        "verification": False,
        "budget": "medium",
        "description": f"Benchmark strategy: {strategy}",
        "modality": "text",
        "complexity": complexity
    }

    start_time = start_timer()

    result = execute_route(
        user_input=user_input,
        route=route
    )

    elapsed_time = stop_timer(start_time)

    metrics = _extract_metrics(result)
    quality = result.get("quality") or {}

    return {
        "strategy": strategy,
        "complexity": complexity,
        "quality_score": metrics["quality_score"],
        "relevance_score": quality.get("relevance_score", 0),
        "completeness_score": quality.get(
            "completeness_score", 0
        ),
        "clarity_score": quality.get("clarity_score", 0),
        "confidence_score": metrics["confidence_score"],
        "execution_time": elapsed_time,
        "execution_status": metrics["execution_status"],

        "answer_generation_calls": metrics[
            "answer_generation_calls"
        ],
        "verification_checks": metrics["verification_checks"],
        "verification_model_calls": metrics[
            "verification_model_calls"
        ],
        "total_model_calls": metrics["total_model_calls"],

        "generation_calls": metrics["generation_calls"],
        "verification_calls": metrics["verification_calls"]
    }


def run_repeated_strategy_benchmark(
    user_inputs,
    repetitions=2
):
    """Repeatedly compare Direct, Reasoned, and Advanced strategies."""

    if not user_inputs:
        return {
            "message": "No benchmark prompts provided.",
            "results": [],
            "summary": {}
        }

    if not isinstance(repetitions, int) or repetitions < 1:
        raise ValueError(
            "Repetitions must be a positive integer."
        )

    results = []

    for user_input in user_inputs:

        for repetition in range(1, repetitions + 1):

            for strategy in STRATEGIES:

                print(
                    f"Run {repetition}/{repetitions} | "
                    f"Strategy: {strategy} | "
                    f"Prompt: {user_input[:50]}"
                )

                try:
                    result = evaluate_strategy(
                        user_input,
                        strategy
                    )

                    result["prompt"] = user_input
                    result["repetition"] = repetition

                    results.append(result)

                except Exception as error:
                    results.append({
                        "strategy": strategy,
                        "prompt": user_input,
                        "repetition": repetition,
                        "execution_status": "failed",
                        "error": str(error)
                    })

    grouped_results = {}

    for result in results:

        if result.get("execution_status") not in SUCCESS_STATUSES:
            continue

        complexity = result["complexity"]
        strategy = result["strategy"]

        grouped_results.setdefault(complexity, {})
        grouped_results[complexity].setdefault(
            strategy,
            {
                "execution_count": 0,
                "latencies": [],
                "total_quality": 0,
                "total_time": 0,
                "total_confidence": 0,
                "total_answer_generation_calls": 0,
                "total_verification_checks": 0,
                "total_verification_model_calls": 0,
                "total_model_calls": 0
            }
        )

        stats = grouped_results[complexity][strategy]

        stats["execution_count"] += 1
        stats["latencies"].append(result["execution_time"])
        stats["total_quality"] += result["quality_score"]
        stats["total_time"] += result["execution_time"]
        stats["total_confidence"] += result["confidence_score"]
        stats["total_answer_generation_calls"] += (
            result["answer_generation_calls"]
        )
        stats["total_verification_checks"] += (
            result["verification_checks"]
        )
        stats["total_verification_model_calls"] += (
            result["verification_model_calls"]
        )
        stats["total_model_calls"] += result["total_model_calls"]

    summary = {}

    for complexity, strategies in grouped_results.items():

        summary[complexity] = {}

        for strategy, stats in strategies.items():

            count = stats["execution_count"]

            summary[complexity][strategy] = {
                "execution_count": count,
                "average_quality": round(
                    stats["total_quality"] / count, 2
                ),
                "average_confidence": round(
                    stats["total_confidence"] / count, 2
                ),
                "average_time": round(
                    stats["total_time"] / count, 3
                ),
                "latency_statistics": _latency_statistics(
                    stats["latencies"]
                ),
                "average_answer_generation_calls": round(
                    stats["total_answer_generation_calls"] / count, 2
                ),
                "average_verification_checks": round(
                    stats["total_verification_checks"] / count, 2
                ),
                "average_verification_model_calls": round(
                    stats["total_verification_model_calls"] / count, 2
                ),
                "average_total_model_calls": round(
                    stats["total_model_calls"] / count, 2
                )
            }

    report = {
        "message": "Repeated strategy benchmark completed.",
        "benchmark_type": "strategy_comparison",
        "prompts": user_inputs,
        "repetitions": repetitions,
        "total_runs": len(results),
        "successful_runs": sum(
            1 for result in results
            if result.get("execution_status") in SUCCESS_STATUSES
        ),
        "needs_review_runs": sum(
            1 for result in results
            if result.get("execution_status") == "needs_review"
        ),
        "stopped_runs": sum(
            1 for result in results
            if result.get("execution_status") == "stopped"
        ),
        "failed_runs": sum(
            1 for result in results
            if result.get("execution_status") not in (
                SUCCESS_STATUSES | {"needs_review", "stopped"}
            )
        ),
        "results": results,
        "summary": summary
    }

    report_path = _save_report(
        report,
        "strategy_comparison"
    )

    if report_path:
        report["report_path"] = report_path
        print(f"\nBenchmark report saved: {report_path}")
    else:
        report["report_save_error"] = (
            "The strategy benchmark completed, but its JSON "
            "report could not be saved."
        )
        print("\nWarning: Could not save benchmark report.")

    return report
