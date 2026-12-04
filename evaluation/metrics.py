
def calculate_average(values):
    """Calculate the arithmetic mean."""

    if not values:
        return 0.0

    return round(sum(values) / len(values), 3)


def calculate_time_improvement(fixed_time, neuroroute_time):
    """Positive means NeuroRoute was faster."""

    if fixed_time <= 0:
        return 0.0

    return round(
        ((fixed_time - neuroroute_time) / fixed_time) * 100,
        2
    )


def calculate_quality_improvement(fixed_quality, neuroroute_quality):
    """Positive means NeuroRoute achieved a higher quality score."""

    if fixed_quality <= 0:
        return 0.0

    return round(
        ((neuroroute_quality - fixed_quality) / fixed_quality) * 100,
        2
    )


def calculate_benchmark_metrics(results):
    """Compare fixed pipeline and NeuroRoute performance."""

    if not results:
        return {
            "total_requests": 0,
            "fixed_average_time": 0.0,
            "neuroroute_average_time": 0.0,
            "overall_time_improvement_percent": 0.0,
            "average_per_request_improvement_percent": 0.0,
            "fixed_average_quality": 0.0,
            "neuroroute_average_quality": 0.0,
            "quality_improvement_percent": 0.0,
            "neuroroute_higher_quality_count": 0,
            "fixed_higher_quality_count": 0,
            "neuroroute_faster_count": 0,
            "fixed_faster_count": 0
        }

    fixed_times = [
        item["fixed_pipeline"]["execution_time_seconds"]
        for item in results
    ]

    neuroroute_times = [
        item["neuroroute"]["execution_time_seconds"]
        for item in results
    ]

    fixed_qualities = [
        (item["fixed_pipeline"].get("quality") or {}).get(
            "quality_score", 0
        )
        for item in results
    ]

    neuroroute_qualities = [
        (item["neuroroute"].get("quality") or {}).get(
            "quality_score", 0
        )
        for item in results
    ]

    improvements = [
        calculate_time_improvement(fixed, dynamic)
        for fixed, dynamic in zip(fixed_times, neuroroute_times)
    ]

    total_fixed_time = sum(fixed_times)
    total_neuroroute_time = sum(neuroroute_times)

    overall_improvement = calculate_time_improvement(
        total_fixed_time,
        total_neuroroute_time
    )

    fixed_average_quality = calculate_average(fixed_qualities)
    neuroroute_average_quality = calculate_average(neuroroute_qualities)

    quality_improvement = calculate_quality_improvement(
        fixed_average_quality,
        neuroroute_average_quality
    )

    return {
        "total_requests": len(results),
        "fixed_average_time": calculate_average(fixed_times),
        "neuroroute_average_time": calculate_average(neuroroute_times),
        "overall_time_improvement_percent": overall_improvement,
        "average_per_request_improvement_percent": calculate_average(
            improvements
        ),
        "fixed_average_quality": fixed_average_quality,
        "neuroroute_average_quality": neuroroute_average_quality,
        "quality_improvement_percent": quality_improvement,
        "neuroroute_higher_quality_count": sum(
            dynamic > fixed
            for fixed, dynamic in zip(
                fixed_qualities, neuroroute_qualities
            )
        ),
        "fixed_higher_quality_count": sum(
            fixed > dynamic
            for fixed, dynamic in zip(
                fixed_qualities, neuroroute_qualities
            )
        ),
        "neuroroute_faster_count": sum(
            dynamic < fixed
            for fixed, dynamic in zip(fixed_times, neuroroute_times)
        ),
        "fixed_faster_count": sum(
            fixed < dynamic
            for fixed, dynamic in zip(fixed_times, neuroroute_times)
        )
    }
