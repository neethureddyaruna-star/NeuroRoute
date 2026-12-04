
from core.learning import recommend_strategy


def select_route(complexity_result, modality="text", user_input=""):
    """
    Select an adaptive execution pathway using:
    - Input complexity
    - Model selection
    - Task requirements
    - Input modality
    - Historical strategy performance

    Historical learning can optimize strategies only within
    the allowed strategies for each complexity level.
    """

    complexity = complexity_result["complexity"]
    text = user_input.lower()

    # 1. Detect task requirements.
    calculation_keywords = [
        "calculate", "compute", "solve",
        "equation", "arithmetic"
    ]

    coding_keywords = [
        "write code", "debug", "implement",
        "program", "python code", "script"
    ]

    retrieval_keywords = [
        "document", "documents", "pdf",
        "file", "files", "uploaded",
        "according to the document",
        "based on the document"
    ]

    verification_keywords = [
        "verify", "validate", "fact-check",
        "prove", "check accuracy"
    ]

    needs_calculation = any(
        keyword in text for keyword in calculation_keywords
    )

    needs_coding = any(
        keyword in text for keyword in coding_keywords
    )

    needs_retrieval = any(
        keyword in text for keyword in retrieval_keywords
    )

    needs_verification = any(
        keyword in text for keyword in verification_keywords
    )

    # 2. Select initial model, strategy and compute budget.
    if complexity == "low":
        model = "qwen2.5:1.5b"
        strategy = "direct"
        budget = "low"
        allowed_strategies = ["direct"]

    elif complexity == "medium":
        model = "qwen2.5:1.5b"
        strategy = "reasoned"
        budget = "medium"
        allowed_strategies = ["direct", "reasoned"]

    elif complexity == "high":
        model = "qwen2.5:3b"
        strategy = "advanced"
        budget = "high"
        allowed_strategies = ["advanced"]

    else:
        raise ValueError(
            f"Unknown complexity level: {complexity}"
        )

    default_strategy = strategy

    # 3. Learn from historical strategy performance.
    learning_result = recommend_strategy(complexity)

    historical_recommendation = learning_result.get(
        "recommended_strategy"
    )

    learning_reason = learning_result.get(
        "reason",
        "Default router strategy selected."
    )

    # 4. Apply learning only when the recommendation
    # is appropriate for the current complexity.
    if historical_recommendation in allowed_strategies:
        strategy = historical_recommendation

    elif historical_recommendation is not None:
        learning_reason = (
            f"Historical strategy '{historical_recommendation}' "
            f"is not allowed for {complexity} complexity. "
            f"Using the default strategy '{default_strategy}'."
        )

    # 5. Select computational tools.
    tools = []

    if needs_calculation or needs_coding:
        tools.append("python")

    # 6. Decide whether retrieval is needed.
    retrieval = (
        needs_retrieval
        or (complexity == "high" and modality == "text")
    )

    # 7. Decide whether independent verification is requested.
    verification = (
        needs_verification
        or complexity in ["medium", "high"]
        or modality in ["image", "audio"]
    )

    # 8. Apply modality-specific processing.
    if modality in ["image", "audio"]:
        strategy = "multimodal"

    # 9. Construct the execution route.
    route = {
        "model": model,
        "strategy": strategy,
        "default_strategy": default_strategy,
        "recommended_strategy": historical_recommendation,
        "learning_reason": learning_reason,
        "complexity": complexity,
        "retrieval": retrieval,
        "tools": tools,
        "verification": verification,
        "budget": budget,
        "description": (
            f"{complexity.capitalize()} complexity request "
            f"using {model} and {strategy} processing"
        ),
        "modality": modality
    }

    return route
