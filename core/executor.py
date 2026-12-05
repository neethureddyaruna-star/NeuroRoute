import re

from models.llm_manager import (
    generate_response,
    reset_last_generation_metrics,
    get_last_generation_metrics
)
from tools.calculator import calculate
from tools.image_processor import describe_image
from tools.audio_processor import transcribe_audio
from rag.retrieval import search_documents
from core.confidence import evaluate_confidence
from models.verifier import verify_response
from core.escalation import decide_escalation
from core.cost_tracker import start_timer, stop_timer, calculate_cost
from core.complexity import estimate_complexity
from evaluation.quality import evaluate_response
from database.db_manager import save_execution


def execute_route(
    user_input,
    route,
    document_context=None,
    file_path=None
):
    """
    Execute an adaptive NeuroRoute pathway.

    Supports text, image, audio, retrieval and calculator processing.
    Evaluates confidence and quality, performs one automatic retry
    using a stronger model when necessary, and records execution history.

    Tracks answer-generation calls, verification checks,
    and actual verifier-model inference attempts separately.
    """

    if not user_input or not user_input.strip():
        return {
            "response": "User input cannot be empty.",
            "route": route,
            "execution_status": "failed",
            "answer_generation_calls": 0,
            "verification_checks": 0,
            "verification_model_calls": 0,
            "total_model_calls": 0
        }

    start_time = start_timer()

    # Track actual model activity during this execution.
    counters = {
        "answer_generation_calls": 0,
        "verification_checks": 0,
        "verification_model_calls": 0
    }

    # Track token usage across answer-generation attempts.
    token_attempts = []

    def record_token_usage(metrics):
        token_attempts.append({
            "model": metrics.get("model"),
            "prompt_tokens": metrics.get("prompt_tokens"),
            "generated_tokens": metrics.get("generated_tokens"),
            "total_tokens": metrics.get("total_tokens")
        })


    model = route["model"]
    strategy = route["strategy"]
    modality = route.get("modality", "text")

    prompt = user_input
    tool_results = []
    retrieved_context = []

    # 1. Process image input.
    if modality == "image":
        if not file_path:
            return {
                "response": "Image file path is missing.",
                "route": route,
                "execution_status": "failed",
                "answer_generation_calls": 0,
                "verification_checks": 0,
                "verification_model_calls": 0,
                "total_model_calls": 0
            }

        image_result = describe_image(
            file_path,
            question=user_input
        )

        if not image_result["success"]:
            return {
                "response": image_result["error"],
                "route": route,
                "execution_status": "failed",
                "answer_generation_calls": 0,
                "verification_checks": 0,
                "verification_model_calls": 0,
                "total_model_calls": 0
            }

        prompt = (
            "Use this image analysis to answer the user's question.\n\n"
            f"IMAGE DESCRIPTION:\n{image_result['description']}\n\n"
            f"USER QUESTION:\n{user_input}"
        )

        tool_results.append("Image analysis completed.")

    # 2. Process audio input.
    elif modality == "audio":
        if not file_path:
            return {
                "response": "Audio file path is missing.",
                "route": route,
                "execution_status": "failed",
                "answer_generation_calls": 0,
                "verification_checks": 0,
                "verification_model_calls": 0,
                "total_model_calls": 0
            }

        audio_result = transcribe_audio(file_path)

        if not audio_result["success"]:
            return {
                "response": audio_result["error"],
                "route": route,
                "execution_status": "failed",
                "answer_generation_calls": 0,
                "verification_checks": 0,
                "verification_model_calls": 0,
                "total_model_calls": 0
            }

        transcript = audio_result["transcription"]

        prompt = (
            "Process the following audio transcription.\n\n"
            f"TRANSCRIPTION:\n{transcript}\n\n"
            f"USER INSTRUCTION:\n{user_input}"
        )

        tool_results.append(f"Audio transcription: {transcript}")

    # 3. Retrieve relevant document information.
    if route.get("retrieval") and document_context:
        retrieved_context = search_documents(
            user_input,
            document_context["chunks"],
            document_context["index"]
        )

        if retrieved_context:
            context_text = "\n".join(
                item["text"] for item in retrieved_context
            )

            prompt = (
                "Answer using the following document context.\n\n"
                f"DOCUMENT CONTEXT:\n{context_text}\n\n"
                f"{prompt}"
            )

    # 4. Execute calculator when selected.
    if "python" in route.get("tools", []):
        expression_match = re.search(
            r"(?:calculate\s+)?(-?\d+(?:\.\d+)?"
            r"(?:\s*[\+\-\*/\%\^]\s*-?\d+(?:\.\d+)?)+)",
            user_input,
            re.IGNORECASE
        )

        if expression_match:
            expression = expression_match.group(1)
            expression = expression.replace("^", "**")
            calculation = calculate(expression)

            if calculation["success"]:
                tool_results.append(
                    f"Calculator result: {calculation['result']}"
                )
            else:
                tool_results.append(
                    f"Calculator error: {calculation['error']}"
                )

    # 5. Add tool results.
    if tool_results:
        prompt += (
            "\n\nTOOL RESULTS:\n"
            + "\n".join(tool_results)
            + "\nUse these results in your answer."
        )

    # 6. Apply the selected strategy.
    if strategy == "reasoned":
        prompt = (
            "Provide a carefully structured answer.\n\n" + prompt
        )

    elif strategy == "advanced":
        prompt = (
            "Analyze the request carefully and provide "
            "a thorough, accurate answer.\n\n" + prompt
        )

    # 7. Evaluate one generated answer.
    def evaluate_attempt(answer):
        confidence_result = evaluate_confidence(
            response=answer,
            tool_results=tool_results,
            retrieved_context=retrieved_context
        )

        quality_result = evaluate_response(
            user_input=user_input,
            response=answer
        )

        verification_result = None

        if route.get("verification"):
            counters["verification_checks"] += 1

            verification_result = verify_response(
                user_input,
                answer
            )

            if verification_result.get("model_invoked", False):
                counters["verification_model_calls"] += 1

        escalation_result = decide_escalation(
            confidence_result,
            verification_result
        )

        return {
            "response": answer,
            "confidence": confidence_result,
            "quality": quality_result,
            "verification": verification_result,
            "escalation": escalation_result
        }

    # 8. Generate and evaluate the initial answer.
    initial_model = model

    counters["answer_generation_calls"] += 1

    reset_last_generation_metrics()
    initial_response = generate_response(
        prompt=prompt,
        model=initial_model
    )
    initial_metrics = get_last_generation_metrics()
    if initial_metrics is not None:
        record_token_usage(initial_metrics)

    initial_result = evaluate_attempt(initial_response)
    selected_result = initial_result

    retry_attempted = False
    retry_improved = False
    retry_result = None

    retry_model = None
    selected_model = initial_model

    initial_decision = initial_result["escalation"]["decision"]

    # 9. Retry once using a stronger model if necessary.
    if initial_decision in ["review", "escalate"]:
        retry_attempted = True

        initial_quality = (
            initial_result["quality"].get("quality_score", 0)
            if initial_result["quality"] else 0
        )

        initial_confidence = (
            initial_result["confidence"].get(
                "confidence_score", 0
            )
            if initial_result["confidence"] else 0
        )

        verification_feedback = "No verification feedback available."

        if initial_result["verification"]:
            verification_feedback = (
                initial_result["verification"].get(
                    "verification_result",
                    verification_feedback
                )
            )

        retry_prompt = (
            "Your previous answer needs improvement. "
            "Reconsider the task carefully and produce a better answer.\n\n"
            f"ORIGINAL TASK:\n{user_input}\n\n"
            f"PREVIOUS ANSWER:\n{initial_response}\n\n"
            f"PREVIOUS QUALITY SCORE: {initial_quality}\n"
            f"PREVIOUS CONFIDENCE SCORE: {initial_confidence}\n\n"
            f"VERIFICATION FEEDBACK:\n{verification_feedback}\n\n"
            f"AVAILABLE CONTEXT AND TOOL RESULTS:\n{prompt}\n\n"
            "Correct errors, address missing information, "
            "and provide a clear final answer."
        )

        # Escalate from Qwen 1.5B to Qwen 3B.
        # If already using Qwen 3B, retry with the same model.
        retry_model = (
            "qwen2.5:3b"
            if initial_model != "qwen2.5:3b"
            else initial_model
        )

        # Limit retry output to reduce unnecessary generation.
        counters["answer_generation_calls"] += 1

        reset_last_generation_metrics()
        retry_response = generate_response(
            prompt=retry_prompt,
            model=retry_model,
            num_predict=512
        )
        retry_metrics = get_last_generation_metrics()
        if retry_metrics is not None:
            record_token_usage(retry_metrics)

        retry_result = evaluate_attempt(retry_response)

        # Prefer a verified answer, then compare heuristic quality
        # and confidence. These signals are not calibrated probabilities.
        def result_rank(result):
            verification = result["verification"]

            verification_passed = (
                1 if verification and
                verification.get("verification_status") == "passed"
                else 0
            )

            quality_score = (
                result["quality"].get("quality_score", 0)
                if result["quality"] else 0
            )

            confidence_score = (
                result["confidence"].get("confidence_score", 0)
                if result["confidence"] else 0
            )

            return (
                verification_passed,
                quality_score,
                confidence_score
            )

        # Keep the retry only if its evaluation is better.
        if result_rank(retry_result) > result_rank(initial_result):
            selected_result = retry_result
            selected_model = retry_model
            retry_improved = True

    # 10. Use the selected answer and its evaluation.
    response = selected_result["response"]
    confidence = selected_result["confidence"]
    quality = selected_result["quality"]
    verification = selected_result["verification"]
    escalation = selected_result["escalation"]

    # 11. Measure total execution time, including retry.
    elapsed_time = stop_timer(start_time)

    cost_info = calculate_cost(
        elapsed_time,
        route.get("budget", "low")
    )

    if escalation["decision"] == "stop":
        execution_status = "stopped"

    elif escalation["decision"] in ["review", "escalate"]:
        execution_status = "needs_review"

    elif retry_improved:
        execution_status = "completed_after_retry"

    else:
        execution_status = "completed"

    # 12. Prepare database information.
    complexity_result = estimate_complexity(user_input)

    complexity = route.get(
        "complexity",
        complexity_result["complexity"]
    )

    quality_score = (
        quality.get("quality_score")
        if quality else None
    )

    confidence_score = (
        confidence.get("confidence_score")
        if confidence else None
    )

    verification_status = (
        verification.get("verification_status")
        if verification else "not_required"
    )

    # 13. Save execution history.
    database_record_id = None
    database_logging_status = "failed"

    try:
        database_record_id = save_execution(
            user_input=user_input,
            complexity=complexity,
            strategy=strategy,
            modality=modality,
            execution_time=elapsed_time,
            quality_score=quality_score,
            confidence_score=confidence_score,
            cost_level=cost_info["estimated_cost_level"],
            verification_status=verification_status
        )

        database_logging_status = "saved"

    except Exception as error:
        print(f"Database logging error: {error}")

    measured_attempts = [
        attempt for attempt in token_attempts
        if attempt["prompt_tokens"] is not None
        and attempt["generated_tokens"] is not None
    ]

    total_prompt_tokens = (
        sum(item["prompt_tokens"] for item in measured_attempts)
        if measured_attempts else None
    )
    total_generated_tokens = (
        sum(item["generated_tokens"] for item in measured_attempts)
        if measured_attempts else None
    )
    total_tokens = (
        total_prompt_tokens + total_generated_tokens
        if measured_attempts else None
    )

    # 14. Calculate actual model-call totals.
    total_model_calls = (
        counters["answer_generation_calls"]
        + counters["verification_model_calls"]
    )

    # 15. Return execution information.
    return {
        "response": response,
        "route": route,
        "initial_model": initial_model,
        "retry_model": retry_model,
        "selected_model": selected_model,
        "modality": modality,
        "tool_results": tool_results,
        "retrieved_context": retrieved_context,
        "confidence": confidence,
        "quality": quality,
        "verification": verification,
        "escalation": escalation,
        "initial_escalation": initial_result["escalation"],
        "retry_attempted": retry_attempted,
        "retry_improved": retry_improved,
        "initial_quality_score": (
            initial_result["quality"].get("quality_score")
            if initial_result["quality"] else None
        ),
        "initial_confidence_score": (
            initial_result["confidence"].get("confidence_score")
            if initial_result["confidence"] else None
        ),
        "retry_result": retry_result,
        "cost_info": cost_info,
        "execution_status": execution_status,
        "database_record_id": database_record_id,
        "database_logging_status": database_logging_status,

        # Actual execution counters.
        "answer_generation_calls": counters["answer_generation_calls"],
        "verification_checks": counters["verification_checks"],
        "verification_model_calls": counters["verification_model_calls"],
        "token_usage": {
            "attempts": token_attempts,
            "measured_attempts": len(measured_attempts),
            "prompt_tokens": total_prompt_tokens,
            "generated_tokens": total_generated_tokens,
            "total_tokens": total_tokens
        },
        "prompt_tokens": total_prompt_tokens,
        "generated_tokens": total_generated_tokens,
        "total_tokens": total_tokens,
        "total_model_calls": total_model_calls
    }