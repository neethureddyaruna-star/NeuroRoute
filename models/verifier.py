from models.llm_manager import generate_response


VERIFIER_MODEL = "qwen2.5:1.5b"
VERIFIER_MAX_TOKENS = 128


def verify_response(user_input, response):
    """
    Reviews an AI-generated response against the user's question.

    Uses:
    1. Basic input validation.
    2. A lightweight document-question heuristic.
    3. A local Qwen model for other verification tasks.

    model_invoked indicates whether an actual verifier-model
    inference was attempted.

    Verification is a heuristic assessment, not a guarantee
    of factual correctness.
    """

    # 1. Validate user input.
    if not user_input or not user_input.strip():
        return {
            "verification_status": "failed",
            "verification_result": "User input is empty.",
            "model_invoked": False
        }

    # 2. Validate generated response.
    if not response or not response.strip():
        return {
            "verification_status": "failed",
            "verification_result": "AI response is empty.",
            "model_invoked": False
        }

    question = user_input.lower()
    answer = response.lower()

    # 3. Check straightforward document questions.
    document_terms = [
        "document",
        "documents",
        "pdf",
        "file",
        "files"
    ]

    document_actions = [
        "read",
        "extract",
        "retrieve",
        "process",
        "search"
    ]

    asks_about_documents = any(
        term in question for term in document_terms
    )

    answers_about_documents = (
        any(
            action in answer
            for action in document_actions
        )
        and any(
            term in answer
            for term in document_terms
        )
    )

    if asks_about_documents and answers_about_documents:
        return {
            "verification_status": "passed",
            "verification_result": (
                "VERDICT: PASS\n"
                "REASON: The response addresses the "
                "document-related question and describes "
                "relevant document operations."
            ),
            "model_invoked": False
        }

    # 4. Prepare the AI verification prompt.
    verification_prompt = f"""
You are an answer quality reviewer.

USER QUESTION:
{user_input}

AI RESPONSE:
{response}

Check whether the response:
1. Directly answers the question.
2. Contains apparent factual errors.
3. Contains incorrect calculations, if applicable.
4. Omits important information.
5. Makes unsupported claims.

Judge the response against the actual question.
Do not demand unnecessary details.

Return exactly this format:

VERDICT: PASS or REVIEW
REASON: Brief explanation
"""

    # 5. Run a short verification inference.
    review = generate_response(
        prompt=verification_prompt,
        model=VERIFIER_MODEL,
        num_predict=VERIFIER_MAX_TOKENS
    )

    # 6. Handle model communication errors.
    if review.startswith("Error:"):
        return {
            "verification_status": "review_required",
            "verification_result": (
                "VERDICT: REVIEW\n"
                f"REASON: Verification model error: {review}"
            ),
            "model_invoked": True
        }

    # 7. Interpret the verification verdict.
    review_upper = review.upper()

    if "VERDICT: PASS" in review_upper:
        status = "passed"

    else:
        status = "review_required"

    return {
        "verification_status": status,
        "verification_result": review,
        "model_invoked": True
    }