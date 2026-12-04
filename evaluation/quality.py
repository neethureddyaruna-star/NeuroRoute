
import re


STOPWORDS = {
    "the", "is", "are", "was", "were", "a", "an", "and",
    "or", "of", "to", "in", "on", "for", "with", "by",
    "how", "what", "why", "when", "where", "who", "explain",
    "describe", "tell", "me", "about", "please", "can", "you",
    "this", "that", "these", "those", "does", "do", "did",
    "work", "works", "give", "example", "simple",
    "say", "short", "brief", "briefly", "sentence", "one",
    "summarize", "summarise", "quick", "quickly"
}


UNCERTAINTY_PHRASES = [
    "i don't know",
    "i am not sure",
    "i'm not sure",
    "cannot answer",
    "unable to answer",
    "insufficient information"
]


CONCISE_REQUEST_PHRASES = [
    "short answer",
    "short sentence",
    "one sentence",
    "briefly",
    "in brief",
    "be concise",
    "keep it short",
    "in one sentence",
    "quick answer"
]


def extract_keywords(text):
    """Extract meaningful words from text."""

    words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())

    return {
        word for word in words
        if word not in STOPWORDS
    }


def calculate_relevance(user_input, response):
    """
    Estimate keyword relevance between the request
    and the generated response.

    A neutral score is used when the request contains
    no extractable keywords. This avoids assuming
    perfect relevance without supporting evidence.
    """

    question_keywords = extract_keywords(user_input)
    response_keywords = extract_keywords(response)

    if not question_keywords:
        return 50

    matched_keywords = question_keywords.intersection(
        response_keywords
    )

    return round(
        len(matched_keywords) / len(question_keywords) * 100
    )


def calculate_completeness(response, user_input=""):
    """
    Estimate completeness while respecting explicit
    requests for concise answers.
    """

    words = response.split()
    word_count = len(words)

    sentence_count = len(
        re.findall(r"[.!?]+", response)
    )

    request = user_input.lower()

    concise_requested = any(
        phrase in request
        for phrase in CONCISE_REQUEST_PHRASES
    )

    if concise_requested:
        if word_count == 0:
            return 0

        if word_count <= 30:
            return 100

    score = 0

    if word_count >= 10:
        score += 40

    if word_count >= 30:
        score += 30

    if sentence_count >= 2:
        score += 30

    return min(score, 100)


def calculate_clarity(response):
    """Penalize excessive word repetition."""

    words = re.findall(
        r"\b[a-zA-Z]{3,}\b",
        response.lower()
    )

    if len(words) < 5:
        return 100

    unique_words = set(words)

    repetition_ratio = (
        len(unique_words) / len(words)
    )

    return round(repetition_ratio * 100)


def evaluate_response(user_input, response):
    """
    Evaluate response relevance, completeness,
    and basic clarity using text-based heuristics.

    These scores do not measure factual accuracy.
    """

    if not response or not response.strip():
        return {
            "quality_score": 0,
            "relevance_score": 0,
            "completeness_score": 0,
            "clarity_score": 0,
            "quality_level": "low",
            "reasons": ["No response was generated."]
        }

    relevance_score = calculate_relevance(
        user_input,
        response
    )

    completeness_score = calculate_completeness(
        response,
        user_input
    )

    clarity_score = calculate_clarity(response)

    # Weighted quality calculation.
    quality_score = round(
        relevance_score * 0.45
        + completeness_score * 0.35
        + clarity_score * 0.20
    )

    # Penalize explicit uncertainty.
    lower_response = response.lower()

    if any(
        phrase in lower_response
        for phrase in UNCERTAINTY_PHRASES
    ):
        quality_score -= 15

    quality_score = max(
        0,
        min(quality_score, 100)
    )

    if quality_score >= 70:
        quality_level = "high"

    elif quality_score >= 40:
        quality_level = "medium"

    else:
        quality_level = "low"

    word_count = len(response.split())

    return {
        "quality_score": quality_score,
        "relevance_score": relevance_score,
        "completeness_score": completeness_score,
        "clarity_score": clarity_score,
        "quality_level": quality_level,
        "reasons": [
            f"Keyword relevance: {relevance_score}/100",
            f"Response completeness: {completeness_score}/100",
            f"Response clarity: {clarity_score}/100",
            f"Response word count: {word_count}"
        ]
    }
