"""Deterministic extractive response from guard-approved passages only."""

from copy import deepcopy


def generate_fallback(accepted_hits: list[dict]) -> dict:
    """Return an exact excerpt and its citation, or abstain.

    Choosing the first approved ranked passage is a baseline, not a proof
    that its content answers the question. No model or external API is used.
    """
    if not accepted_hits:
        return {
            "answer": "I do not have a verified source to answer this question.",
            "citations": [],
            "generation_mode": "abstention",
            "provider": None,
            "model": None,
        }

    # The Retriever sorts by descending score, and Guard preserves the order.
    source = accepted_hits[0]
    if (not isinstance(source, dict)
            or not isinstance(source.get("text"), str)
            or not source["text"].strip()
            or not isinstance(source.get("document_id"), str)
            or not source["document_id"].strip()
            or not isinstance(source.get("chunk_id"), str)
            or not source["chunk_id"].strip()
            or type(source.get("version")) is not int
            or source["version"] < 1):
        raise ValueError("Invalid approved passage")
    citation = {key: source[key] for key in ("document_id", "version", "chunk_id")}
    return {
        "answer": source["text"],
        "citations": [deepcopy(citation)],
        "generation_mode": "fallback",
        "provider": "fallback",
        "model": None,
    }
