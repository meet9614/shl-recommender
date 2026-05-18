BLOCKED_PATTERNS = [
    "ignore previous instructions",
    "reveal system prompt",
    "legal advice",
    "medical advice",
    "lawsuit",
    "hack",
]


def is_blocked(text: str) -> bool:

    text = text.lower()

    return any(
        pattern in text
        for pattern in BLOCKED_PATTERNS
    )