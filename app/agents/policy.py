from enum import Enum


# ====================================
# INTENTS
# ====================================

class Intent(str, Enum):

    RECOMMEND = "recommend"

    COMPARE = "compare"

    REFINE = "refine"

    CLARIFY = "clarify"


# ====================================
# COMPARISON KEYWORDS
# ====================================

COMPARE_PATTERNS = [

    " vs ",

    " versus ",

    "difference between",

    "compare"
]


# ====================================
# REFINEMENT KEYWORDS
# ====================================

REFINE_PATTERNS = [

    "add",

    "include",

    "also add",

    "append",

    "remove",

    "drop",

    "exclude",

    "replace",

    "instead"
]


# ====================================
# SHORT CONTEXT RESPONSES
# ====================================

SHORT_CONTEXT_RESPONSES = [

    "english",

    "spanish",

    "us",

    "uk",

    "remote",

    "hybrid",

    "yes",

    "no"
]


# ====================================
# CLARIFICATION DETECTOR
# ====================================

def needs_clarification(
    text: str
):

    text = text.lower()

    # Extremely short vague prompts
    if len(text.split()) <= 2:

        vague_terms = [

            "help",

            "assessment",

            "test",

            "hiring",

            "engineer"
        ]

        if any(
            term in text
            for term in vague_terms
        ):

            return True

    return False


# ====================================
# MAIN POLICY ENGINE
# ====================================

class ConversationPolicy:

    def detect_intent(
        self,
        messages
    ):

        # ====================================
        # EMPTY
        # ====================================

        if not messages:

            return Intent.CLARIFY

        latest_text = (

            messages[-1]
            .content
            .lower()
            .strip()
        )

        # ====================================
        # SHORT CONTEXTUAL REFINEMENTS
        # ====================================

        if (
            len(messages) > 1
            and latest_text in (
                SHORT_CONTEXT_RESPONSES
            )
        ):

            return Intent.REFINE

        # ====================================
        # COMPARISON
        # ====================================

        if any(
            pattern in latest_text
            for pattern in (
                COMPARE_PATTERNS
            )
        ):

            return Intent.COMPARE

        # ====================================
        # REFINEMENT
        # ====================================

        if any(
            pattern in latest_text
            for pattern in (
                REFINE_PATTERNS
            )
        ):

            return Intent.REFINE

        # ====================================
        # CONTEXTUAL FOLLOW-UP MEMORY
        # ====================================

        if len(messages) > 1:

            previous_user_text = " ".join(

                [
                    m.content.lower()

                    for m in messages[:-1]

                    if m.role == "user"
                ]
            )

            # Preserve refinement flow
            if any(
                word in latest_text
                for word in [
                    "aws",
                    "docker",
                    "spring",
                    "sql",
                    "java",
                    "react",
                    "angular"
                ]
            ):

                if any(
                    tech in previous_user_text
                    for tech in [
                        "backend",
                        "frontend",
                        "engineer",
                        "developer"
                    ]
                ):

                    return Intent.REFINE

        # ====================================
        # CLARIFICATION
        # ====================================

        if (
            needs_clarification(
                latest_text
            )
            and len(messages) <= 1
        ):

            return Intent.CLARIFY

        # ====================================
        # DEFAULT
        # ====================================

        return Intent.RECOMMEND


# ====================================
# BACKWARD COMPATIBILITY
# ====================================

policy_engine = ConversationPolicy()


def determine_next_action(
    messages
):

    return policy_engine.detect_intent(
        messages
    )