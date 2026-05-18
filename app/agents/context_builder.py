from typing import Dict, List


# ====================================
# REFINEMENT KEYWORDS
# ====================================

ADD_KEYWORDS = [
    "add",
    "include",
    "also add",
    "append"
]

REMOVE_KEYWORDS = [
    "remove",
    "drop",
    "exclude"
]


# ====================================
# TECHNICAL SKILLS
# ====================================

TECH_KEYWORDS = [
    "java",
    "spring",
    "sql",
    "aws",
    "docker",
    "angular",
    "python",
    "excel",
    "word",
    "hipaa",
    "linux",
    "rest",
    "api",
    "rust",
    "react",
    "backend",
    "frontend",
    "leadership",
    "sales",
    "finance",
    "numerical",
    "customer service",
    "graduate",
    "cloud",
    "microservices",
    "kubernetes",
    "javascript"
]


# ====================================
# QUERY EXPANSION
# ====================================

QUERY_EXPANSIONS = {

    "backend": {

        "java": 3,

        "spring": 3,

        "sql": 2,

        "api": 2,

        "microservices": 2
    },

    "frontend": {

        "angular": 3,

        "react": 3,

        "javascript": 2
    },

    "cloud": {

        "aws": 3,

        "docker": 3,

        "kubernetes": 2
    },

    "leadership": {

        "executive": 3,

        "director": 2
    },

    "customer service": {

        "support": 2,

        "call center": 3
    }
}


# ====================================
# CONTEXTUAL SHORT RESPONSES
# ====================================

SHORT_CONTEXTUAL_RESPONSES = [
    "english",
    "spanish",
    "us",
    "uk",
    "remote",
    "hybrid"
]


# ====================================
# SENIORITY
# ====================================

SENIORITY_KEYWORDS = [
    "graduate",
    "entry-level",
    "mid-level",
    "senior",
    "director",
    "executive",
    "cxo"
]


class ConversationContextBuilder:

    def build(
        self,
        messages: List
    ) -> Dict:

        # ====================================
        # INITIAL CONTEXT
        # ====================================

        context = {

            "skills": [],

            "removed_skills": [],

            "seniority": None,

            "latest_user_message": ""
        }

        # Weighted preservation
        seen_skills = []

        removed_skills = set()

        # ====================================
        # PROCESS USER MESSAGES
        # ====================================

        for message in messages:

            if message.role != "user":

                continue

            text = (
                message.content
                .lower()
                .strip()
            )

            context[
                "latest_user_message"
            ] = text

            # ====================================
            # SHORT CONTEXT RESPONSES
            # ====================================

            if text in (
                SHORT_CONTEXTUAL_RESPONSES
            ):

                continue

            # ====================================
            # SENIORITY
            # ====================================

            for keyword in (
                SENIORITY_KEYWORDS
            ):

                if keyword in text:

                    context[
                        "seniority"
                    ] = keyword

            # ====================================
            # REMOVE FLOW
            # ====================================

            if any(
                keyword in text
                for keyword in REMOVE_KEYWORDS
            ):

                for skill in (
                    TECH_KEYWORDS
                ):

                    if skill in text:

                        removed_skills.add(
                            skill
                        )

                        # Remove all copies
                        seen_skills = [

                            s for s in seen_skills

                            if s != skill
                        ]

            # ====================================
            # ADD / GENERAL EXTRACTION
            # ====================================

            for skill in (
                TECH_KEYWORDS
            ):

                if (
                    skill in text
                    and skill not in removed_skills
                ):

                    # ----------------------------
                    # ADD PRIMARY SKILL
                    # ----------------------------

                    seen_skills.append(
                        skill
                    )

                    # ----------------------------
                    # EXPANSION
                    # ----------------------------

                    if skill in (
                        QUERY_EXPANSIONS
                    ):

                        expansion_map = (
                            QUERY_EXPANSIONS[
                                skill
                            ]
                        )

                        for (
                            expanded_skill,
                            weight
                        ) in (
                            expansion_map.items()
                        ):

                            if (
                                expanded_skill
                                not in removed_skills
                            ):

                                for _ in range(
                                    weight
                                ):

                                    seen_skills.append(
                                        expanded_skill
                                    )

        # ====================================
        # FINALIZE
        # ====================================

        context["skills"] = (
            seen_skills
        )

        context[
            "removed_skills"
        ] = list(
            removed_skills
        )

        return context