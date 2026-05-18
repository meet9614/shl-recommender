from rapidfuzz import fuzz

from app.agents.retrieval import (
    CatalogRetriever
)


# ====================================
# INITIALIZE RETRIEVER
# ====================================

retriever = CatalogRetriever()


# ====================================
# COMMON SHL ALIASES
# ====================================

ALIASES = {

    "opq":
        "Occupational Personality Questionnaire OPQ32r",

    "dsi":
        "Dependability and Safety Instrument",

    "verify g+":
        "Verify G+",

    "graduate scenarios":
        "Graduate Scenarios",

    "java frameworks":
        "Java Frameworks (New)",

    "aws":
        "Amazon Web Services (AWS) Development (New)"
}


class AssessmentComparator:

    # ====================================
    # NORMALIZE QUERY
    # ====================================

    def normalize_query(
        self,
        query: str
    ):

        normalized = (
            query
            .lower()
            .strip()
        )

        if normalized in ALIASES:

            return ALIASES[
                normalized
            ]

        return query

    # ====================================
    # EXTRACT ENTITY STRINGS
    # ====================================

    def extract_entities(
        self,
        text: str
    ):

        text = (
            text
            .lower()
            .strip()
        )

        separators = [

            " vs ",

            " versus ",

            "difference between"
        ]

        for separator in separators:

            if separator in text:

                parts = text.split(
                    separator
                )

                if len(parts) >= 2:

                    assessment_a = (
                        parts[0]
                        .replace(
                            "difference between",
                            ""
                        )
                        .strip()
                    )

                    assessment_b = (
                        parts[1]
                        .strip()
                    )

                    return (
                        assessment_a,
                        assessment_b
                    )

        return None, None

    # ====================================
    # FUZZY CATALOG MATCH
    # ====================================

    def fuzzy_match(
        self,
        query
    ):

        # ----------------------------
        # NORMALIZATION
        # ----------------------------

        query = self.normalize_query(
            query
        )

        best_match = None

        best_score = 0

        for item in retriever.catalog:

            name = item.get(
                "name",
                ""
            )

            # ----------------------------
            # MULTI-SIGNAL MATCHING
            # ----------------------------

            partial_score = (
                fuzz.partial_ratio(
                    query.lower(),
                    name.lower()
                )
            )

            token_score = (
                fuzz.token_sort_ratio(
                    query.lower(),
                    name.lower()
                )
            )

            score = max(
                partial_score,
                token_score
            )

            if score > best_score:

                best_score = score

                best_match = item

        # ----------------------------
        # STRICT THRESHOLD
        # ----------------------------

        if best_score < 70:

            return None

        return best_match

    # ====================================
    # BUILD COMPARISON RESPONSE
    # ====================================

    def build_response(
        self,
        a,
        b
    ):

        response = f"""
Comparison of SHL Assessments

1. {a.get("name", "Unknown")}

Focus:
{a.get("description", "No description available.")}

Test Type:
{a.get("test_type", "Unknown")}

URL:
{a.get("url", "https://www.shl.com")}


2. {b.get("name", "Unknown")}

Focus:
{b.get("description", "No description available.")}

Test Type:
{b.get("test_type", "Unknown")}

URL:
{b.get("url", "https://www.shl.com")}


Summary:
These assessments differ in evaluation focus,
candidate profiling depth, reporting style,
and intended hiring use-cases.
"""

        return response.strip()

    # ====================================
    # MAIN COMPARISON FLOW
    # ====================================

    def compare(
        self,
        query: str
    ):

        # ====================================
        # ENTITY EXTRACTION
        # ====================================

        assessment_a, assessment_b = (
            self.extract_entities(
                query
            )
        )

        # ====================================
        # EXTRACTION FAILURE
        # ====================================

        if (
            not assessment_a
            or not assessment_b
        ):

            return (
                "I could not identify "
                "the two SHL assessments "
                "to compare."
            )

        # ====================================
        # FUZZY MATCHING
        # ====================================

        a = self.fuzzy_match(
            assessment_a
        )

        b = self.fuzzy_match(
            assessment_b
        )

        # ====================================
        # MATCH FAILURE
        # ====================================

        if not a or not b:

            return (
                "I couldn't confidently "
                "match both assessments "
                "from the SHL catalog."
            )

        # ====================================
        # SAME ASSESSMENT GUARD
        # ====================================

        if (
            a.get("name")
            == b.get("name")
        ):

            return (
                "Both queries matched "
                "the same SHL assessment. "
                "Please specify two "
                "different assessments."
            )

        # ====================================
        # BUILD RESPONSE
        # ====================================

        return self.build_response(
            a,
            b
        )