from app.agents.retrieval import (
    CatalogRetriever
)

from app.agents.context_builder import (
    ConversationContextBuilder
)

from app.agents.llm import (
    GroundedLLM
)


# ====================================
# INITIALIZE COMPONENTS
# ====================================

retriever = CatalogRetriever()

context_builder = (
    ConversationContextBuilder()
)

llm = GroundedLLM()


# ====================================
# QUERY WEIGHTING
# ====================================

WEIGHTED_SKILLS = {

    "java": 3,

    "spring": 3,

    "sql": 4,

    "aws": 4,

    "docker": 4,

    "microservices": 3,

    "backend": 2,

    "kubernetes": 3,

    "leadership": 3,

    "graduate": 3,

    "numerical": 2
}


class RecommendationEngine:

    # ====================================
    # BUILD QUERY
    # ====================================

    def build_weighted_query(
        self,
        context
    ):

        query_parts = []

        # ----------------------------
        # SENIORITY
        # ----------------------------

        if context.get(
            "seniority"
        ):

            query_parts.append(
                context["seniority"]
            )

        # ----------------------------
        # WEIGHTED SKILLS
        # ----------------------------

        for skill in context.get(
            "skills",
            []
        ):

            repeat_count = (
                WEIGHTED_SKILLS.get(
                    skill,
                    1
                )
            )

            for _ in range(
                repeat_count
            ):

                query_parts.append(
                    skill
                )

        # ----------------------------
        # FINAL QUERY
        # ----------------------------

        query = " ".join(
            query_parts
        ).strip()

        return query

    # ====================================
    # BUILD STRUCTURED RESPONSE
    # ====================================

    def build_recommendations(
        self,
        results
    ):

        recommendations = []

        for item in results:

            recommendations.append({

                "name": item.get(
                    "name",
                    "Unknown Assessment"
                ),

                "url": item.get(
                    "url",
                    "https://www.shl.com"
                ),

                "test_type": item.get(
                    "test_type",
                    "Unknown"
                )
            })

        return recommendations

    # ====================================
    # MAIN RECOMMENDATION FLOW
    # ====================================

    def recommend(
        self,
        messages
    ):

        # ====================================
        # BUILD CONTEXT
        # ====================================

        context = (
            context_builder.build(
                messages
            )
        )

        # ====================================
        # BUILD WEIGHTED QUERY
        # ====================================

        query = (
            self.build_weighted_query(
                context
            )
        )

        # ====================================
        # FALLBACK QUERY
        # ====================================

        if not query:

            query = context.get(
                "latest_user_message",
                ""
            )

        # ====================================
        # DEBUG QUERY
        # ====================================

        print("\nSEARCH QUERY:\n")

        print(query)

        # ====================================
        # HYBRID RETRIEVAL
        # ====================================

        try:

            results = (
                retriever.hybrid_search(
                    query=query,
                    top_k=5
                )
            )

        except Exception as e:

            print(
                "\nRETRIEVAL ERROR:\n"
            )

            print(e)

            return {

                "reply": (
                    "I encountered an issue "
                    "while retrieving SHL "
                    "assessments."
                ),

                "recommendations": [],

                "end_of_conversation": False
            }

        # ====================================
        # STRUCTURED RECOMMENDATIONS
        # ====================================

        recommendations = (
            self.build_recommendations(
                results
            )
        )

        # ====================================
        # GROUNDED LLM RESPONSE
        # ====================================

        try:

            reply = llm.generate(
                user_query=query,
                retrieved_items=results
            )

        except Exception as e:

            print(
                "\nLLM ERROR:\n"
            )

            print(e)

            # ----------------------------
            # SAFE FALLBACK
            # ----------------------------

            if recommendations:

                top_names = [

                    item["name"]

                    for item in (
                        recommendations[:3]
                    )
                ]

                joined = ", ".join(
                    top_names
                )

                reply = (
                    f"I recommend assessments such as "
                    f"{joined} based on the provided "
                    f"hiring requirements."
                )

            else:

                reply = (
                    "I found relevant SHL "
                    "assessments based on "
                    "the provided requirements."
                )

        # ====================================
        # FINAL RESPONSE
        # ====================================

        return {

            "reply": reply,

            "recommendations": recommendations,

            "end_of_conversation": False
        }