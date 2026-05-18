from fastapi import APIRouter

from app.schemas.chat import (
    ChatRequest,
    ChatResponse
)

from app.agents.policy import (
    determine_next_action
)

from app.agents.recommendation import (
    RecommendationEngine
)

from app.agents.comparator import (
    AssessmentComparator
)


router = APIRouter()

recommendation_engine = (
    RecommendationEngine()
)

comparator = (
    AssessmentComparator()
)


@router.post(
    "/chat",
    response_model=ChatResponse
)
def chat(
    request: ChatRequest
):

    action = determine_next_action(
        request.messages
    )

    latest_message = (
        request.messages[-1]
        .content
    )

    # ====================================
    # COMPARISON FLOW
    # ====================================

    if action == "compare":

        comparison = (
            comparator.compare(
                latest_message
            )
        )

        return ChatResponse(

            reply=comparison,

            recommendations=[],

            end_of_conversation=False
        )

    # ====================================
    # RECOMMENDATION FLOW
    # ====================================

    result = (
        recommendation_engine.recommend(
            request.messages
        )
    )

    return ChatResponse(

        reply=result["reply"],

        recommendations=result[
            "recommendations"
        ],

        end_of_conversation=result[
            "end_of_conversation"
        ]
    )