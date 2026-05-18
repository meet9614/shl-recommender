import os

import google.generativeai as genai

from dotenv import load_dotenv


# ====================================
# LOAD ENVIRONMENT VARIABLES
# ====================================

load_dotenv()


# ====================================
# READ API KEY
# ====================================

GEMINI_API_KEY = os.getenv(
    "GEMINI_API_KEY"
)


# ====================================
# CONFIGURE GEMINI
# ====================================

MODEL_AVAILABLE = False

if GEMINI_API_KEY:

    try:

        genai.configure(
            api_key=GEMINI_API_KEY
        )

        MODEL_AVAILABLE = True

    except Exception as e:

        print(
            f"Gemini configuration error: {e}"
        )

else:

    print(
        "WARNING: GEMINI_API_KEY not found."
    )


# ====================================
# LOAD MODEL
# ====================================

model = None

if MODEL_AVAILABLE:

    try:

        model = genai.GenerativeModel(
            "gemini-1.5-flash"
        )

    except Exception as e:

        print(
            f"Gemini model load error: {e}"
        )


# ====================================
# SYSTEM PROMPT
# ====================================

SYSTEM_PROMPT = """
You are an SHL assessment recommendation assistant.

STRICT RULES:
- Recommend ONLY assessments present in the retrieved catalog entries.
- NEVER invent assessments.
- NEVER invent URLs.
- NEVER hallucinate capabilities.
- NEVER mention products absent from the retrieved context.
- Refuse legal, medical, or immigration advice.
- Be concise, professional, and grounded.
- Explain recommendations based ONLY on retrieved assessments.
"""


class GroundedLLM:

    # ====================================
    # BUILD RETRIEVAL CONTEXT
    # ====================================

    def build_context(
        self,
        retrieved_items
    ):

        context_parts = []

        for item in retrieved_items:

            part = f"""
Assessment Name:
{item.get("name", "")}

Description:
{item.get("description", "")}

Test Type:
{item.get("test_type", "")}

URL:
{item.get("url", "")}
"""

            context_parts.append(
                part.strip()
            )

        return "\n\n".join(
            context_parts
        )

    # ====================================
    # BUILD PROMPT
    # ====================================

    def build_prompt(
        self,
        user_query,
        retrieved_items
    ):

        retrieval_context = (
            self.build_context(
                retrieved_items
            )
        )

        prompt = f"""
{SYSTEM_PROMPT}

USER QUERY:
{user_query}

RETRIEVED SHL ASSESSMENTS:
{retrieval_context}

TASK:
Generate a grounded recommendation response.

Requirements:
1. Explain why the retrieved assessments fit the role.
2. Mention relevant skills being evaluated.
3. Use ONLY retrieved assessments.
4. Do NOT hallucinate products or capabilities.
5. Keep response under 120 words.
6. Sound like a professional hiring assistant.
"""

        return prompt

    # ====================================
    # FALLBACK RESPONSE
    # ====================================

    def fallback_response(
        self,
        retrieved_items
    ):

        if not retrieved_items:

            return (
                "I could not find relevant "
                "SHL assessments for the "
                "provided requirements."
            )

        assessment_names = []

        for item in retrieved_items[:3]:

            assessment_names.append(
                item.get("name", "")
            )

        joined = ", ".join(
            assessment_names
        )

        return (
            f"I recommend assessments such as "
            f"{joined} based on the provided "
            f"hiring requirements."
        )

    # ====================================
    # GENERATE RESPONSE
    # ====================================

    def generate(
        self,
        user_query,
        retrieved_items
    ):

        # ====================================
        # NO MODEL AVAILABLE
        # ====================================

        if model is None:

            return self.fallback_response(
                retrieved_items
            )

        try:

            # ----------------------------
            # BUILD PROMPT
            # ----------------------------

            prompt = self.build_prompt(
                user_query=user_query,
                retrieved_items=retrieved_items
            )

            # ----------------------------
            # GENERATE
            # ----------------------------

            response = model.generate_content(
                prompt
            )

            # ----------------------------
            # EMPTY GUARD
            # ----------------------------

            if (
                not response
                or not response.text
            ):

                raise ValueError(
                    "Empty Gemini response"
                )

            text = response.text.strip()

            # ----------------------------
            # SAFETY FALLBACK
            # ----------------------------

            if len(text) < 10:

                return self.fallback_response(
                    retrieved_items
                )

            return text

        except Exception as e:

            print(
                f"LLM ERROR: {e}"
            )

            return self.fallback_response(
                retrieved_items
            )