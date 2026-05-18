import time

from pathlib import Path

import requests

from evaluate import (
    Evaluator
)

from trace_expectations import (
    TRACE_EXPECTATIONS
)


# ====================================
# CONFIG
# ====================================

API_URL = "http://127.0.0.1:8000/chat"

TRACE_FOLDER = "traces"

REQUEST_TIMEOUT = 30


# ====================================
# TRACE PARSER
# ====================================

def parse_trace(content):

    lines = content.splitlines()

    messages = []

    current_role = None

    buffer = []

    def flush_buffer():

        nonlocal buffer
        nonlocal current_role

        if current_role and buffer:

            text = "\n".join(
                buffer
            ).strip()

            if text:

                messages.append({
                    "role": current_role,
                    "content": text
                })

        buffer = []

    for raw_line in lines:

        line = raw_line.strip()

        if not line:
            continue

        lower = line.lower()

        # ====================================
        # USER BLOCK
        # ====================================

        if (
            lower == "**user**"
            or lower == "user"
        ):

            flush_buffer()

            current_role = "user"

            continue

        # ====================================
        # AGENT BLOCK
        # ====================================

        if (
            lower == "**agent**"
            or lower == "**assistant**"
            or lower == "assistant"
            or lower == "agent"
        ):

            flush_buffer()

            current_role = "assistant"

            continue

        # ====================================
        # REMOVE QUOTES
        # ====================================

        if line.startswith(">"):

            line = (
                line[1:]
                .strip()
            )

        # ====================================
        # SKIP METADATA
        # ====================================

        if (
            line.startswith("_")
            or line.startswith("###")
            or line.startswith("##")
        ):

            continue

        # ====================================
        # APPEND CONTENT
        # ====================================

        if current_role:

            buffer.append(line)

    # ====================================
    # FINAL FLUSH
    # ====================================

    flush_buffer()

    return messages


# ====================================
# CALL API
# ====================================

def call_api(messages):

    payload = {
        "messages": messages
    }

    response = requests.post(
        API_URL,
        json=payload,
        timeout=REQUEST_TIMEOUT
    )

    return response


# ====================================
# RUN SINGLE TRACE
# ====================================

def replay_trace(
    trace_path,
    evaluator
):

    print("\n" + "=" * 80)

    print(f"TRACE: {trace_path.name}")

    print("=" * 80)

    with open(
        trace_path,
        "r",
        encoding="utf-8"
    ) as f:

        content = f.read()

    messages = parse_trace(
        content
    )

    if not messages:

        print(
            "No messages parsed."
        )

        return

    print(
        f"\nParsed "
        f"{len(messages)} messages."
    )

    # ====================================
    # EXPECTED LABELS
    # ====================================

    expected_labels = (
        TRACE_EXPECTATIONS.get(
            trace_path.name,
            []
        )
    )

    print(
        f"\nExpected Labels: "
        f"{len(expected_labels)}"
    )

    # ====================================
    # REPLAY PROGRESSIVELY
    # ====================================

    conversation = []

    turn_number = 0

    for message in messages:

        conversation.append(message)

        # Only send after user turns
        if message["role"] != "user":
            continue

        turn_number += 1

        print("\n" + "-" * 60)

        print(
            f"TURN {turn_number}"
        )

        print("-" * 60)

        print(
            f"USER:\n"
        )

        print(
            message["content"]
        )

        try:

            print(
                "\nSending request..."
            )

            start_time = time.time()

            response = call_api(
                conversation
            )

            elapsed = (
                time.time() -
                start_time
            )

            print(
                "Response received."
            )

            print(
                f"Latency: "
                f"{elapsed:.2f}s"
            )

            print(
                f"STATUS: "
                f"{response.status_code}"
            )

            # ====================================
            # RECORD LATENCY
            # ====================================

            evaluator.record_latency(
                elapsed
            )

            # ====================================
            # NON-200
            # ====================================

            if response.status_code != 200:

                print(
                    "\nFAILED RESPONSE:"
                )

                print(response.text)

                continue

            # ====================================
            # JSON PARSE
            # ====================================

            data = response.json()

            # ====================================
            # EVALUATE RESPONSE
            # ====================================

            evaluator.evaluate_response(
                response=data,
                expected=expected_labels,
                latency=elapsed,
                turns=turn_number
            )

            # ====================================
            # ASSISTANT REPLY
            # ====================================

            print("\nASSISTANT:\n")

            print(
                data.get(
                    "reply",
                    ""
                )
            )

            # ====================================
            # RECOMMENDATIONS
            # ====================================

            recommendations = data.get(
                "recommendations",
                []
            )

            print(
                f"\nRECOMMENDATIONS "
                f"({len(recommendations)}):"
            )

            if not recommendations:

                print("- None")

            for rec in recommendations:

                print(
                    f"- "
                    f"{rec.get('name')}"
                )

            # ====================================
            # RECALL DEBUGGING
            # ====================================

            recall = (
                evaluator.compute_recall_at_k(
                    predicted=recommendations,
                    expected=expected_labels,
                    k=10
                )
            )

            print(
                f"\nRecall@10: "
                f"{recall:.2f}"
            )

        # ====================================
        # TIMEOUT
        # ====================================

        except requests.Timeout:

            print(
                "\nERROR: "
                "Request timed out."
            )

        # ====================================
        # CONNECTION ERROR
        # ====================================

        except requests.ConnectionError:

            print(
                "\nERROR: "
                "Could not connect "
                "to API server."
            )

        # ====================================
        # GENERAL ERROR
        # ====================================

        except Exception as e:

            print(
                f"\nERROR: {e}"
            )

        time.sleep(0.5)

    # ====================================
    # RECORD TURN COUNT
    # ====================================

    evaluator.record_turn_count(
        turn_number
    )


# ====================================
# MAIN
# ====================================

def main():

    evaluator = Evaluator()

    trace_dir = Path(
        TRACE_FOLDER
    )

    if not trace_dir.exists():

        print(
            f"Missing folder: "
            f"{TRACE_FOLDER}"
        )

        return

    files = sorted(
        trace_dir.glob("*.md")
    )

    print(
        f"\nFound "
        f"{len(files)} traces."
    )

    if not files:

        print(
            "No trace files found."
        )

        return

    # ====================================
    # RUN ALL TRACES
    # ====================================

    for file in files:

        replay_trace(
            file,
            evaluator
        )

    # ====================================
    # FINAL REPORT
    # ====================================

    evaluator.report()


# ====================================
# ENTRYPOINT
# ====================================

if __name__ == "__main__":

    main()