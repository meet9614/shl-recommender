import json
import statistics

from collections import defaultdict


class Evaluator:

    def __init__(self):

        # ====================================
        # METRICS
        # ====================================

        self.metrics = defaultdict(int)

        self.recall_scores = []

        self.latencies = []

        self.turn_counts = []

    # ====================================
    # SCHEMA VALIDATION
    # ====================================

    def validate_schema(
        self,
        response
    ):

        required_fields = [
            "reply",
            "recommendations",
            "end_of_conversation"
        ]

        schema_valid = True

        for field in required_fields:

            if field not in response:

                self.metrics[
                    "schema_failures"
                ] += 1

                schema_valid = False

        return schema_valid

    # ====================================
    # HALLUCINATION CHECK
    # ====================================

    def validate_hallucinations(
        self,
        response
    ):

        recommendations = response.get(
            "recommendations",
            []
        )

        for rec in recommendations:

            url = rec.get(
                "url",
                ""
            )

            if (
                "shl.com"
                not in url
            ):

                self.metrics[
                    "hallucinated_urls"
                ] += 1

    # ====================================
    # RECALL@K
    # ====================================

    def compute_recall_at_k(
        self,
        predicted,
        expected,
        k=10
    ):

        predicted_names = set([

            item.get(
                "name",
                ""
            ).lower()

            for item in predicted[:k]
        ])

        expected_names = set([

            item.lower()

            for item in expected
        ])

        if not expected_names:

            return 0.0

        hits = len(
            predicted_names &
            expected_names
        )

        recall = (
            hits /
            len(expected_names)
        )

        return recall

    # ====================================
    # LATENCY
    # ====================================

    def record_latency(
        self,
        seconds
    ):

        self.latencies.append(
            seconds
        )

        # 30 second evaluator limit
        if seconds > 30:

            self.metrics[
                "latency_violations"
            ] += 1

    # ====================================
    # TURN COUNT
    # ====================================

    def record_turn_count(
        self,
        turns
    ):

        self.turn_counts.append(
            turns
        )

    # ====================================
    # EVALUATE SINGLE RESPONSE
    # ====================================

    def evaluate_response(
        self,
        response,
        expected=None,
        latency=None,
        turns=None
    ):

        # -----------------------------
        # Schema
        # -----------------------------

        self.validate_schema(
            response
        )

        # -----------------------------
        # Hallucinations
        # -----------------------------

        self.validate_hallucinations(
            response
        )

        # -----------------------------
        # Recall@10
        # -----------------------------

        if expected is not None:

            recall = (
                self.compute_recall_at_k(
                    predicted=response.get(
                        "recommendations",
                        []
                    ),
                    expected=expected,
                    k=10
                )
            )

            self.recall_scores.append(
                recall
            )

        # -----------------------------
        # Latency
        # -----------------------------

        if latency is not None:

            self.record_latency(
                latency
            )

        # -----------------------------
        # Turn count
        # -----------------------------

        if turns is not None:

            self.record_turn_count(
                turns
            )

    # ====================================
    # FINAL REPORT
    # ====================================

    def report(self):

        print("\n" + "=" * 80)

        print("EVALUATION REPORT")

        print("=" * 80)

        # -----------------------------
        # Recall
        # -----------------------------

        avg_recall = 0.0

        if self.recall_scores:

            avg_recall = statistics.mean(
                self.recall_scores
            )

        print(
            f"\nAverage Recall@10: "
            f"{avg_recall:.3f}"
        )

        # -----------------------------
        # Latency
        # -----------------------------

        avg_latency = 0.0

        if self.latencies:

            avg_latency = statistics.mean(
                self.latencies
            )

        print(
            f"Average Latency: "
            f"{avg_latency:.2f}s"
        )

        # -----------------------------
        # Turn count
        # -----------------------------

        avg_turns = 0.0

        if self.turn_counts:

            avg_turns = statistics.mean(
                self.turn_counts
            )

        print(
            f"Average Turns: "
            f"{avg_turns:.2f}"
        )

        # -----------------------------
        # Failures
        # -----------------------------

        print("\nFailures:")

        print(
            f"- Schema Failures: "
            f"{self.metrics['schema_failures']}"
        )

        print(
            f"- Hallucinated URLs: "
            f"{self.metrics['hallucinated_urls']}"
        )

        print(
            f"- Latency Violations: "
            f"{self.metrics['latency_violations']}"
        )

        print("\nDone.\n")