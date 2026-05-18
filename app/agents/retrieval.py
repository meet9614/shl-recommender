import json
from typing import Dict, Any

import numpy as np

from rank_bm25 import BM25Okapi


# ====================================
# MODERNITY SIGNALS
# ====================================

MODERN_KEYWORDS = [

    "new",

    "cloud",

    "aws",

    "docker",

    "kubernetes",

    "microservices",

    "react",

    "angular",

    "spring",

    "api"
]

LEGACY_KEYWORDS = [

    "1.4",

    "2003",

    "2005",

    "legacy",

    "fundamental"
]

NOISE_KEYWORDS = [

    "smart interview live",

    "what is the value",

    "administrative"
]


# ====================================
# DOMAIN ROUTING
# ====================================

DOMAIN_PATTERNS = {

    "backend_engineering": [
        "java",
        "spring",
        "backend",
        "microservices",
        "sql",
        "docker",
        "aws",
        "api",
        "kubernetes",
        "rust"
    ],

    "frontend_engineering": [
        "angular",
        "react",
        "frontend",
        "javascript"
    ],

    "graduate": [
        "graduate",
        "entry-level",
        "campus",
        "trainee"
    ],

    "customer_service": [
        "customer service",
        "contact centre",
        "call center",
        "inbound"
    ],

    "sales": [
        "sales",
        "account executive",
        "business development"
    ],

    "leadership": [
        "leadership",
        "executive",
        "director",
        "cxo"
    ],

    "safety": [
        "safety",
        "plant",
        "chemical",
        "industrial",
        "operator"
    ],

    "healthcare": [
        "hipaa",
        "medical",
        "patient",
        "healthcare"
    ]
}


class CatalogRetriever:

    def __init__(
        self,
        catalog_path: str = "app/data/catalog.json"
    ):

        # ====================================
        # LOAD CATALOG
        # ====================================

        with open(
            catalog_path,
            "r",
            encoding="utf-8"
        ) as f:

            self.catalog = json.load(f)

        # ====================================
        # BUILD BM25 CORPUS
        # ====================================

        self.documents = []

        self.corpus = []

        for item in self.catalog:

            searchable_text = (
                self._build_searchable_text(
                    item
                )
            )

            self.documents.append({

                "text": searchable_text,

                "item": item
            })

            tokens = self._tokenize(
                searchable_text
            )

            self.corpus.append(
                tokens
            )

        self.bm25 = BM25Okapi(
            self.corpus
        )

    # ====================================
    # TOKENIZER
    # ====================================

    def _tokenize(
        self,
        text: str
    ):

        return (
            text
            .lower()
            .split()
        )

    # ====================================
    # BUILD SEARCHABLE TEXT
    # ====================================

    def _build_searchable_text(
        self,
        item
    ):

        fields = [

            item.get(
                "name",
                ""
            ),

            item.get(
                "description",
                ""
            ),

            item.get(
                "test_type",
                ""
            ),

            " ".join(
                item.get(
                    "skills",
                    []
                )
            ),

            " ".join(
                item.get(
                    "tags",
                    []
                )
            )
        ]

        return " ".join(
            fields
        ).lower()

    # ====================================
    # DETECT DOMAIN
    # ====================================

    def detect_domain(
        self,
        query
    ):

        query = query.lower()

        scores = {}

        for (
            domain,
            keywords
        ) in DOMAIN_PATTERNS.items():

            score = 0

            for keyword in keywords:

                if keyword in query:

                    score += 1

            scores[domain] = score

        best_domain = max(
            scores,
            key=scores.get
        )

        if scores[best_domain] == 0:

            return None

        return best_domain

    # ====================================
    # DOMAIN BONUS
    # ====================================

    def _domain_bonus(
        self,
        query: str,
        item: Dict[str, Any]
    ):

        searchable_text = (
            self._build_searchable_text(
                item
            )
        )

        bonus = 0.0

        domain = self.detect_domain(
            query
        )

        # ====================================
        # BACKEND
        # ====================================

        if domain == "backend_engineering":

            backend_terms = [

                "java",
                "spring",
                "docker",
                "aws",
                "microservices",
                "sql",
                "backend",
                "api"
            ]

            for term in backend_terms:

                if term in searchable_text:

                    bonus += 1.5

        # ====================================
        # FRONTEND
        # ====================================

        elif domain == "frontend_engineering":

            frontend_terms = [

                "react",
                "angular",
                "javascript",
                "frontend"
            ]

            for term in frontend_terms:

                if term in searchable_text:

                    bonus += 1.5

        # ====================================
        # SALES
        # ====================================

        elif domain == "sales":

            sales_terms = [

                "sales",
                "mq",
                "opq"
            ]

            for term in sales_terms:

                if term in searchable_text:

                    bonus += 2.0

        # ====================================
        # LEADERSHIP
        # ====================================

        elif domain == "leadership":

            leadership_terms = [

                "leadership",
                "executive",
                "director",
                "manager"
            ]

            for term in leadership_terms:

                if term in searchable_text:

                    bonus += 2.0

        # ====================================
        # MODERNITY BOOST
        # ====================================

        for keyword in MODERN_KEYWORDS:

            if keyword in searchable_text:

                bonus += 0.4

        # ====================================
        # LEGACY PENALTY
        # ====================================

        for keyword in LEGACY_KEYWORDS:

            if keyword in searchable_text:

                bonus -= 3.0

        # ====================================
        # NOISE PENALTY
        # ====================================

        for keyword in NOISE_KEYWORDS:

            if keyword in searchable_text:

                bonus -= 1.0

        return bonus

    # ====================================
    # DIVERSITY FILTER
    # ====================================

    def diversity_filter(
        self,
        ranked_items,
        limit=5
    ):

        selected = []

        used_categories = set()

        for item in ranked_items:

            searchable_text = (
                self._build_searchable_text(
                    item
                )
            )

            category = "general"

            if (
                "java" in searchable_text
                or "spring" in searchable_text
            ):

                category = "backend"

            elif (
                "docker" in searchable_text
                or "aws" in searchable_text
            ):

                category = "cloud"

            elif (
                "sql" in searchable_text
            ):

                category = "database"

            elif (
                "sales" in searchable_text
                or "mq" in searchable_text
                or "opq" in searchable_text
            ):

                category = "sales"

            if category not in used_categories:

                selected.append(
                    item
                )

                used_categories.add(
                    category
                )

            if len(selected) >= limit:

                break

        return selected

    # ====================================
    # BM25 SEARCH
    # ====================================

    def hybrid_search(
        self,
        query: str,
        top_k: int = 5
    ):

        tokenized_query = (
            self._tokenize(query)
        )

        scores = self.bm25.get_scores(
            tokenized_query
        )

        ranked_indices = np.argsort(
            scores
        )[::-1]

        reranked = []

        for idx in ranked_indices:

            item = self.documents[idx][
                "item"
            ]

            score = float(
                scores[idx]
            )

            score += self._domain_bonus(
                query=query,
                item=item
            )

            reranked.append({

                "item": item,

                "score": score
            })

        # ====================================
        # FINAL SORT
        # ====================================

        reranked.sort(

            key=lambda x: x["score"],

            reverse=True
        )

        ranked_items = [

            entry["item"]

            for entry in reranked
        ]

        # ====================================
        # DIVERSITY FILTER
        # ====================================

        final_results = (
            self.diversity_filter(
                ranked_items,
                limit=top_k
            )
        )

        return final_results

    # ====================================
    # COMPARATOR SUPPORT
    # ====================================

    def compare_candidates(
        self,
        assessment_a,
        assessment_b
    ):

        a_result = None

        b_result = None

        for item in self.catalog:

            name = item.get(
                "name",
                ""
            ).lower()

            if (
                assessment_a.lower()
                in name
            ):

                a_result = item

            if (
                assessment_b.lower()
                in name
            ):

                b_result = item

        return {

            "assessment_a": a_result,

            "assessment_b": b_result
        }