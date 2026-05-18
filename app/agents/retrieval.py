import json
import pickle
from typing import Dict, Any, List

import faiss
import numpy as np

from rank_bm25 import BM25Okapi

from sentence_transformers import (
    SentenceTransformer
)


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
# HIGH PRIORITY PATTERNS
# ====================================

HIGH_PRIORITY_PATTERNS = {

    "backend": [
        "java",
        "spring",
        "sql",
        "aws",
        "docker",
        "microservices",
        "backend",
        "api",
        "kubernetes",
        "rust"
    ],

    "frontend": [
        "react",
        "angular",
        "javascript",
        "frontend"
    ],

    "leadership": [
        "leadership",
        "executive",
        "director",
        "cxo",
        "management"
    ],

    "sales": [
        "sales",
        "business development",
        "account executive"
    ],

    "graduate": [
        "graduate",
        "entry-level",
        "campus",
        "trainee"
    ]
}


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
        catalog_path: str = "app/data/catalog.json",
        faiss_index_path: str = "app/data/faiss.index",
        embeddings_path: str = "app/data/embeddings.pkl"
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
        # EMBEDDING MODEL
        # ====================================

        self.embedding_model = (
            SentenceTransformer(
                "all-MiniLM-L6-v2"
            )
        )

        # ====================================
        # LOAD FAISS INDEX
        # ====================================

        self.faiss_index = (
            faiss.read_index(
                faiss_index_path
            )
        )

        # ====================================
        # LOAD EMBEDDINGS
        # ====================================

        with open(
            embeddings_path,
            "rb"
        ) as f:

            self.embeddings = pickle.load(f)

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
            )
        ]

        return " ".join(
            fields
        ).lower()

    # ====================================
    # DOMAIN BONUS
    # ====================================

    def _domain_bonus(
        self,
        query: str,
        item: Dict[str, Any]
    ):

        query = query.lower()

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
        # BACKEND ENGINEERING
        # ====================================

        if domain == "backend_engineering":

            backend_terms = [

                "java",
                "spring",
                "docker",
                "aws",
                "microservices",
                "sql",
                "kubernetes",
                "backend"
            ]

            for term in backend_terms:

                if term in searchable_text:

                    bonus += 1.5

            # Rust specialization
            if "rust" in query:

                if any(
                    term in searchable_text
                    for term in [
                        "systems",
                        "network",
                        "backend",
                        "performance"
                    ]
                ):

                    bonus += 2.0

        # ====================================
        # FRONTEND ENGINEERING
        # ====================================

        elif domain == "frontend_engineering":

            frontend_terms = [

                "angular",
                "react",
                "javascript",
                "frontend"
            ]

            for term in frontend_terms:

                if term in searchable_text:

                    bonus += 1.5

        # ====================================
        # GRADUATE HIRING
        # ====================================

        elif domain == "graduate":

            graduate_terms = [

                "verify",
                "graduate",
                "numerical",
                "scenarios"
            ]

            for term in graduate_terms:

                if term in searchable_text:

                    bonus += 2.0

        # ====================================
        # CUSTOMER SERVICE
        # ====================================

        elif domain == "customer_service":

            service_terms = [

                "customer service",
                "contact center",
                "call simulation",
                "phone simulation"
            ]

            for term in service_terms:

                if term in searchable_text:

                    bonus += 2.0

        # ====================================
        # SALES
        # ====================================

        elif domain == "sales":

            sales_terms = [

                "sales",
                "mq",
                "opq",
                "sales report"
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
                "manager",
                "opq"
            ]

            for term in leadership_terms:

                if term in searchable_text:

                    bonus += 2.0

        # ====================================
        # SAFETY
        # ====================================

        elif domain == "safety":

            safety_terms = [

                "safety",
                "dependability",
                "dsi",
                "industrial"
            ]

            for term in safety_terms:

                if term in searchable_text:

                    bonus += 2.0

        # ====================================
        # HEALTHCARE
        # ====================================

        elif domain == "healthcare":

            healthcare_terms = [

                "hipaa",
                "medical",
                "healthcare"
            ]

            for term in healthcare_terms:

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
    # BM25 SEARCH
    # ====================================

    def bm25_search(
        self,
        query: str,
        top_k: int = 20
    ):

        tokenized_query = (
            self._tokenize(query)
        )

        scores = self.bm25.get_scores(
            tokenized_query
        )

        ranked_indices = np.argsort(
            scores
        )[::-1][:top_k]

        results = []

        for idx in ranked_indices:

            item = self.documents[idx][
                "item"
            ]

            score = float(
                scores[idx]
            )

            results.append({

                "item": item,

                "score": score
            })

        return results

    # ====================================
    # VECTOR SEARCH
    # ====================================

    def vector_search(
        self,
        query: str,
        top_k: int = 20
    ):

        query_embedding = (
            self.embedding_model.encode(
                [query]
            )
        )

        distances, indices = (
            self.faiss_index.search(
                np.array(
                    query_embedding,
                    dtype=np.float32
                ),
                top_k
            )
        )

        results = []

        for i, idx in enumerate(
            indices[0]
        ):

            item = self.catalog[idx]

            similarity = (
                1 - distances[0][i]
            )

            results.append({

                "item": item,

                "score": float(
                    similarity
                )
            })

        return results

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
    # HYBRID SEARCH
    # ====================================

    def hybrid_search(
        self,
        query: str,
        top_k: int = 5
    ):

        bm25_results = (
            self.bm25_search(
                query=query,
                top_k=25
            )
        )

        vector_results = (
            self.vector_search(
                query=query,
                top_k=25
            )
        )

        combined_scores = {}

        # ====================================
        # BM25 SCORES
        # ====================================

        for result in bm25_results:

            item = result["item"]

            item_name = item.get(
                "name",
                ""
            )

            score = result["score"]

            combined_scores[
                item_name
            ] = {

                "item": item,

                "score": score * 1.5
            }

        # ====================================
        # VECTOR SCORES
        # ====================================

        for result in vector_results:

            item = result["item"]

            item_name = item.get(
                "name",
                ""
            )

            vector_score = (
                result["score"]
            )

            if (
                item_name
                in combined_scores
            ):

                combined_scores[
                    item_name
                ]["score"] += (
                    vector_score
                )

            else:

                combined_scores[
                    item_name
                ] = {

                    "item": item,

                    "score": vector_score
                }

        # ====================================
        # DOMAIN RERANKING
        # ====================================

        reranked = []

        for entry in (
            combined_scores.values()
        ):

            item = entry["item"]

            score = entry["score"]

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