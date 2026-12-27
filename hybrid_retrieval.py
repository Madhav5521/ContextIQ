import re
from rank_bm25 import BM25Okapi


# ---------------- TOKENIZATION ----------------

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


# ---------------- LOAD CHROMA DOCUMENTS ----------------

def load_documents(collection):

    data = collection.get(
        include=["documents", "metadatas"]
    )

    documents = []

    for doc_id, text, metadata in zip(
        data["ids"],
        data["documents"],
        data["metadatas"]
    ):

        metadata = metadata or {}

        if not text:
            continue

        documents.append({
            "id": doc_id,
            "text": text,
            "source": metadata.get("source", ""),
            "page": metadata.get("page", None)
        })

    return documents


# ---------------- BUILD BM25 INDEX ----------------

def build_bm25_index(documents):

    tokenized_corpus = [
        tokenize(doc["text"]) or ["__empty__"]
        for doc in documents
    ]

    return BM25Okapi(tokenized_corpus)


# ---------------- KEYWORD SEARCH ----------------

def keyword_search(
    question,
    documents,
    bm25,
    top_k=10
):

    query_tokens = tokenize(question)
    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    query_terms = set(query_tokens)
    results = []

    for i in ranked_indices:

        doc_terms = set(
            tokenize(documents[i]["text"])
        )

        if not query_terms.intersection(doc_terms):
            continue

        results.append(documents[i])

        if len(results) >= top_k:
            break

    return results


# ---------------- SEMANTIC SEARCH ----------------

def semantic_search(
    question,
    model,
    collection,
    documents_by_id,
    top_k=10
):

    count = collection.count()

    if count == 0:
        return []

    embedding = model.encode(
        [question],
        normalize_embeddings=True
    ).tolist()

    result = collection.query(
        query_embeddings=embedding,
        n_results=min(top_k, count),
        include=["documents", "metadatas"]
    )

    return [
        documents_by_id[doc_id]
        for doc_id in result["ids"][0]
        if doc_id in documents_by_id
    ]


# ---------------- WEIGHTED RRF ----------------

def reciprocal_rank_fusion(
    semantic_results,
    keyword_results,
    top_k=5,
    rrf_k=60,
    semantic_weight=0.7,
    bm25_weight=0.3
):

    if (
        semantic_weight < 0
        or bm25_weight < 0
        or semantic_weight + bm25_weight <= 0
    ):
        raise ValueError(
            "Weights must be non-negative "
            "and their sum must be positive."
        )

    if rrf_k < 0:
        raise ValueError("rrf_k must be non-negative.")

    scores = {}
    documents = {}

    ranked_lists = [
        (semantic_results, semantic_weight),
        (keyword_results, bm25_weight)
    ]

    for ranked_results, weight in ranked_lists:

        # A zero-weight method contributes no candidates.
        if weight == 0:
            continue

        for rank, doc in enumerate(
            ranked_results,
            start=1
        ):

            doc_id = doc["id"]

            if doc_id not in scores:
                scores[doc_id] = 0.0

            scores[doc_id] += (
                weight / (rrf_k + rank)
            )

            documents[doc_id] = doc

    ranked_ids = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    results = []

    for doc_id in ranked_ids[:top_k]:

        doc = documents[doc_id].copy()
        doc["hybrid_score"] = scores[doc_id]

        results.append(doc)

    return results


# ---------------- INITIALIZE HYBRID SEARCH ----------------

def initialize_hybrid(collection):

    documents = load_documents(collection)

    if not documents:
        raise RuntimeError(
            "No documents found in ChromaDB."
        )

    bm25 = build_bm25_index(documents)

    documents_by_id = {
        doc["id"]: doc
        for doc in documents
    }

    return documents, bm25, documents_by_id


# ---------------- DIAGNOSTIC HELPERS ----------------

def format_rankings(results):

    rankings = []

    for rank, doc in enumerate(results, start=1):

        entry = {
            "rank": rank,
            "id": doc["id"],
            "source": doc["source"],
            "page": doc["page"]
        }

        if "hybrid_score" in doc:
            entry["hybrid_score"] = round(
                doc["hybrid_score"], 6
            )

        rankings.append(entry)

    return rankings


def normalize_source(source, page):

    return (
        str(source).strip().lower(),
        str(page).strip()
    )


def build_diagnostics(
    semantic_results,
    keyword_results,
    final_results,
    expected_sources=None
):

    diagnostics = {
        "semantic_rankings": format_rankings(
            semantic_results
        ),
        "bm25_rankings": format_rankings(
            keyword_results
        ),
        "final_rankings": format_rankings(
            final_results
        )
    }

    if expected_sources is not None:

        semantic_pages = {
            normalize_source(
                doc["source"], doc["page"]
            )
            for doc in semantic_results
        }

        bm25_pages = {
            normalize_source(
                doc["source"], doc["page"]
            )
            for doc in keyword_results
        }

        final_pages = {
            normalize_source(
                doc["source"], doc["page"]
            )
            for doc in final_results
        }

        expected_pages = {
            normalize_source(
                item["source"], item["page"]
            )
            for item in expected_sources
        }

        candidate_pages = (
            semantic_pages | bm25_pages
        )

        expected_page_details = []

        for source, page in sorted(expected_pages):

            key = (source, page)

            expected_page_details.append({
                "source": source,
                "page": page,
                "in_semantic": key in semantic_pages,
                "in_bm25": key in bm25_pages,
                "in_candidate_pool": (
                    key in candidate_pages
                ),
                "in_final_results": key in final_pages,
                "lost_during_fusion": (
                    key in candidate_pages
                    and key not in final_pages
                )
            })

        diagnostics["expected_page_details"] = (
            expected_page_details
        )

        diagnostics["missing_from_candidates"] = [
            {"source": source, "page": page}
            for source, page in sorted(
                expected_pages - candidate_pages
            )
        ]

        diagnostics["lost_during_fusion"] = [
            {"source": source, "page": page}
            for source, page in sorted(
                (expected_pages & candidate_pages)
                - final_pages
            )
        ]

    return diagnostics


# ---------------- HYBRID RETRIEVAL ----------------

def hybrid_retrieve(
    question,
    model,
    collection,
    documents,
    bm25,
    documents_by_id,
    top_k=5,
    candidate_k=10,
    return_diagnostics=False,
    expected_sources=None,
    semantic_weight=0.7,
    bm25_weight=0.3,
    rrf_k=60
):

    semantic_results = semantic_search(
        question=question,
        model=model,
        collection=collection,
        documents_by_id=documents_by_id,
        top_k=candidate_k
    )

    keyword_results = keyword_search(
        question=question,
        documents=documents,
        bm25=bm25,
        top_k=candidate_k
    )

    results = reciprocal_rank_fusion(
        semantic_results=semantic_results,
        keyword_results=keyword_results,
        top_k=top_k,
        rrf_k=rrf_k,
        semantic_weight=semantic_weight,
        bm25_weight=bm25_weight
    )

    if return_diagnostics:

        diagnostics = build_diagnostics(
            semantic_results=semantic_results,
            keyword_results=keyword_results,
            final_results=results,
            expected_sources=expected_sources
        )

        diagnostics["semantic_weight"] = semantic_weight
        diagnostics["bm25_weight"] = bm25_weight
        diagnostics["rrf_k"] = rrf_k

        return results, diagnostics

    return results