import csv
import json
import time
from pathlib import Path

import requests

from evaluate import (
    load_resources,
    retrieval_metrics,
    generate_answer,
    token_f1,
    citation_details,
    BENCHMARK_PATH,
    TOP_K
)

from hybrid_retrieval import (
    initialize_hybrid,
    hybrid_retrieve
)


# ---------------- CONFIGURATION ----------------

OUTPUT_DIR = Path("weighted_evaluation_results")

CANDIDATE_K = 10
RRF_K = 60

CONFIGURATIONS = [
    {
        "name": "equal_hybrid",
        "semantic_weight": 0.50,
        "bm25_weight": 0.50
    },
    {
        "name": "weighted_70_30",
        "semantic_weight": 0.70,
        "bm25_weight": 0.30
    },
    {
        "name": "weighted_80_20",
        "semantic_weight": 0.80,
        "bm25_weight": 0.20
    },
    {
        "name": "semantic_baseline",
        "semantic_weight": 1.00,
        "bm25_weight": 0.00
    }
]


# ---------------- SAVE JSON ----------------

def save_json(path, data):

    with path.open("w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )


# ---------------- SAVE CSV ----------------

def save_csv(path, rows):

    if not rows:
        return

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


# ---------------- EVALUATE CONFIGURATION ----------------

def evaluate_configuration(
    config,
    benchmark,
    model,
    collection,
    documents,
    bm25,
    documents_by_id
):

    name = config["name"]
    semantic_weight = config["semantic_weight"]
    bm25_weight = config["bm25_weight"]

    config_dir = OUTPUT_DIR / name

    config_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []
    diagnostic_results = []

    print("\n" + "=" * 55)
    print(f"Configuration: {name}")
    print(f"Semantic weight: {semantic_weight}")
    print(f"BM25 weight: {bm25_weight}")
    print("=" * 55)

    for index, item in enumerate(benchmark, start=1):

        question = item["question"]
        expected_answer = item["expected_answer"]
        relevant_sources = item["relevant_sources"]

        question_id = item.get("id", str(index))

        print(
            f"\n[{index}/{len(benchmark)}] "
            f"Evaluating {question_id}"
        )

        print(f"Question: {question}")

        # ---------------- HYBRID RETRIEVAL ----------------

        start = time.perf_counter()

        passages, diagnostics = hybrid_retrieve(
            question=question,
            model=model,
            collection=collection,
            documents=documents,
            bm25=bm25,
            documents_by_id=documents_by_id,
            top_k=TOP_K,
            candidate_k=CANDIDATE_K,
            semantic_weight=semantic_weight,
            bm25_weight=bm25_weight,
            rrf_k=RRF_K,
            return_diagnostics=True,
            expected_sources=relevant_sources
        )

        retrieval_time = time.perf_counter() - start

        diagnostic_results.append({
            "id": question_id,
            "question": question,
            "expected_sources": relevant_sources,
            **diagnostics
        })

        # ---------------- RETRIEVAL METRICS ----------------

        metrics = retrieval_metrics(
            passages,
            relevant_sources
        )

        # ---------------- ANSWER GENERATION ----------------

        answer = ""
        answer_f1 = 0.0
        generation_time = 0.0
        error = ""

        if passages:

            start = time.perf_counter()

            try:

                answer = generate_answer(
                    question,
                    passages
                )

                answer_f1 = token_f1(
                    expected_answer,
                    answer
                )

            except requests.RequestException as exc:

                error = f"Ollama error: {exc}"

            finally:

                generation_time = (
                    time.perf_counter() - start
                )

        else:

            error = "No passages retrieved."

        # ---------------- CITATION METRICS ----------------

        citations = citation_details(
            answer,
            relevant_sources,
            passages
        )

        retrieved_sources = [
            {
                "source": p["source"],
                "page": p["page"],
                "hybrid_score": p["hybrid_score"]
            }
            for p in passages
        ]

        # ---------------- STORE RESULTS ----------------

        row = {
            "id": question_id,
            "question": question,
            "semantic_weight": semantic_weight,
            "bm25_weight": bm25_weight,

            **metrics,

            "expected_sources": json.dumps(
                relevant_sources,
                ensure_ascii=False
            ),

            "retrieved_sources": json.dumps(
                retrieved_sources,
                ensure_ascii=False
            ),

            "retrieval_time_seconds": round(
                retrieval_time, 3
            ),

            "generation_time_seconds": round(
                generation_time, 3
            ),

            "answer_token_f1": round(
                answer_f1, 3
            ),

            **citations,

            "answer": answer,
            "error": error
        }

        results.append(row)

        # ---------------- TERMINAL OUTPUT ----------------

        print(
            f"Precision@{TOP_K}: "
            f"{metrics['precision_at_k']:.3f}"
        )

        print(
            f"Recall@{TOP_K}: "
            f"{metrics['recall_at_k']:.3f}"
        )

        print(
            f"Reciprocal Rank: "
            f"{metrics['reciprocal_rank']:.3f}"
        )

        print(f"Answer F1: {answer_f1:.3f}")

        print(
            f"Citation Match: "
            f"{citations['citation_match']}"
        )

        if error:
            print(f"Error: {error}")

    # ---------------- SUMMARY ----------------

    successful = [
        row for row in results
        if not row["error"]
    ]

    def average(key):

        if not successful:
            return 0.0

        return sum(
            row[key] for row in successful
        ) / len(successful)

    candidate_failures = [
        d["id"]
        for d in diagnostic_results
        if d.get("missing_from_candidates")
    ]

    fusion_failures = [
        d["id"]
        for d in diagnostic_results
        if d.get("lost_during_fusion")
    ]

    summary = {
        "configuration": name,

        "semantic_weight": semantic_weight,

        "bm25_weight": bm25_weight,

        "rrf_k": RRF_K,

        "candidate_k": CANDIDATE_K,

        "top_k": TOP_K,

        "total_questions": len(results),

        "successful_answers": len(successful),

        "mean_precision_at_k": round(
            average("precision_at_k"), 3
        ),

        "mean_recall_at_k": round(
            average("recall_at_k"), 3
        ),

        "mean_reciprocal_rank": round(
            average("reciprocal_rank"), 3
        ),

        "mean_answer_token_f1": round(
            average("answer_token_f1"), 3
        ),

        "citation_match_rate": round(
            average("citation_match"), 3
        ),

        "mean_citation_coverage": round(
            average("citation_coverage"), 3
        ),

        "answers_with_unsupported_citations": sum(
            bool(json.loads(
                row["unsupported_citations"]
            ))
            for row in successful
        ),

        "mean_retrieval_time_seconds": round(
            average("retrieval_time_seconds"), 3
        ),

        "mean_generation_time_seconds": round(
            average("generation_time_seconds"), 3
        ),

        "questions_with_candidate_failures":
            candidate_failures,

        "questions_with_fusion_failures":
            fusion_failures
    }

    # ---------------- EXPORT CONFIGURATION RESULTS ----------------

    save_csv(
        config_dir / "results.csv",
        results
    )

    save_json(
        config_dir / "summary.json",
        summary
    )

    save_json(
        config_dir / "diagnostics.json",
        diagnostic_results
    )

    print(f"\nCompleted: {name}")

    return summary


# ---------------- MAIN ----------------

def main():

    if not BENCHMARK_PATH.exists():

        raise FileNotFoundError(
            "benchmark.json not found."
        )

    with BENCHMARK_PATH.open(
        "r", encoding="utf-8"
    ) as file:

        benchmark = json.load(file)

    if not benchmark:

        raise ValueError(
            "benchmark.json contains no test cases."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ---------------- LOAD RESOURCES ----------------

    print("\nLoading embedding model and ChromaDB...")

    model, collection = load_resources()

    if collection.count() == 0:

        raise RuntimeError(
            "ChromaDB is empty."
        )

    # ---------------- INITIALIZE BM25 ----------------

    print("\nBuilding BM25 index...")

    start = time.perf_counter()

    documents, bm25, documents_by_id = (
        initialize_hybrid(collection)
    )

    index_time = time.perf_counter() - start

    print(f"Total chunks: {len(documents)}")

    print(
        f"BM25 index build time: "
        f"{index_time:.3f} seconds"
    )

    # ---------------- EVALUATE ALL CONFIGURATIONS ----------------

    comparison_results = []

    for config in CONFIGURATIONS:

        summary = evaluate_configuration(
            config=config,
            benchmark=benchmark,
            model=model,
            collection=collection,
            documents=documents,
            bm25=bm25,
            documents_by_id=documents_by_id
        )

        comparison_results.append(summary)

    # ---------------- SAVE COMPARISON ----------------

    save_json(
        OUTPUT_DIR / "comparison.json",
        comparison_results
    )

    # Flatten lists for CSV export.

    comparison_csv = []

    for summary in comparison_results:

        row = summary.copy()

        row["questions_with_candidate_failures"] = (
            json.dumps(
                row["questions_with_candidate_failures"]
            )
        )

        row["questions_with_fusion_failures"] = (
            json.dumps(
                row["questions_with_fusion_failures"]
            )
        )

        comparison_csv.append(row)

    save_csv(
        OUTPUT_DIR / "comparison.csv",
        comparison_csv
    )

    # ---------------- FINAL COMPARISON ----------------

    print("\n" + "=" * 65)
    print("WEIGHTED HYBRID SEARCH COMPARISON")
    print("=" * 65)

    for result in comparison_results:

        print(
            f"\nConfiguration: "
            f"{result['configuration']}"
        )

        print(
            f"Successful answers: "
            f"{result['successful_answers']}/"
            f"{result['total_questions']}"
        )

        print(
            f"Precision@{TOP_K}: "
            f"{result['mean_precision_at_k']:.3f}"
        )

        print(
            f"Recall@{TOP_K}: "
            f"{result['mean_recall_at_k']:.3f}"
        )

        print(
            f"MRR: "
            f"{result['mean_reciprocal_rank']:.3f}"
        )

        print(
            f"Answer F1: "
            f"{result['mean_answer_token_f1']:.3f}"
        )

        print(
            f"Citation Match: "
            f"{result['citation_match_rate']:.3f}"
        )

        print(
            f"Citation Coverage: "
            f"{result['mean_citation_coverage']:.3f}"
        )

        print(
            f"Retrieval Time: "
            f"{result['mean_retrieval_time_seconds']:.3f}s"
        )

        print(
            f"Generation Time: "
            f"{result['mean_generation_time_seconds']:.3f}s"
        )

    print("\nEvaluation completed.")

    print(
        f"Comparison CSV: "
        f"{OUTPUT_DIR / 'comparison.csv'}"
    )

    print(
        f"Comparison JSON: "
        f"{OUTPUT_DIR / 'comparison.json'}"
    )


if __name__ == "__main__":
    main()