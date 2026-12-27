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
    print_sources,
    BENCHMARK_PATH,
    TOP_K
)

from hybrid_retrieval import (
    initialize_hybrid,
    hybrid_retrieve
)


# ---------------- CONFIGURATION ----------------

OUTPUT_DIR = Path("hybrid_evaluation_results")

CANDIDATE_K = 10


# ---------------- MAIN EVALUATION ----------------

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

    # ---------------- LOAD RESOURCES ----------------

    print("\nLoading embedding model and ChromaDB...")

    model, collection = load_resources()

    if collection.count() == 0:
        raise RuntimeError(
            "ChromaDB is empty."
        )

    # ---------------- INITIALIZE BM25 ----------------

    print("\nBuilding BM25 keyword index...")

    start = time.perf_counter()

    documents, bm25, documents_by_id = (
        initialize_hybrid(collection)
    )

    index_time = time.perf_counter() - start

    print(f"Total chunks: {len(documents)}")
    print(f"Index build time: {index_time:.3f} seconds")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []
    diagnostic_results = []

    # ---------------- EVALUATE QUESTIONS ----------------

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
            return_diagnostics=True,
            expected_sources=relevant_sources
        )

        retrieval_time = time.perf_counter() - start

        print_sources(relevant_sources, passages)

        # ---------------- SAVE DIAGNOSTICS ----------------

        diagnostic_results.append({
            "id": question_id,
            "question": question,
            "expected_sources": relevant_sources,
            **diagnostics
        })

        # ---------------- DIAGNOSTIC TERMINAL OUTPUT ----------------

        print("\n--- Retrieval Diagnostics ---")

        for page in diagnostics.get(
            "expected_page_details", []
        ):

            print(
                f"Source: {page['source']} | "
                f"Page: {page['page']}"
            )

            print(
                f"  Semantic: "
                f"{page['in_semantic']}"
            )

            print(
                f"  BM25: "
                f"{page['in_bm25']}"
            )

            print(
                f"  Final results: "
                f"{page['in_final_results']}"
            )

            print(
                f"  Lost during fusion: "
                f"{page['lost_during_fusion']}"
            )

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
            f"\nPrecision@{TOP_K}: "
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
            f"Citation match: "
            f"{citations['citation_match']}"
        )

        print(
            f"Citation coverage: "
            f"{citations['citation_coverage']:.3f}"
        )

        print(f"Answer: {answer}")

        if error:
            print(f"Error: {error}")

    # ---------------- EXPORT CSV ----------------

    csv_path = OUTPUT_DIR / "hybrid_results.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    # ---------------- EXPORT DIAGNOSTICS ----------------

    diagnostics_path = (
        OUTPUT_DIR / "hybrid_diagnostics.json"
    )

    with diagnostics_path.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            diagnostic_results,
            file,
            indent=4,
            ensure_ascii=False
        )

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

    # ---------------- DIAGNOSTIC SUMMARY ----------------

    candidate_failure_questions = []
    fusion_failure_questions = []

    for diagnostic in diagnostic_results:

        if diagnostic.get("missing_from_candidates"):
            candidate_failure_questions.append(
                diagnostic["id"]
            )

        if diagnostic.get("lost_during_fusion"):
            fusion_failure_questions.append(
                diagnostic["id"]
            )

    summary = {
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

        "bm25_index_build_seconds": round(
            index_time, 3
        ),

        "questions_with_candidate_failures":
            candidate_failure_questions,

        "questions_with_fusion_failures":
            fusion_failure_questions
    }

    # ---------------- SAVE SUMMARY ----------------

    summary_path = OUTPUT_DIR / "summary.json"

    with summary_path.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=2
        )

    print("\n========== HYBRID EVALUATION SUMMARY ==========")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print(f"\nDetailed results: {csv_path}")
    print(f"Summary report: {summary_path}")
    print(f"Diagnostic report: {diagnostics_path}")


if __name__ == "__main__":
    main()