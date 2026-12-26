
import json
from pathlib import Path

from rag.pipeline import RAGPipeline


def normalize_source(source):
    return Path(str(source).replace("\\", "/")).name.casefold()


def evaluate_method(pipeline, dataset, method_name):
    retriever = pipeline.retriever

    methods = {
        "SEMANTIC": lambda q: retriever.search(q, top_k=2),

        "BM25": lambda q: retriever.search_keyword(q, top_k=2),

        "HYBRID": lambda q: retriever.search_hybrid(
            q,
            top_k=5,
            semantic_weight=1.0,
            keyword_weight=1.0
        )
    }

    search = methods[method_name]

    total = 0
    hits = 0
    reciprocal_rank_sum = 0.0

    print(f"\n{'=' * 65}")
    print(f"METHOD: {method_name}")
    print("=" * 65)

    for item in dataset:
        expected = {
            normalize_source(source)
            for source in item["expected_sources"]
        }

        if not expected:
            continue

        total += 1
        results = search(item["question"])

        retrieved = [
            normalize_source(result["chunk"].get("source", ""))
            for result in results
        ]

        matching_ranks = [
            rank
            for rank, source in enumerate(retrieved, start=1)
            if source in expected
        ]

        if matching_ranks:
            hits += 1
            reciprocal_rank_sum += 1 / matching_ranks[0]

        print(
            f"Q{item['id']} | "
            f"{'PASS' if matching_ranks else 'FAIL'} | "
            f"First matching rank: "
            f"{matching_ranks[0] if matching_ranks else 'Not found'}"
        )

    accuracy = hits / total if total else 0
    mrr = reciprocal_rank_sum / total if total else 0

    print(f"\nHit@5: {hits}/{total} ({accuracy * 100:.2f}%)")
    print(f"MRR: {mrr:.4f}")

    return {
        "method": method_name,
        "hit_rate": accuracy * 100,
        "mrr": mrr
    }


def main():
    with open(
        "tests/evaluation_dataset.json",
        encoding="utf-8"
    ) as file:
        dataset = json.load(file)

    pipeline = RAGPipeline()
    pipeline.load("vector_data_eval")

    results = []

    for method in ["SEMANTIC", "BM25", "HYBRID"]:
        result = evaluate_method(pipeline, dataset, method)
        results.append(result)

    print("\n" + "=" * 65)
    print("FINAL RETRIEVAL COMPARISON")
    print("=" * 65)

    print(f"{'Method':<15} {'Hit@5':<15} {'MRR':<10}")

    for result in results:
        print(
            f"{result['method']:<15} "
            f"{result['hit_rate']:<15.2f} "
            f"{result['mrr']:.4f}"
        )


if __name__ == "__main__":
    main()
