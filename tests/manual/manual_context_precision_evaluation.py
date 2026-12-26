import json
import sys
import time

sys.path.insert(0, ".")

from rag.pipeline import RAGPipeline


def evaluate_source_recall(expected_sources, retrieved_chunks):

    if not expected_sources:
        return None

    retrieved_sources = {
        result["chunk"]["source"]
        for result in retrieved_chunks
        if result.get("chunk", {}).get("source")
    }

    expected_sources = set(expected_sources)

    matched_sources = expected_sources & retrieved_sources

    recall = len(matched_sources) / len(expected_sources)

    return {
        "source_recall": round(recall, 3),
        "matched_sources": sorted(matched_sources),
        "missing_sources": sorted(expected_sources - retrieved_sources),
        "expected_count": len(expected_sources),
        "retrieved_count": len(matched_sources)
    }


def main():

    with open(
        "tests/evaluation_dataset.json",
        encoding="utf-8"
    ) as file:
        dataset = json.load(file)

    pipeline = RAGPipeline()
    pipeline.load("vector_data_eval")

    precision_scores = []

    for item in dataset:

        print("\n" + "=" * 70)
        print(f"Q{item['id']}: {item['question']}")

        retrieved_chunks = pipeline.retriever.search_hybrid(
            item["question"],
            top_k=5
        )
        if retrieved_chunks:
            print("\nSAMPLE RETRIEVED CHUNK:")
            print(json.dumps(
            retrieved_chunks[0],
            indent=2,
            ensure_ascii=False,
            default=str
        ))
        else:
            print("No chunks retrieved")

        break

        evaluation = pipeline.generator.evaluate_context_precision(
            question=item["question"],
            expected_answer=item["expected_answer"],
            retrieved_chunks=retrieved_chunks
        )
        time.sleep(5)

        score = evaluation["context_precision"]
        precision_scores.append(score)

        print(f"\nCONTEXT PRECISION: {score} ({evaluation['relevant_count']}/{evaluation['total_chunks']} relevant)")
        for idx, v in enumerate(evaluation["chunk_verdicts"], start=1):
            status = "RELEVANT" if v["relevant"] else "NOT RELEVANT"
            print(f"  Chunk {idx}: [{status}] {v['reason']}")

        print("\n" + "=" * 60)

    print("\nCONTEXT PRECISION SUMMARY")
    print("=" * 60)

    average_score = (
        sum(precision_scores) / len(precision_scores)
        if precision_scores else 0
    )

    print("Total evaluated:", len(precision_scores))
    print("Average context precision:", round(average_score, 3))

    print("\nIndividual scores:")
    for index, score in enumerate(precision_scores, start=1):
        print(f"Q{index}: {score}")


if __name__ == "__main__":
    main()