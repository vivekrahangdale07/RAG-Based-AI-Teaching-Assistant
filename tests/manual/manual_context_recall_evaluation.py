
import json
import sys
import time

sys.path.insert(0, ".")

from rag.pipeline import RAGPipeline


def main():

    with open(
        "tests/evaluation_dataset.json",
        encoding="utf-8"
    ) as file:
        dataset = json.load(file)

    pipeline = RAGPipeline()
    pipeline.load("vector_data_eval")

    recall_scores = []

    for item in dataset:
        if item["id"] not in [1, 9]:
            continue

        print("\n" + "=" * 70)
        print(f"Q{item['id']}: {item['question']}")

        retrieved_chunks = pipeline.retriever.search_hybrid(
            item["question"],
            top_k=5
        )
        if item["id"] in [1, 6, 8, 9, 11]:

            print("\nRETRIEVED CHUNKS:")

            for index, result in enumerate(retrieved_chunks, start=1):
            
                chunk = result["chunk"]

                print(f"\n--- CHUNK {index} ---")
                print("Source:", chunk.get("source"))
                print("Text:", chunk.get("text"))

        evaluation = pipeline.generator.evaluate_context_recall(
            question=item["question"],
            required_points=item["required_points"],
            retrieved_chunks=retrieved_chunks
        )  


        score = evaluation["context_recall"]
        recall_scores.append(score)

        print(f"\nCONTEXT RECALL: {score}")

        print("\nCovered points:")
        for point in evaluation["covered_points"]:
            print(f"  + {point}")

        print("\nMissing points:")
        for point in evaluation["missing_points"]:
            print(f"  - {point}")

        print("\nReason:", evaluation["reason"])

        time.sleep(5)

    average_score = (
        sum(recall_scores) / len(recall_scores)
        if recall_scores else 0
    )

    print("\n" + "=" * 60)
    print("CONTEXT RECALL SUMMARY")
    print("=" * 60)

    print("Total evaluated:", len(recall_scores))
    print("Average context recall:", round(average_score, 3))

    print("\nIndividual scores:")
    for index, score in enumerate(recall_scores, start=1):
        print(f"Q{index}: {score}")


if __name__ == "__main__":
    main()
