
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

    completeness_scores = []

    for item in dataset:

        print("\n" + "=" * 70)
        print(f"Q{item['id']}: {item['question']}")

        retrieved_chunks = pipeline.retriever.search_hybrid(
            item["question"],
            top_k=5
        )

        answer = pipeline.generator.generate_answer(
            item["question"],
            retrieved_chunks
        )
        # if item["id"] == 6:
        #     print("\nQ5 FULL RETRIEVED CONTEXT:")
        #     for i, result in enumerate(retrieved_chunks, start=1):
        #         print(f"\nCHUNK {i}:")
        #         print(result["chunk"]["text"])
        time.sleep(5)

        try:
            evaluation = pipeline.generator.evaluate_answer_completeness(
                question=item["question"],
                expected_answer=item["expected_answer"],
                generated_answer=answer
            )
        except ValueError:
            # Retry once if LLM returns inconsistent point counts
            evaluation = pipeline.generator.evaluate_answer_completeness(
                question=item["question"],
                expected_answer=item["expected_answer"],
                generated_answer=answer
            )
        time.sleep(5)

        score = evaluation["completeness_score"]
        completeness_scores.append(score)

        print("\nCOMPLETENESS EVALUATION:")
        print("Score:", score)
        print("Required points:", evaluation["required_points"])
        print("Covered points:", evaluation["covered_points"])
        print("Missing points:", evaluation["missing_points"])
        print("Reason:", evaluation["reason"])

        print("\nEXPECTED ANSWER:")
        print(item["expected_answer"])

        print("\nGENERATED ANSWER:")
        print(answer)

        print("\n" + "=" * 60)

    print("\nCOMPLETENESS SUMMARY")
    print("=" * 60)

    average_score = (
        sum(completeness_scores) / len(completeness_scores)
        if completeness_scores else 0
    )

    print("Total evaluated:", len(completeness_scores))
    print("Average completeness:", round(average_score, 3))

    print("\nIndividual scores:")
    for index, score in enumerate(completeness_scores, start=1):
        print(f"Q{index}: {score}")


if __name__ == "__main__":
    main()
