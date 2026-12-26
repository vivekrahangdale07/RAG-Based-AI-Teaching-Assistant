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

    relevancy_scores = []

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
        time.sleep(5)

        try:
            evaluation = pipeline.generator.evaluate_answer_relevancy(
                question=item["question"],
                generated_answer=answer
            )
        except Exception:
            time.sleep(3)
            evaluation = pipeline.generator.evaluate_answer_relevancy(
                question=item["question"],
                generated_answer=answer
            )
        time.sleep(5)

        score = evaluation["relevancy_score"]
        relevancy_scores.append(score)

        print("\nRELEVANCY EVALUATION:")
        print("Score:", score)
        print("Verdict:", evaluation["verdict"])
        print("Reason:", evaluation["reason"])

        print("\nGENERATED ANSWER:")
        print(answer)

        print("\n" + "=" * 60)

    print("\nRELEVANCY SUMMARY")
    print("=" * 60)

    average_score = (
        sum(relevancy_scores) / len(relevancy_scores)
        if relevancy_scores else 0
    )

    print("Total evaluated:", len(relevancy_scores))
    print("Average relevancy:", round(average_score, 3))

    print("\nIndividual scores:")
    for index, score in enumerate(relevancy_scores, start=1):
        print(f"Q{index}: {score}")


if __name__ == "__main__":
    main()