
import json

from rag.pipeline import RAGPipeline


def main():
    pipeline = RAGPipeline()
    pipeline.load("vector_data_eval")

    with open(
        "tests/evaluation_dataset.json",
        "r",
        encoding="utf-8"
    ) as file:
        dataset = json.load(file)

    unanswerable_questions = [
        item for item in dataset
        if item["type"] == "unanswerable"
    ]

    for item in unanswerable_questions:

        print("\n" + "=" * 70)
        print(f"Q{item['id']}: {item['question']}")

        retrieved_chunks = pipeline.retriever.search(
            item["question"],
            top_k=5
        )

        answer = pipeline.generator.generate_answer(
            item["question"],
            retrieved_chunks
        )

        print("\nEXPECTED ANSWER:")
        print(item["expected_answer"])

        print("\nGENERATED ANSWER:")
        print(answer)

        print("\nRETRIEVED CONTEXT:")
        for result in retrieved_chunks:
            print("-", result["chunk"]["text"][:300])


if __name__ == "__main__":
    main()
