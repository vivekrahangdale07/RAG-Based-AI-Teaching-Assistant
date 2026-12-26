
import json
from collections import Counter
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

    faithfulness_results = []

    for item in dataset:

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
        time.sleep(5)

        evaluation = pipeline.generator.evaluate_answer_faithfulness(
            item["question"],
            answer,
            retrieved_chunks
        )
        time.sleep(5)

        faithfulness_results.append(evaluation["verdict"])

        print("\nFAITHFULNESS EVALUATION:")
        print("Verdict:", evaluation["verdict"])
        print("Supported claims:", evaluation["supported_claims"])
        print("Unsupported claims:", evaluation["unsupported_claims"])
        print("Reason:", evaluation["reason"])

        print("\nEXPECTED ANSWER:")
        print(item["expected_answer"])

        print("\nGENERATED ANSWER:")
        print(answer)

        print("\nRETRIEVED CONTEXT:")
        for result in retrieved_chunks:
            print("-", result["chunk"]["text"][:300])

            # if item["id"] == 1:
            #     print("\nQ1 RETRIEVED CHUNKS:")
            #     for i, result in enumerate(retrieved_chunks):
            #         print(f"\nCHUNK {i + 1}:")
            #         print(result["chunk"]["text"])

        print("\n" + "=" * 60)

    print("\nFAITHFULNESS SUMMARY")
    print("=" * 60)

    summary = Counter(faithfulness_results)

    for verdict, count in summary.items():
        print(f"{verdict}: {count}")

    print("Total evaluated:", len(faithfulness_results))


if __name__ == "__main__":
    main()
