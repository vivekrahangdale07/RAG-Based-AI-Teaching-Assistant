
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.document_loader import load_document
from rag.pipeline import RAGPipeline


def main():

    # Load actual study material
    document = load_document("uploads/ml.mp4")

    pipeline = RAGPipeline(
        chunk_size=100,
        overlap=20
    )

    print("\nIndexing lecture...")
    pipeline.index_document(document)

    # Topic evidence evaluation questions
    queries = [
        {
            "topic": "Machine Learning",
            "question": (
                "Does this lecture explain what machine learning is, "
                "or does it only mention it?"
            ),
            "expected_evidence": (
                "A definition of machine learning and an explanation "
                "of learning from data."
            ),
            "expected_status": "EXPLAINED"
        },
        {
            "topic": "Bias-Variance Trade-off",
            "question": (
                "Does this lecture explain the bias-variance trade-off, "
                "or does it only mention it?"
            ),
            "expected_evidence": (
                "An explanation of bias, variance, and their trade-off."
            ),
            "expected_status": "MENTIONED_ONLY_OR_NOT_FOUND"
        }
    ]

    # Run evaluation
    for index, test in enumerate(queries, start=1):

        print("\n" + "=" * 80)
        print(f"TEST CASE {index}: {test['topic']}")
        print("=" * 80)

        query = test["question"]

        print("\nQUESTION:", query)

        result = pipeline.ask(
            query,
            top_k=3
        )

        print("\nEXPECTED STATUS:")
        print(test["expected_status"])

        print("\nEXPECTED EVIDENCE:")
        print(test["expected_evidence"])

        print("\nGENERATED ANSWER:")
        print(result["answer"])

        print("\nSOURCE REFERENCES:")

        if not result["sources"]:
            print("No sources found.")

        for source in result["sources"]:

            print("\nSource:", source["source"])
            print("Type:", source["type"])
            print("Score:", round(source["score"], 4))
            print("Retrieved Text:", source.get("text"))

            if "start_time" in source:
                print(
                    "Timestamp:",
                    source["start_timestamp"],
                    "-",
                    source["end_timestamp"]
                )

    print("\n" + "=" * 80)
    print("TOPIC EVIDENCE VERIFICATION COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    main()
