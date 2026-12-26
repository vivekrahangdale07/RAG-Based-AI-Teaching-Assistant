
import sys
sys.path.insert(0, ".")
from rag.pipeline import RAGPipeline

def main():

    pipeline = RAGPipeline()
    pipeline.load("vector_data_eval")

    query = "What is Machine Learning?"

    retrieved_chunks = pipeline.retriever.search(
        query,
        top_k=5
    )

    fake_answer = """
    Machine learning is a subset of Artificial Intelligence.
    Machine learning is the field of study that gives computers
    the ability to learn without being explicitly programmed.
    Machine learning was invented by Albert Einstein in 1920.
    NASA first used machine learning in 1950.
    """
   

    evaluation = pipeline.generator.evaluate_answer_faithfulness(
        query,
        fake_answer,
        retrieved_chunks
    )

    print("\nNEGATIVE FAITHFULNESS TEST")
    print("Verdict:", evaluation["verdict"])
    print("Supported:", evaluation["supported_claims"])
    print("Unsupported:", evaluation["unsupported_claims"])
    print("Reason:", evaluation["reason"])
    print("\nRETRIEVED CONTEXT:")
    for i, result in enumerate(retrieved_chunks, 1):
         print(f"\nCHUNK {i}:")
         print(result["chunk"]["text"])


if __name__ == "__main__":
    main()
