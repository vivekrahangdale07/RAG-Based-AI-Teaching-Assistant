
from rag.retrieval import Retriever


def main():
    retriever = Retriever()
    retriever.load_index("vector_data")

    queries = [
        "What is Machine Learning?",
        "What is bias variance trade off?",
        "Python programming"
    ]

    for query in queries:
        print("\n" + "=" * 70)
        print("QUERY:", query)
        print("=" * 70)

        results = retriever.search_keyword(query, top_k=5)

        for index, result in enumerate(results, start=1):
            chunk = result["chunk"]

            print(f"\nRank: {index}")
            print("Score:", round(result["score"], 4))
            print("Source:", chunk.get("source"))
            print("Text:", chunk.get("text", "")[:350])


if __name__ == "__main__":
    main()
