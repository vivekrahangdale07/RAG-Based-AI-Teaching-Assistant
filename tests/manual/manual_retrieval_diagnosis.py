
from rag.pipeline import RAGPipeline


def print_results(title, results):
    print(f"\n{'=' * 25} {title} {'=' * 25}")

    for i, result in enumerate(results, start=1):
        chunk = result["chunk"]
        metadata = chunk.get("metadata", {})

        print(f"\nRank: {i}")
        print("Score:", round(result["score"], 4))
        print("Source:", chunk.get("source"))
        print("Video:", metadata.get("video_title"))
        print("Video ID:", metadata.get("video_id"))
        print("Chunk ID:", chunk.get("chunk_id"))
        print("Text:", chunk.get("text", ""))


def main():
    pipeline = RAGPipeline()
    pipeline.load("vector_data")

    query = "What is Python programming?"

    # Step 1: Raw hybrid retrieval
    raw_results = pipeline.retriever.search_hybrid(
        query,
        top_k=3
    )

    print_results("RAW RETRIEVAL", raw_results)

    # Step 2: Context expansion
    expanded_results = pipeline._expand_context(raw_results)
    # Compare answer using raw retrieval only
    raw_answer = pipeline.generator.generate_answer(
    query,
    raw_results
)

    print("\n========== ANSWER WITHOUT EXPANSION ==========")
    print(raw_answer)


    # Compare answer using expanded context
    expanded_answer = pipeline.generator.generate_answer(
    query,
    expanded_results
)

    print("\n========== ANSWER WITH EXPANSION ==========")
    print(expanded_answer)

    print_results("AFTER CONTEXT EXPANSION", expanded_results)

    print("\nRaw chunks:", len(raw_results))
    print("Expanded chunks:", len(expanded_results))


if __name__ == "__main__":
    main()
