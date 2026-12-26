import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


from rag.retrieval import Retriever
from rag.embeddings import generate_embeddings

retriever = Retriever()
retriever.load_index("test_playlist_data")

queries = [
    "Which video teaches measures of central tendency?",
    "Explain mean median and mode",
    "What are the measures of central tendency?",
]

for query in queries:
    print("\n" + "=" * 90)
    print("QUERY:", query)
    print("=" * 90)

    query_embedding = generate_embeddings([
        {"text": query}
    ])[0]

    results = retriever.store.search(
        query_embedding,
        top_k=len(retriever.store.chunks)
    )

    video_results = []

    for global_rank, result in enumerate(results, start=1):
        chunk = result["chunk"]
        metadata = chunk.get("metadata", {})
        title = metadata.get("video_title", "")

        if "Descriptive Statistics" in title:
            video_results.append((global_rank, result))

    print("Matching video chunks:", len(video_results))

    for video_rank, (global_rank, result) in enumerate(
        video_results[:15], start=1
    ):
        chunk = result["chunk"]
        metadata = chunk.get("metadata", {})

        print("\n" + "-" * 70)
        print("Video rank:", video_rank)
        print("Global rank:", global_rank)
        print("Score:", round(result["score"], 4))
        print("Start:", metadata.get("start_time"))
        print("End:", metadata.get("end_time"))
        print("Text:", chunk["text"][:600])
