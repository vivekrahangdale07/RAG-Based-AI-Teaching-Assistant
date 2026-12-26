
import sys
from pathlib import Path
from collections import Counter

# ==========================================
# 1. PROJECT PATH
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rag.retrieval import Retriever


INDEX_PATH = PROJECT_ROOT / "test_playlist_data"


# ==========================================
# 2. STUDENT QUERIES
# ==========================================

QUERIES = [
   "What is variance, and why do we square deviations from the mean?"
]


# ==========================================
# 3. LOAD PLAYLIST INDEX
# ==========================================

def load_retriever():

    print("\n" + "=" * 90)
    print("PLAYLIST INDEX LOADING DEBUG")
    print("=" * 90)

    print("Project root:", PROJECT_ROOT)
    print("Index path:", INDEX_PATH)
    print("Index exists:", INDEX_PATH.exists())

    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            f"Playlist index directory not found: {INDEX_PATH}"
        )

    retriever = Retriever()
    retriever.load_index(str(INDEX_PATH))

    print("\nPlaylist index loaded successfully!")

    return retriever


# ==========================================
# 4. INDEX STATISTICS
# ==========================================

def debug_index(retriever):

    print("\n" + "=" * 90)
    print("INDEX STATISTICS")
    print("=" * 90)

    chunks = retriever.store.chunks

    print("Total indexed chunks:", len(chunks))

    videos = {}

    for chunk in chunks:

        metadata = chunk.get("metadata", {})
        video_id = metadata.get("video_id")

        if not video_id:
            continue

        if video_id not in videos:
            videos[video_id] = {
                "title": metadata.get("video_title"),
                "chunks": 0
            }

        videos[video_id]["chunks"] += 1

    print("Total indexed videos:", len(videos))

    print("\nVIDEO-WISE CHUNK COUNT")

    for index, (video_id, info) in enumerate(
        videos.items(),
        start=1
    ):

        print(f"\n{index}. {info['title']}")
        print("   Video ID:", video_id)
        print("   Total chunks:", info["chunks"])

    print("\n" + "=" * 90)


# ==========================================
# 5. DISPLAY VIDEO RESULTS
# ==========================================

def display_videos(videos, category):

    print(f"\n{'=' * 25} {category} {'=' * 25}")

    print("Total videos:", len(videos))

    if not videos:
        print("No videos found.")
        return

    for rank, video in enumerate(videos, start=1):

        print("\n" + "-" * 80)

        print(f"Rank: {rank}")
        print(f"Title: {video['video_title']}")
        print(f"Video ID: {video['video_id']}")
        print(f"Score: {video['score']:.4f}")
        print(f"Status: {video['status']}")
        print(f"Reason: {video['reason']}")
        print(f"URL: {video['video_url']}")
        print("\nVERIFIED TRANSCRIPT EVIDENCE")

        evidence = video.get("evidence", [])

        if not evidence:
            print("No verified evidence available.")

        for item in evidence:
            print(f"Chunk index: {item['chunk_index']}")
            print(f"Exact quote: {item['quote']}")

        print("\nMATCHING TRANSCRIPT CHUNKS")

        for index, result in enumerate(
            video["chunks"],
            start=1
        ):

            chunk = result["chunk"]
            metadata = chunk.get("metadata", {})

            print(f"\nChunk {index}")
            print(f"Score: {result['score']:.4f}")
            print(f"Start: {metadata.get('start_time')}")
            print(f"End: {metadata.get('end_time')}")
            print(f"Timestamp URL: {result.get('timestamp_url')}")
            print(f"Content: {chunk['text'][:500]}")

        print("-" * 80)


# ==========================================
# 6. RUN VIDEO SEARCH
# ==========================================

def run_video_search(retriever, query):

    print("\n\n" + "#" * 90)
    print("STUDENT QUERY:", query)
    print("#" * 90)

    # --------------------------------------
    # Search all indexed videos
    # --------------------------------------

    print("\nRunning search_videos()...")

    results = retriever.search_videos(
        query=query,
        top_k=10,
        chunks_per_video=20
    )

    # --------------------------------------
    # Raw search results
    # --------------------------------------

    relevant = results.get("relevant_videos", [])
    partially_relevant = results.get(
        "partially_relevant_videos",
        []
    )

    print("\n" + "=" * 90)
    print("RAW SEARCH RESULTS SUMMARY")
    print("=" * 90)

    print("RELEVANT VIDEOS:", len(relevant))
    print("PARTIALLY RELEVANT VIDEOS:", len(partially_relevant))

    display_videos(relevant, "RELEVANT VIDEOS")

    display_videos(
        partially_relevant,
        "PARTIALLY RELEVANT VIDEOS"
    )

    # --------------------------------------
    # Final recommendation
    # --------------------------------------

    print("\n" + "=" * 90)
    print("GENERATING FINAL RECOMMENDATION")
    print("=" * 90)

    final_result = retriever.get_playlist_recommendation(
        query=query,
        search_results=results
    )

    print("\nFINAL STUDENT RECOMMENDATION")
    print("=" * 90)

    print("Message:", final_result.get("message"))

    recommendations = final_result.get(
        "recommendations",
        []
    )

    print("Total recommendations:", len(recommendations))

    for index, video in enumerate(
        recommendations,
        start=1
    ):

        print(f"\n{index}. {video['video_title']}")
        print("Reason:", video["reason"])
        print("Video:", video["video_url"])

        print("\nTeaching timestamps:")

        for timestamp in video.get("timestamps", []):

            print(
                f"  {timestamp['start_time']} - "
                f"{timestamp['end_time']}"
            )

            print("  Link:", timestamp["timestamp_url"])

    print("\n" + "=" * 90)
    print("QUERY TEST COMPLETED")
    print("=" * 90)


# ==========================================
# 7. MAIN
# ==========================================

def main():

    try:

        retriever = load_retriever()

        # First verify index coverage
        debug_index(retriever)

        # Then execute queries
        for query in QUERIES:

            try:

                run_video_search(
                    retriever=retriever,
                    query=query
                )

            except Exception as error:

                print("\nERROR PROCESSING QUERY")
                print("Query:", query)
                print("Error:", repr(error))

    except Exception as error:

        print("\nFATAL ERROR")
        print(repr(error))

    print("\n" + "=" * 90)
    print("ALL VIDEO SEARCH TESTS COMPLETED")
    print("=" * 90)


if __name__ == "__main__":
    main()
