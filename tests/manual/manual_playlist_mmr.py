
from rag.retrieval import Retriever

# Load existing playlist index
retriever = Retriever()
retriever.load_index("test_playlist_data")

print("\nPlaylist index loaded successfully!")

query = "I want to learn statistics from scratch. Which video explains the complete roadmap and topics in learning order?"

# ---------------------------------
# NORMAL SIMILARITY SEARCH
# ---------------------------------

similarity_results = retriever.search(
    query,
    top_k=10
)

print("\nNORMAL SIMILARITY SEARCH RESULTS:")

for i, result in enumerate(similarity_results, start=1):

    chunk = result["chunk"]
    metadata = chunk.get("metadata", {})

    print(f"\nRESULT {i}")
    print("Video:", metadata.get("video_title"))
    print("Video ID:", metadata.get("video_id"))
    print("Playlist:", metadata.get("playlist_title"))
    print("Score:", result["score"])
    print("Content:", chunk["text"][:200])


# ---------------------------------
# MMR SEARCH
# ---------------------------------

results = retriever.search_mmr(
    query,
    top_k=5,
    lambda_param=0.7,
    min_score=0.20
)

print("\nMMR RETRIEVED RESULTS:")

for index, result in enumerate(results, start=1):

    chunk = result["chunk"]
    metadata = chunk.get("metadata", {})

    print(f"\nRESULT {index}")
    print("Video:", metadata.get("video_title"))
    print("Video ID:", metadata.get("video_id"))
    print("Playlist Title:", metadata.get("playlist_title"))
    print("Similarity Score:", result["score"])
    print("Start Time:", metadata.get("start_time"))
    print("End Time:", metadata.get("end_time"))
    print("Content:", chunk["text"][:300])


# ---------------------------------
# RELEVANCE CHECK
# ---------------------------------

print("\nRELEVANCE CHECK:")

for result in results:

    score = result["score"]

    if score < 0.20:
        print("LOW RELEVANCE:", score)
    else:
        print("ACCEPTABLE RELEVANCE:", score)
