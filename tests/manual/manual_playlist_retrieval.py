
from rag.retrieval import Retriever

# Load saved playlist index
retriever = Retriever()
retriever.load_index("test_playlist_data")

print("\nPlaylist index loaded successfully!")

# Ask a question
query = input("\nAsk a question about the playlist: ")

results = retriever.search(query, top_k=5)

print("\nRETRIEVED RESULTS:")

for index, result in enumerate(results, start=1):

    chunk = result["chunk"]
    metadata = chunk["metadata"]

    print(f"\nRESULT {index}")
    print("Video:", metadata.get("video_title"))
    print("Video ID:", metadata.get("video_id"))
    print("Similarity Score:", result["score"])
    print("Start Time:", metadata.get("start_time"))
    print("End Time:", metadata.get("end_time"))
    print("Content:", chunk["text"][:300])

print("\nSEARCHING SPECIFIC ROADMAP TERMS")

query = "statistics roadmap data science topics learning order"

results = retriever.search(query, top_k=10)

for index, result in enumerate(results, start=1):
    chunk = result["chunk"]
    metadata = chunk["metadata"]

    print(f"\nRESULT {index}")
    print("Video:", metadata.get("video_title"))
    print("Score:", result["score"])
    print("Content:", chunk["text"][:500])
