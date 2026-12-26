
from ingestion.playlist_extractor import extract_playlist_transcripts
from rag.pipeline import RAGPipeline


playlist_url = input("Enter YouTube Playlist URL: ")

# Step 1: Extract playlist transcripts
result = extract_playlist_transcripts(
    playlist_url,
    max_videos=2
)

documents = result["documents"]

if not documents:
    raise ValueError("No transcripts available for indexing")

# Step 2: Initialize RAG pipeline
pipeline = RAGPipeline()

total_chunks = 0

# Step 3: Index all playlist videos into one index
for document in documents:

    print("\nIndexing:", document["metadata"]["video_title"])

    chunks = pipeline.index_document(document)

    total_chunks += len(chunks)

# Step 4: Save playlist index separately
pipeline.save(directory="test_playlist_data")

print("\nPLAYLIST INDEXING COMPLETED")
print("Playlist:", result["playlist"]["playlist_title"])
print("Videos indexed:", len(documents))
print("Total chunks indexed:", total_chunks)
print("Index saved in: test_playlist_data")
