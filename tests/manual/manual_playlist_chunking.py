
from ingestion.playlist_extractor import extract_playlist_transcripts
from rag.chunking import chunk_document


playlist_url = input("Enter YouTube Playlist URL: ")

result = extract_playlist_transcripts(
    playlist_url,
    max_videos=2
)

for document in result["documents"]:

    chunks = chunk_document(
        document,
        chunk_size=300,
        overlap=50
    )

    print("\nVIDEO:", document["metadata"]["video_title"])
    print("TOTAL CHUNKS:", len(chunks))

    if chunks:
        first_chunk = chunks[0]

        print("\nFIRST CHUNK METADATA:")

        metadata = first_chunk["metadata"]

        for key in [
            "video_id",
            "video_title",
            "playlist_id",
            "playlist_title",
            "transcript_language",
            "start_time",
            "end_time"
        ]:
            print(f"{key}: {metadata.get(key)}")

        print("\nCHUNK CONTENT PREVIEW:")

        for i, chunk in enumerate(chunks):
            text = chunk["text"].lower()

            if any(word in text for word in [
                "roadmap",
                "curriculum",
                "statistics",
                "road map",
                "स्टैटिसटिक्स",
                "रोड मैप"
            ]):
                metadata = chunk["metadata"]

                print(f"\nCHUNK {i + 1}")
                print("Start:", metadata.get("start_time"))
                print("End:", metadata.get("end_time"))
                print("Content:", chunk["text"][:500])