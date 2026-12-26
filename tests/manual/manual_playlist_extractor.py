
from youtube_transcript_api._errors import RequestBlocked

import json
import time
from pathlib import Path

from ingestion.playlist_extractor import extract_playlist_info
from ingestion.youtube_extractor import youtube_to_text
from rag.chunking import chunk_document
from rag.retrieval import Retriever


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_DIR = PROJECT_ROOT / "playlist_checkpoint"
DOCUMENTS_FILE = CHECKPOINT_DIR / "documents.json"
FAILED_FILE = CHECKPOINT_DIR / "failed_videos.json"
PLAYLIST_FILE = CHECKPOINT_DIR / "playlist.json"

INDEX_DIR = PROJECT_ROOT / "test_playlist_data_full"


def load_json(path, default):
    if path.exists():
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    return default


def save_json(path, data):
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=4)

def extract_document(video):
    return youtube_to_text(video["url"])

def main():

    playlist_url = input("Enter YouTube Playlist URL: ").strip()

    try:
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

        # Step 1: Load playlist information
        playlist = load_json(PLAYLIST_FILE, None)

        if playlist is not None:

            if (
                playlist_url != playlist["videos"][0]["url"]
                and playlist_url != (
                    f"https://www.youtube.com/playlist?list="
                    f"{playlist['playlist_id']}"
                )
            ):
                raise ValueError(
                    "A different playlist checkpoint already exists. "
                    "Complete or clear the existing checkpoint first."
                )

            print("\nResuming saved playlist:", playlist["playlist_title"])

        else:
            playlist = extract_playlist_info(playlist_url)
            save_json(PLAYLIST_FILE, playlist)

        # Step 2: Load previously extracted transcripts
        documents = load_json(DOCUMENTS_FILE, [])
        failed_videos = load_json(FAILED_FILE, [])

        completed_ids = {
            document["metadata"]["video_id"]
            for document in documents
        }

        print("\nPLAYLIST:", playlist["playlist_title"])
        print("TOTAL VIDEOS:", playlist["total_videos"])
        print("ALREADY EXTRACTED:", len(completed_ids))

        pending_count = playlist["total_videos"] - len(completed_ids)
        print("PENDING VIDEOS:", pending_count)

        # Step 3: Extract only pending videos
        for index, video in enumerate(playlist["videos"], start=1):

            video_id = video["video_id"]

            if video_id in completed_ids:
                print(f"\nSkipping already extracted: {video['title']}")
                continue

            print(
                f"\nProcessing {index}/{len(playlist['videos'])}: "
                f"{video['title']}"
            )

            try:
                document = extract_document(video)

                document["metadata"]["video_title"] = video["title"]
                document["metadata"]["video_id"] = video_id
                document["metadata"]["playlist_id"] = playlist["playlist_id"]
                document["metadata"]["playlist_title"] = playlist["playlist_title"]

                documents.append(document)
                completed_ids.add(video_id)

                save_json(DOCUMENTS_FILE, documents)

                failed_videos = [
                    item for item in failed_videos
                    if item["video_id"] != video_id
                ]

                save_json(FAILED_FILE, failed_videos)

                print("Transcript saved successfully!")

            except RequestBlocked as error:

                print("\nYouTube has blocked transcript requests.")
                print("Stopping extraction to avoid further requests.")

                failed_videos = [
                    item for item in failed_videos
                    if item["video_id"] != video_id
                ]

                failed_videos.append({
                    "title": video["title"],
                    "video_id": video_id,
                    "error": str(error)
                })

                save_json(FAILED_FILE, failed_videos)

                break

            except Exception as error:

                print("Transcript extraction failed:", error)

                failed_videos = [
                    item for item in failed_videos
                    if item["video_id"] != video_id
                ]

                failed_videos.append({
                    "title": video["title"],
                    "video_id": video_id,
                    "error": str(error)
                })

                save_json(FAILED_FILE, failed_videos)

            time.sleep(10)

        # Step 4: Extraction summary
        print("\n" + "=" * 60)
        print("EXTRACTION SUMMARY")
        print("=" * 60)

        print("Successful transcripts:", len(documents))
        print("Failed videos:", len(failed_videos))

        if not documents:
            print("\nNo transcripts available. Indexing stopped.")
            return

        # Step 5: Chunk all saved documents
        all_chunks = []

        for document in documents:

            chunks = chunk_document(
                document,
                chunk_size=300,
                overlap=50
            )

            all_chunks.extend(chunks)

        print("\nTotal chunks generated:", len(all_chunks))

        # Step 6: Incremental playlist indexing
        retriever = Retriever()

        if (
            (INDEX_DIR / "embeddings.npy").exists()
            and (INDEX_DIR / "chunks.json").exists()
        ):
            print("\nLoading existing playlist index...")
            retriever.load_index(str(INDEX_DIR))

            existing_video_ids = {
                chunk.get("metadata", {}).get("video_id")
                for chunk in retriever.store.chunks
            }

            new_chunks = [
                chunk for chunk in all_chunks
                if chunk.get("metadata", {}).get("video_id")
                not in existing_video_ids
            ]

        else:
            new_chunks = all_chunks

        if new_chunks:
            retriever.index_documents(new_chunks)
            retriever.save_index(str(INDEX_DIR))
            print("New chunks indexed:", len(new_chunks))

        else:
            print("No new videos to index.")

        print("Total indexed chunks:", len(retriever.store.chunks))

    except Exception as error:
        print("\nError:", error)


if __name__ == "__main__":
    main()
