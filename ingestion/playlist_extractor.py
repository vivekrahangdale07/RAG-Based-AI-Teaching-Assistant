
import yt_dlp

from ingestion.youtube_extractor import youtube_to_text


def extract_playlist_info(playlist_url):

    ydl_options = {
        "extract_flat": True,
        "quiet": True,
        "ignoreerrors": True
    }

    with yt_dlp.YoutubeDL(ydl_options) as ydl:
        playlist_info = ydl.extract_info(
            playlist_url,
            download=False
        )

    if not playlist_info:
        raise ValueError("Could not extract playlist information")

    if playlist_info.get("_type") != "playlist":
        raise ValueError("Provided URL is not a YouTube playlist")

    videos = []

    for entry in playlist_info.get("entries", []):

        if not entry:
            continue

        video_id = entry.get("id")

        if not video_id:
            continue

        videos.append({
            "video_id": video_id,
            "title": entry.get("title") or "Unknown title",
            "url": f"https://www.youtube.com/watch?v={video_id}"
        })

    if not videos:
        raise ValueError("No videos found in playlist")

    return {
        "playlist_title": playlist_info.get("title"),
        "playlist_id": playlist_info.get("id"),
        "total_videos": len(videos),
        "videos": videos
    }



def extract_playlist_transcripts(playlist_url, max_videos=None):

    playlist = extract_playlist_info(playlist_url)

    if max_videos is not None:
        if not isinstance(max_videos, int) or max_videos <= 0:
            raise ValueError("max_videos must be a positive integer")

    videos_to_process = (
        playlist["videos"]
        if max_videos is None
        else playlist["videos"][:max_videos]
    )

    documents = []
    failed_videos = []

    for index, video in enumerate(videos_to_process, start=1):

        print(
            f"\nProcessing {index}/{len(videos_to_process)}: "
            f"{video['title']}"
        )

        try:
            document = youtube_to_text(video["url"])

            metadata = document.setdefault("metadata", {})

            metadata.update({
                "video_title": video["title"],
                "video_id": video["video_id"],
                "playlist_id": playlist["playlist_id"],
                "playlist_title": playlist["playlist_title"]
            })

            documents.append(document)

            print("Transcript extracted successfully!")

        except Exception as e:

            failed_videos.append({
                "title": video["title"],
                "video_id": video["video_id"],
                "error": str(e)
            })

            print("Transcript extraction failed:", e)

    return {
        "playlist": playlist,
        "documents": documents,
        "failed_videos": failed_videos
    }
