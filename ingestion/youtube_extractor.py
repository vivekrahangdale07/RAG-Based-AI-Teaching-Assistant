
import shutil
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from youtube_transcript_api import YouTubeTranscriptApi

from ingestion.text_extractor import text_to_document
from ingestion.youtube_audio_downloader import download_youtube_audio
from ingestion.audio_extractor import audio_to_text


def extract_video_id(url):

    parsed_url = urlparse(url)

    if parsed_url.hostname in ["youtu.be", "www.youtu.be"]:
        return parsed_url.path.lstrip("/")

    if parsed_url.hostname in [
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com"
    ]:

        if parsed_url.path == "/watch":
            return parse_qs(parsed_url.query).get("v", [None])[0]

        if parsed_url.path.startswith(("/embed/", "/shorts/")):
            return parsed_url.path.split("/")[2]

    raise ValueError("Invalid YouTube URL")


def _extract_with_transcript_api(video_id, url, language):

    api = YouTubeTranscriptApi()
    transcript_list = api.list(video_id)

    try:
        transcript = transcript_list.find_transcript([language])
    except Exception:
        transcript = transcript_list.find_transcript(["en"])

    fetched_transcript = transcript.fetch()

    segments = []

    for snippet in fetched_transcript.snippets:
        segments.append({
            "text": snippet.text,
            "start": snippet.start,
            "duration": snippet.duration,
            "end": snippet.start + snippet.duration
        })

    full_text = " ".join(
        segment["text"] for segment in segments
    ).strip()

    if not full_text:
        raise ValueError("No transcript text found")

    return text_to_document(
        user_text=full_text,
        source=url,
        doc_type="youtube",
        metadata={
            "video_id": video_id,
            "transcript_language": transcript.language_code,
            "transcript_segments": segments
        }
    )


def _extract_with_whisper(video_id, url, language):

    audio_path = None

    try:
        audio_path = download_youtube_audio(url)

        document = audio_to_text(
            audio_path,
            language=language,
            translate=False
        )

        document["source"] = url
        document["type"] = "youtube"

        metadata = document.setdefault("metadata", {})

        metadata["video_id"] = video_id
        metadata["transcript_language"] = metadata.get(
            "original_language", language
        )

        return document

    finally:
        if audio_path:
            shutil.rmtree(
                Path(audio_path).parent,
                ignore_errors=True
            )


def youtube_to_text(url, language="hi"):

    video_id = extract_video_id(url)

    if not video_id:
        raise ValueError("YouTube video ID not found")

    try:
        return _extract_with_transcript_api(
            video_id, url, language
        )

    except Exception as transcript_error:

        print(
            "YouTube Transcript API failed. "
            "Trying Whisper fallback..."
        )
        print("Reason:", transcript_error)

        return _extract_with_whisper(
            video_id, url, language
        )
