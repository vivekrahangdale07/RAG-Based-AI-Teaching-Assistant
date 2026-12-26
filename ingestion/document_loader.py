from pathlib import Path

from ingestion.pdf_extractor import pdf_to_text
from ingestion.ppt_extractor import ppt_to_text
from ingestion.audio_extractor import audio_to_text
from ingestion.video_extractor import video_to_text
from ingestion.youtube_extractor import youtube_to_text
from ingestion.text_extractor import text_to_document


def load_document(file_path):
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    extension = file_path.suffix.lower()

    if extension == ".pdf":
        return pdf_to_text(file_path)

    elif extension == ".pptx":
        return ppt_to_text(file_path)

    elif extension in [".mp3", ".wav", ".m4a"]:
        return audio_to_text(file_path)

    elif extension in [".mp4", ".mkv", ".avi"]:
        return video_to_text(file_path)

    elif extension == ".txt":
        text = file_path.read_text(encoding="utf-8")
        return text_to_document(
            text,
            source=str(file_path),
            doc_type="text"
        )

    else:
        raise ValueError(f"Unsupported file format: {extension}")


def load_youtube(url):
    return youtube_to_text(url)