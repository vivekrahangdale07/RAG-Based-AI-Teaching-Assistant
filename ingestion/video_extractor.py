
import subprocess
import tempfile
import os
from pathlib import Path

from ingestion.speech_model import get_speech_model
from ingestion.text_extractor import text_to_document


def extract_audio(video_path):
    video_path = Path(video_path)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    temp_file = tempfile.NamedTemporaryFile(
        suffix=".wav",
        delete=False
    )

    audio_path = temp_file.name
    temp_file.close()

    try:
        command = [
            "ffmpeg",
            "-i", str(video_path),
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            "-ac", "1",
            "-y", audio_path
        ]

        subprocess.run(
            command,
            check=True,
            capture_output=True
        )

        return audio_path

    except Exception:
        if os.path.exists(audio_path):
            os.remove(audio_path)
        raise



def video_to_text(video_path):
    video_path = Path(video_path)
    audio_path = extract_audio(video_path)

    try:
        model = get_speech_model()
        result = model.transcribe(
            str(audio_path),
            language="hi",
            task="transcribe",
            fp16=False,
            temperature=0
        )

        print("Detected language:", result["language"])

        segments = []

        for segment in result["segments"]:
            segments.append({
                "text": segment["text"].strip(),
                "start": segment["start"],
                "end": segment["end"],
                "duration": segment["end"] - segment["start"]
            })

        return text_to_document(
            user_text=result["text"].strip(),
            source=video_path.name,
            doc_type="video",
            metadata={
                "original_language": result["language"],
                "transcript_segments": segments
            }
        )

    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)

