
from pathlib import Path
from ingestion.speech_model import get_speech_model
from ingestion.text_extractor import text_to_document



def audio_to_text(audio_path, language="hi", translate=True):

    audio_path = Path(audio_path)

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio not found: {audio_path}")

    model = get_speech_model()

    original = model.transcribe(
        str(audio_path),
        language=language,
        task="transcribe",
        fp16=False
    )

    translated_text = None

    if translate and language != "en":
        translated = model.transcribe(
            str(audio_path),
            language=language,
            task="translate",
            fp16=False
        )
        translated_text = translated["text"].strip()

    segments = []

    for segment in original["segments"]:
        segments.append({
            "text": segment["text"].strip(),
            "start": segment["start"],
            "end": segment["end"],
            "duration": segment["end"] - segment["start"]
        })

    return text_to_document(
        user_text=original["text"].strip(),
        source=audio_path.name,
        doc_type="audio",
        metadata={
            "original_language": original["language"],
            "translated_text": translated_text,
            "transcript_segments": segments
        }
    )

