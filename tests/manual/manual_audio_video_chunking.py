
from ingestion.audio_extractor import audio_to_text
from ingestion.video_extractor import video_to_text

from rag.chunking import chunk_document


def test_audio():

    document = audio_to_text("uploads/mll.mp3")
    chunks = chunk_document(document)

    print("\nAUDIO CHUNKS")

    for chunk in chunks:
        print(chunk["text"][:100])
        print(chunk["metadata"])


def test_video():

    document = video_to_text("uploads/ml.mp4")
    chunks = chunk_document(document)

    print("\nVIDEO CHUNKS")

    for chunk in chunks:
        print(chunk["text"][:100])
        print(chunk["metadata"])


if __name__ == "__main__":
    test_audio()
    test_video()
