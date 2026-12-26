
from rag.chunking import chunk_document


def test_pdf_page_metadata():
    document = {
        "text": "[Page 1]\nPython is a programming language.\n\n"
                "[Page 2]\nNumPy is used for numerical computing.",
        "source": "notes.pdf",
        "type": "pdf",
        "metadata": {"page_count": 2}
    }

    chunks = chunk_document(document, chunk_size=5, overlap=1)

    assert len(chunks) > 0
    assert all(chunk["source"] == "notes.pdf" for chunk in chunks)
    assert all("page_numbers" in chunk["metadata"] for chunk in chunks)


def test_ppt_slide_metadata():
    document = {
        "text": "[Slide 1]\nIntroduction to Python.\n\n"
                "[Slide 2]\nIntroduction to Machine Learning.",
        "source": "lecture.pptx",
        "type": "pptx",
        "metadata": {"total_slides": 2}
    }

    chunks = chunk_document(document, chunk_size=5, overlap=1)

    assert len(chunks) > 0
    assert all("slide_numbers" in chunk["metadata"] for chunk in chunks)


def test_youtube_timestamp_metadata():
    document = {
        "text": "Python is easy to learn NumPy handles numerical operations",
        "source": "youtube_url",
        "type": "youtube",
        "metadata": {
            "video_id": "test123",
            "transcript_segments": [
                {
                    "text": "Python is easy to learn",
                    "start": 0.0,
                    "duration": 5.0,
                    "end": 5.0
                },
                {
                    "text": "NumPy handles numerical operations",
                    "start": 5.0,
                    "duration": 6.0,
                    "end": 11.0
                }
            ]
        }
    }

    chunks = chunk_document(document, chunk_size=5, overlap=1)

    assert len(chunks) > 0
    assert all("start_time" in chunk["metadata"] for chunk in chunks)
    assert all("end_time" in chunk["metadata"] for chunk in chunks)
