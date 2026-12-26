
from ingestion.pdf_extractor import pdf_to_text
from ingestion.ppt_extractor import ppt_to_text
from ingestion.youtube_extractor import youtube_to_text

from rag.chunking import chunk_document


def test_pdf():
    document = pdf_to_text("uploads/ML.pdf")
    chunks = chunk_document(document)

    print("\nPDF CHUNKS")

    for chunk in chunks:
        print(chunk["text"][:80])
        print(chunk["metadata"].get("page_numbers"))


def test_ppt():
    document = ppt_to_text("uploads/ppt.pptx")
    chunks = chunk_document(document)

    print("\nPPT CHUNKS")

    for chunk in chunks:
        print(chunk["text"][:80])
        print(chunk["metadata"].get("slide_numbers"))


if __name__ == "__main__":
    test_pdf()
    test_ppt()
