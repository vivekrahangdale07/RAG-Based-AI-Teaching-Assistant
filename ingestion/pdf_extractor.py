
import pymupdf
from pathlib import Path

from ingestion.text_extractor import text_to_document


def pdf_to_text(pdf_path):
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    document = pymupdf.open(pdf_path)

    try:
        pages_text = []

        for page_number, page in enumerate(document, start=1):
            text = page.get_text().strip()

            if text:
                pages_text.append(
                    f"[Page {page_number}]\n{text}"
                )

        if not pages_text:
            raise ValueError("No extractable text found in PDF")

        full_text = "\n\n".join(pages_text)

        return text_to_document(
            user_text=full_text,
            source=pdf_path.name,
            doc_type="pdf",
            metadata={
                "page_count": len(document),
                "pages_with_text": len(pages_text)
            }
        )

    finally:
        document.close()
