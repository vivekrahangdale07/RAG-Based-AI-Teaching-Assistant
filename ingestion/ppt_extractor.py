
from pptx import Presentation
from pathlib import Path

from ingestion.text_extractor import text_to_document


def ppt_to_text(ppt_path):
    ppt_path = Path(ppt_path)

    if not ppt_path.exists():
        raise FileNotFoundError(f"PPT not found: {ppt_path}")

    presentation = Presentation(str(ppt_path))

    slides_text = []

    for slide_number, slide in enumerate(presentation.slides, start=1):
        slide_content = []

        for shape in slide.shapes:

            if shape.has_text_frame:
                text = shape.text.strip()

                if text:
                    slide_content.append(text)

            if shape.has_table:
                for row in shape.table.rows:
                    row_text = [
                        cell.text.strip()
                        for cell in row.cells
                    ]

                    slide_content.append(" | ".join(row_text))

        if slide_content:
            slides_text.append(
                f"[Slide {slide_number}]\n"
                + "\n".join(slide_content)
            )

    if not slides_text:
        raise ValueError("No extractable text found in PPT")

    full_text = "\n\n".join(slides_text)

    return text_to_document(
        user_text=full_text,
        source=ppt_path.name,
        doc_type="pptx",
        metadata={
            "total_slides": len(presentation.slides),
            "slides_with_text": len(slides_text)
        }
    )
