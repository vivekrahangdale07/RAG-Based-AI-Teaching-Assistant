
from pathlib import Path


def text_to_document(
    user_text,
    source="manual_input",
    doc_type="text",
    metadata=None
):
    if not isinstance(user_text, str):
        raise TypeError("Text must be a string")

    if not user_text.strip():
        raise ValueError("Text cannot be empty")

    document = {
        "text": user_text.strip(),
        "source": str(source),
        "type": doc_type,
        "metadata": metadata or {}
    }

    return document
