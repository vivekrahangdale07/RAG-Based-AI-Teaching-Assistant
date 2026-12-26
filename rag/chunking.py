
import re
import copy

def chunk_document(document, chunk_size=300, overlap=50):

    if not isinstance(document, dict):
        raise TypeError("Document must be a dictionary")

    text = document.get("text", "")

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Document text cannot be empty")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap")

    doc_type = document.get("type", "unknown")
    base_metadata = document.get("metadata", {})

    if not isinstance(base_metadata, dict):
        raise TypeError("Document metadata must be a dictionary")

    # Step 1: Prepare words with their source locations
    words = []

    if doc_type in ("pdf", "pptx"):

        marker = r"\[(Page|Slide)\s+(\d+)\]"

        matches = list(re.finditer(marker, text))

        if matches:
            for i, match in enumerate(matches):

                start = match.end()
                end = (
                    matches[i + 1].start()
                    if i + 1 < len(matches)
                    else len(text)
                )

                location_type = match.group(1).lower()
                location_number = int(match.group(2))

                section_text = text[start:end]

                for word in section_text.split():
                    words.append({
                        "word": word,
                        "location_type": location_type,
                        "location_number": location_number
                    })

        else:
            for word in text.split():
                words.append({
                    "word": word,
                    "location_type": None,
                    "location_number": None
                })

    elif doc_type in ("youtube", "video", "audio"):

        segments = base_metadata.get("transcript_segments", [])

        if segments:

            for segment_index, segment in enumerate(segments):

                for word in segment["text"].split():
                    words.append({
                        "word": word,
                        "segment_index": segment_index,
                        "start": segment["start"],
                        "end": segment["end"]
                    })

        else:
            for word in text.split():
                words.append({
                    "word": word,
                    "segment_index": None,
                    "start": None,
                    "end": None
                })

    else:
        for word in text.split():
            words.append({
                "word": word,
                "location_type": None,
                "location_number": None
            })

    # Step 2: Create chunks
    chunks = []

    start = 0
    chunk_number = 0

    while start < len(words):

        end = min(start + chunk_size, len(words))

        current_words = words[start:end]

        chunk_text = " ".join(
            item["word"] for item in current_words
        )

        chunk_metadata = copy.deepcopy(base_metadata)

        # Step 3: Preserve PDF/PPT locations
        if doc_type in ("pdf", "pptx"):

            location_type = (
                "page" if doc_type == "pdf" else "slide"
            )

            location_numbers = sorted({
                item["location_number"]
                for item in current_words
                if item["location_type"] == location_type
                and item["location_number"] is not None
            })

            if location_type == "page":
                chunk_metadata["page_numbers"] = location_numbers

            else:
                chunk_metadata["slide_numbers"] = location_numbers

        # Step 4: Preserve YouTube timestamps
        elif doc_type in ("youtube", "video", "audio"):

            segment_indexes = list(dict.fromkeys(
                item["segment_index"]
                for item in current_words
                if item["segment_index"] is not None
            ))

            if segment_indexes:

                segments = base_metadata.get(
                    "transcript_segments", []
                )

                selected_segments = [
                    segments[index] for index in segment_indexes
                ]

                chunk_metadata["transcript_segments"] = (
                    selected_segments
                )

                chunk_metadata["start_time"] = (
                    selected_segments[0]["start"]
                )

                chunk_metadata["end_time"] = max(
                    segment["end"]
                    for segment in selected_segments
                )

        # Step 5: Store chunk
        chunk = {
            "chunk_id": chunk_number,
            "text": chunk_text,
            "source": document.get("source", "unknown"),
            "type": doc_type,
            "metadata": chunk_metadata
        }

        chunks.append(chunk)

        chunk_number += 1
        start += chunk_size - overlap

    return chunks
