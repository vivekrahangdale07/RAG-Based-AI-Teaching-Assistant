
import os
import time

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types


load_dotenv()

MODEL_NAME = "gemini-embedding-001"
OUTPUT_DIMENSION = 768
BATCH_SIZE = 5

_client = None


def get_embedding_client():
    global _client

    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError("GEMINI_API_KEY not found")

        _client = genai.Client(api_key=api_key)

    return _client


def _normalize_embeddings(embeddings):
    vectors = np.asarray(embeddings, dtype=np.float32)

    if vectors.ndim != 2 or vectors.shape[1] != OUTPUT_DIMENSION:
        raise ValueError(
            f"Expected embeddings with {OUTPUT_DIMENSION} dimensions."
        )

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)

    if np.any(norms == 0):
        raise ValueError("Zero-length embedding encountered.")

    return vectors / norms


def _embed_batch(texts, task_type):
    client = get_embedding_client()

    for attempt in range(4):
        try:
            response = client.models.embed_content(
                model=MODEL_NAME,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=OUTPUT_DIMENSION
                )
            )

            if not response.embeddings:
                raise ValueError("Gemini returned no embeddings.")

            if len(response.embeddings) != len(texts):
                raise ValueError(
                    "Embedding count does not match input count."
                )

            return _normalize_embeddings([
                item.values for item in response.embeddings
            ])

        except Exception as error:
            error_code = (
                getattr(error, "code", None)
                or getattr(error, "status_code", None)
            )

            if error_code is None:
                error_text = str(error)
                error_code = next(
                    (
                        code for code in (429, 500, 502, 503, 504)
                        if str(code) in error_text
                    ),
                    None
                )

            if error_code not in (429, 500, 502, 503, 504):
                raise

            if attempt == 3:
                raise

            delay = 2 ** (attempt + 4)

            print(
                f"Embedding API error. "
                f"Retrying in {delay}s..."
            )

            time.sleep(delay)


def generate_document_embeddings(chunks):
    if not chunks:
        raise ValueError("Chunks cannot be empty.")

    texts = []

    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise TypeError(
                "Each chunk must be a dictionary."
            )

        text = chunk.get("text", "")

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Chunk text cannot be empty.")

        texts.append(text)

    batches = []

    total_chunks = len(texts)

    for start in range(0, total_chunks, BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]

        embeddings = _embed_batch(
            batch,
            task_type="RETRIEVAL_DOCUMENT"
        )

        batches.append(embeddings)

        completed = min(start + BATCH_SIZE, total_chunks)

        print(
            f"Completed {completed}/{total_chunks} chunks"
        )

    return np.vstack(batches)


def generate_query_embedding(query):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    embeddings = _embed_batch(
        [query],
        task_type="RETRIEVAL_QUERY"
    )

    return embeddings[0]
