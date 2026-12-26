
from sentence_transformers import SentenceTransformer


MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

# Load model only once
model = SentenceTransformer(MODEL_NAME)


def generate_embeddings(chunks):

    if not chunks:
        raise ValueError("Chunks cannot be empty")

    texts = []

    for chunk in chunks:

        if not isinstance(chunk, dict):
            raise TypeError("Each chunk must be a dictionary")

        text = chunk.get("text", "")

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Chunk text cannot be empty")

        texts.append(text)

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    return embeddings
