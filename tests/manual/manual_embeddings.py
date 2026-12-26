
from rag.embeddings import generate_embeddings


chunks = [
    {
        "chunk_id": 0,
        "text": "Machine learning is a subset of artificial intelligence."
    },
    {
        "chunk_id": 1,
        "text": "Python is a programming language."
    },
    {
        "chunk_id": 2,
        "text": "Machine learning algorithms learn patterns from data."
    }
]

embeddings = generate_embeddings(chunks)

print("\nEmbedding shape:", embeddings.shape)
print("\nFirst embedding:")
print(embeddings[0])

print("\nEmbeddings generated successfully!")
