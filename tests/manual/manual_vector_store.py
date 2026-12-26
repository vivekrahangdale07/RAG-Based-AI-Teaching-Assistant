
from rag.embeddings import generate_embeddings
from rag.vector_store import VectorStore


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
    },
    {
        "chunk_id": 3,
        "text": "NumPy is used for numerical computing."
    }
]

# Generate embeddings for document chunks
embeddings = generate_embeddings(chunks)

# Create vector store
store = VectorStore()

# Add chunks and their embeddings
store.add(chunks, embeddings)

# User query
query = "Explain machine learning"

# Generate query embedding
query_embedding = generate_embeddings([
    {"text": query}
])[0]

# Search similar chunks
results = store.search(query_embedding, top_k=2)

print("\nSEARCH RESULTS")

for result in results:
    print("\nScore:", round(result["score"], 4))
    print("Text:", result["chunk"]["text"])
