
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
        "text": "Decision trees are supervised machine learning algorithms."
    }
]

# Generate embeddings
embeddings = generate_embeddings(chunks)

# Create and populate vector store
store = VectorStore()
store.add(chunks, embeddings)

# Save to disk
store.save()

# Create a fresh vector store
new_store = VectorStore()

# Load saved data
new_store.load()

# Search without regenerating document embeddings
query = "Explain decision trees"

query_embedding = generate_embeddings([
    {"text": query}
])[0]

results = new_store.search(query_embedding, top_k=2)

print("\nPERSISTENCE SEARCH RESULTS")

for result in results:
    print("\nScore:", round(result["score"], 4))
    print("Text:", result["chunk"]["text"])
