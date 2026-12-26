
from rag.retrieval import retrieve_chunks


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
    },
    {
        "chunk_id": 3,
        "text": "NumPy is used for numerical computing."
    }
]

query = "How do decision trees work?"

results = retrieve_chunks(
    chunks,
    query,
    top_k=2
)

print("\nRETRIEVED CHUNKS")

for result in results:
    print("\nScore:", round(result["score"], 4))
    print("Text:", result["chunk"]["text"])
