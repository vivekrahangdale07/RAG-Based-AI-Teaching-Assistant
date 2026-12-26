
from rag.retrieval import Retriever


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

# Create retriever
retriever = Retriever()

# Index documents once
retriever.index_documents(chunks)

# First question
print("\nFIRST QUESTION")
results = retriever.search("How do decision trees work?")

for result in results:
    print(result["score"], result["chunk"]["text"])

# Second question
print("\nSECOND QUESTION")
results = retriever.search("What is machine learning?")

for result in results:
    print(result["score"], result["chunk"]["text"])
