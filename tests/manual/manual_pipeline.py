
from rag.pipeline import RAGPipeline

document = {
    "text": """
    [Page 1]
    Machine learning is a subset of artificial intelligence.
    It allows computers to learn patterns from data.

    [Page 2]
    Decision trees are supervised machine learning algorithms.
    They make predictions using decision rules.
    """,
    "source": "machine_learning_notes.pdf",
    "type": "pdf",
    "metadata": {
        "page_count": 2
    }
}

pipeline = RAGPipeline(chunk_size=20, overlap=5)

# Index document
pipeline.index_document(document)

# Ask a question
results = pipeline.ask(
    "How do decision trees make predictions?",
    top_k=2
)

print("\nRETRIEVED CONTENT")

for result in results:
    print("\nScore:", round(result["score"], 4))
    print("Text:", result["chunk"]["text"])
    print("Pages:", result["chunk"]["metadata"].get("page_numbers"))
