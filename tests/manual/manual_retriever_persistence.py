from rag.retrieval import Retriever

chunks = [
    {
        "text": "Machine learning allows computers to learn from data.",
        "source": "ml_notes.pdf",
        "type": "pdf",
        "metadata": {"page_numbers": [1]}
    },
    {
        "text": "Decision trees make predictions using decision rules.",
        "source": "ml_notes.pdf",
        "type": "pdf",
        "metadata": {"page_numbers": [2]}
    }
]

# Create and index documents
retriever = Retriever()
retriever.index_documents(chunks)

# Save index
retriever.save_index("test_vector_data")

# Create a fresh retriever and load saved index
new_retriever = Retriever()
new_retriever.load_index("test_vector_data")

# Search using loaded index
results = new_retriever.search(
    "How do decision trees make predictions?",
    top_k=2
)

print("\nSEARCH RESULTS")

for result in results:
    print("\nScore:", round(result["score"], 4))
    print("Text:", result["chunk"]["text"])