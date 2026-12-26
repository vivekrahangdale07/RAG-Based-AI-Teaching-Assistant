from rag.pipeline import RAGPipeline

document = {
    "text": """
    Machine learning allows computers to learn patterns from data.
    Decision trees are supervised learning algorithms.
    They make predictions using decision rules.
    """,
    "source": "ml_notes.txt",
    "type": "text",
    "metadata": {}
}

# First pipeline: index and save
pipeline = RAGPipeline(chunk_size=20, overlap=5)

pipeline.index_document(document)
pipeline.save("pipeline_data")

# Second pipeline: load saved index
new_pipeline = RAGPipeline()
new_pipeline.load("pipeline_data")

# Search using loaded index
results = new_pipeline.ask(
    "How do decision trees make predictions?",
    top_k=2
)

print("\nPIPELINE SEARCH RESULTS")

for result in results:
    print("\nScore:", round(result["score"], 4))
    print("Text:", result["chunk"]["text"]) 