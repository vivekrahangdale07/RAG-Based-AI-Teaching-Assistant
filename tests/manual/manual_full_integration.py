from ingestion.document_loader import load_document
from rag.pipeline import RAGPipeline


# Step 1: Load document
file_path = "uploads/ML.pdf"

document = load_document(file_path)

print("\nDOCUMENT LOADED")
print("Source:", document["source"])
print("Type:", document["type"])


# Step 2: Create RAG pipeline
pipeline = RAGPipeline(
    chunk_size=100,
    overlap=20
)


# Step 3: Index document
chunks = pipeline.index_document(document)

print("\nDOCUMENT INDEXED")
print("Total chunks:", len(chunks))


# Step 4: Ask a question
query = "What is the main topic of this document?"

results = pipeline.ask(query, top_k=3)

print("\nRETRIEVAL RESULTS")

for result in results:
    print("\nScore:", result["score"])
    print("Text:", result["chunk"]["text"][:300])