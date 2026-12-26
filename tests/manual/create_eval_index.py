
from ingestion.document_loader import load_document
from rag.pipeline import RAGPipeline


pipeline = RAGPipeline(chunk_size=300, overlap=50)

files = [
    "uploads/ML.pdf",
    "uploads/ML_Updated.txt"
]

for file_path in files:
    document = load_document(file_path)
    pipeline.index_document(document)

pipeline.save("vector_data_eval")

print("\nEvaluation index created successfully!")
print("Total chunks:", len(pipeline.retriever.store.chunks))

sources = set(
    chunk.get("source")
    for chunk in pipeline.retriever.store.chunks
)

print("Sources:", sources)
