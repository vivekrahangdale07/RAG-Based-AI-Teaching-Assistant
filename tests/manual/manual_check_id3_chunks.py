import numpy as np
from rag.pipeline import RAGPipeline

pipeline = RAGPipeline()
pipeline.load("vector_data_eval")

embeddings = pipeline.retriever.store.embeddings

norms = np.linalg.norm(embeddings, axis=1)

print("Minimum norm:", norms.min())
print("Maximum norm:", norms.max())
print("Mean norm:", norms.mean())
print("First 10 norms:", norms[:10])