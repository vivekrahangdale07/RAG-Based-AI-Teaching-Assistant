from rag.pipeline import RAGPipeline

pipeline = RAGPipeline()
pipeline.load()

query = "Which ensemble learning algorithms are mentioned in ML_Updated.txt?"

result = pipeline.ask(query, top_k=5)

print("\nANSWER:")
print(result["answer"])

print("\nSOURCES:")

for source in result["sources"]:
    print("SOURCE:", source["source"])
    print("TEXT:", source["text"])
    print("-" * 50)