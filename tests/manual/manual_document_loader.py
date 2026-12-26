from ingestion.document_loader import load_youtube

url = "https://www.youtube.com/watch?v=vlAWzsGd-Yk&list=PLu0W_9lII9agq5TrH9XLIKQvv0iaF2X3w&index=9"

document = load_youtube(url)

print("YOUTUBE DOCUMENT LOADED")
print("Source:", document["source"])
print("Type:", document["type"])
print("Text preview:", document["text"][:500])
print("Metadata:", document["metadata"])