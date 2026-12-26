
from ingestion.pdf_extractor import pdf_to_text

result = pdf_to_text("VIVEK RAHANGDALE1.pdf")

print("PDF Extracted Text:")
print(result["text"])

with open("transcripts/pdf_transcript.txt", "w", encoding="utf-8") as file:
    file.write(result["text"])

print("\nPDF text saved successfully!")
