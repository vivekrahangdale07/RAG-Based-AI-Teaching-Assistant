
from ingestion.ppt_extractor import ppt_to_text

result = ppt_to_text("ppt.pptx")

print("PPT Extracted Text:")
print(result["text"])

with open("transcripts/ppt_transcript.txt", "w", encoding="utf-8") as file:
    file.write(result["text"])

print("\nPPT text saved successfully!")
