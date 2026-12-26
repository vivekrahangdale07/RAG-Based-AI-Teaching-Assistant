
from ingestion.video_extractor import video_to_text

result = video_to_text("ml.mp4")

print("\n Transcript:")
print(result["text"])


with open("transcripts/lecture_transcript.txt", "w", encoding="utf-8") as file:
    file.write("TRANSCRIPT\n")
    file.write(result["text"])


print("\n transcripts saved!")
