
from ingestion.audio_extractor import audio_to_text

result = audio_to_text("mll.mp3")

print("Audio Transcript:")
print(result["text"])

with open("transcripts/audio_transcript.txt", "w", encoding="utf-8") as file:
    file.write(result["text"])

print("\nAudio transcript saved!")
