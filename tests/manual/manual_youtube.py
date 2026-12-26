from ingestion.youtube_extractor import youtube_to_text

url = input("Enter YouTube URL: ")

result = youtube_to_text(url)

print("\nYouTube Transcript:")
print(result["text"])

print("\nMetadata:")
print("Video ID:", result["metadata"]["video_id"])

print("\nFirst 5 Timestamp Segments:")

for segment in result["metadata"]["transcript_segments"][:5]:
    print(segment)