
from pathlib import Path
from ingestion.youtube_audio_downloader import download_youtube_audio


url = "https://www.youtube.com/watch?v=7wnove7K-ZQ"

audio_path = download_youtube_audio(url)

print("\nDownload successful!")
print("Audio path:", audio_path)
print("File exists:", Path(audio_path).exists())
print("File size:", Path(audio_path).stat().st_size, "bytes")
