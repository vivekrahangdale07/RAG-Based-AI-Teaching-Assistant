from rag.pipeline import RAGPipeline


def main():

    pipeline = RAGPipeline()
    pipeline.load("vector_data_playlist_test")

    video_id = "Tto8TS-fJQU"

    print("\n========== JARVIS TRANSCRIPT SEARCH ==========")

    for chunk in pipeline.retriever.store.chunks:

        metadata = chunk.get("metadata", {})

        if metadata.get("video_id") != video_id:
            continue

        text = chunk.get("text", "")

        if any(word in text.casefold() for word in ["google", "youtube", "jarvis"]):

            print("\nTimestamp:", metadata.get("start_time"))
            print("Text:", text)


if __name__ == "__main__":
    main()