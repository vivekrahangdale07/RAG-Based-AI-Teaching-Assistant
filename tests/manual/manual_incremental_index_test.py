import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from pathlib import Path
import shutil

from rag.retrieval import Retriever


TEST_DIR = Path("test_incremental_index")


def main():

    if TEST_DIR.exists():
        shutil.rmtree(TEST_DIR)

    retriever = Retriever()

    # First batch: 2 chunks
    chunks_1 = [
        {
            "text": "Mean is the average of observations.",
            "metadata": {"video_id": "video_1"}
        },
        {
            "text": "Median is the middle value.",
            "metadata": {"video_id": "video_1"}
        }
    ]

    retriever.index_documents(chunks_1)
    retriever.save_index(str(TEST_DIR))

    print("First batch:", len(retriever.store.chunks))

    # Load existing index
    retriever_2 = Retriever()
    retriever_2.load_index(str(TEST_DIR))

    # Second batch: 1 new chunk
    chunks_2 = [
        {
            "text": "Mode is the most frequently occurring value.",
            "metadata": {"video_id": "video_2"}
        }
    ]

    retriever_2.index_documents(chunks_2)
    retriever_2.save_index(str(TEST_DIR))

    print("After second batch:", len(retriever_2.store.chunks))

    # Final verification
    retriever_3 = Retriever()
    retriever_3.load_index(str(TEST_DIR))

    print("Final loaded chunks:", len(retriever_3.store.chunks))

    assert len(retriever_3.store.chunks) == 3

    print("\nINCREMENTAL INDEX TEST PASSED")


if __name__ == "__main__":
    main()

