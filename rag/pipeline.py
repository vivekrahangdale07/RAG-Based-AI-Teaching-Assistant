
from rag.time_utils import format_timestamp
from rag.chunking import chunk_document
from rag.retrieval import Retriever
from rag.embeddings import generate_embeddings
from rag.generator import AnswerGenerator


class RAGPipeline:

    def __init__(self, chunk_size=300, overlap=50):
        self.retriever = Retriever()
        self.generator = AnswerGenerator()

        self.chunk_size = chunk_size
        self.overlap = overlap

    def index_document(self, document):

        chunks = chunk_document(
            document,
            chunk_size=self.chunk_size,
            overlap=self.overlap
        )

        self.retriever.index_documents(chunks)

        print(f"Document indexed: {document['source']}")
        print(f"Total chunks: {len(chunks)}")

        return chunks

    def _detect_source(self, query):

        query_lower = query.casefold()

        available_sources = {
            str(chunk.get("source", "")).replace("\\", "/").split("/")[-1]
            for chunk in self.retriever.store.chunks
            if chunk.get("source")
        }

        matched_sources = [
            source for source in available_sources
            if source.casefold() in query_lower
        ]

        if len(matched_sources) == 1:
            return matched_sources[0]

        return None
    
    
    
    def _expand_context(self, results):
    
        if not results:
            return []
    
        store = self.retriever.store
        all_chunks = list(getattr(store, "chunks", []))
    
        # Preserve retrieved chunks that may not exist in the store.
        for result in results:
            chunk = result["chunk"]
    
            if not any(existing is chunk for existing in all_chunks):
                all_chunks.append(chunk)
    
        embeddings = getattr(store, "embeddings", None)
    
        # Fallback for test doubles or stores without embeddings.
        if (
            embeddings is None
            or len(embeddings) != len(store.chunks)
            or not hasattr(store, "get_similarity_scores")
        ):
            expanded = list(results)
    
            selected_ids = {
                id(result["chunk"])
                for result in expanded
            }
    
            for result in results:
                seed = result["chunk"]
                seed_id = seed.get("chunk_id")
                seed_metadata = seed.get("metadata", {})
    
                if seed_id is None:
                    continue
                
                for candidate in all_chunks:
                    candidate_id = candidate.get("chunk_id")
    
                    if candidate_id is None:
                        continue
                    
                    if abs(candidate_id - seed_id) != 1:
                        continue
                    
                    candidate_metadata = candidate.get("metadata", {})
    
                    same_document = (
                        candidate.get("source") == seed.get("source")
                        and candidate.get("type") == seed.get("type")
                        and candidate_metadata.get("video_id")
                        == seed_metadata.get("video_id")
                    )
    
                    if not same_document:
                        continue
                    
                    if id(candidate) in selected_ids:
                        continue
                    
                    expanded.append({
                        "chunk": candidate,
                        "score": 0.0
                    })
                    selected_ids.add(id(candidate))
    
            return expanded
    
        # Real vector-store relevance-based expansion.
        query_embedding = generate_embeddings([
            {"text": self._current_query}
        ])[0]
    
        similarity_scores = store.get_similarity_scores(query_embedding)
    
        chunk_similarities = {
            id(chunk): float(similarity_scores[index])
            for index, chunk in enumerate(store.chunks)
        }
    
        selected = {}
    
        for result in results:
            chunk = result["chunk"]
            selected[id(chunk)] = {
                "chunk": chunk,
                "score": result["score"]
            }
    
        for result in results:
            seed = result["chunk"]
            seed_metadata = seed.get("metadata", {})
            seed_id = seed.get("chunk_id")
            seed_similarity = chunk_similarities.get(id(seed))
    
            if seed_similarity is None or seed_id is None:
                continue
            
            threshold = max(0.30, seed_similarity * 0.75)
    
            for candidate in all_chunks:
                candidate_id = candidate.get("chunk_id")
    
                if candidate_id is None:
                    continue
                
                if abs(candidate_id - seed_id) != 1:
                    continue
                
                candidate_metadata = candidate.get("metadata", {})
    
                same_document = (
                    candidate.get("source") == seed.get("source")
                    and candidate.get("type") == seed.get("type")
                    and candidate_metadata.get("video_id")
                    == seed_metadata.get("video_id")
                )
    
                if not same_document:
                    continue
                
                candidate_similarity = chunk_similarities.get(id(candidate))
    
                if candidate_similarity is None:
                    continue
                
                if candidate_similarity < threshold:
                    continue
                
                selected.setdefault(
                    id(candidate),
                    {
                        "chunk": candidate,
                        "score": candidate_similarity
                    }
                )
    
        return [
            {
                "chunk": chunk,
                "score": selected[id(chunk)]["score"]
            }
            for chunk in all_chunks
            if id(chunk) in selected
        ]

    def ask(self, query, top_k=2):

        source = self._detect_source(query)
    
        results = self.retriever.search(
    query,
    top_k=top_k,
    source=source
)

        print("\n--- BEFORE CONTEXT EXPANSION ---")
        for result in results:
            chunk = result["chunk"]
            print(
        "PAGES:", chunk.get("metadata", {}).get("page_numbers"),
        "| SCORE:", round(result["score"], 4)
    )

        self._current_query = query
        results = self._expand_context(results)

        print("\n--- AFTER CONTEXT EXPANSION ---")
        for result in results:
            chunk = result["chunk"]
            print(
        "PAGES:", chunk.get("metadata", {}).get("page_numbers"),
        "| SCORE:", round(result["score"], 4)
    )
    
        answer = self.generator.generate_answer(query, results)
        answer_lower = answer.casefold()

        if (
            "information is not available" in answer_lower
            or "does not contain information" in answer_lower
            or "could not find relevant information" in answer_lower
):
            results = []
    
        sources = []
    
        for result in results:
        
            chunk = result["chunk"]
            metadata = chunk.get("metadata", {})
            print(
        "SOURCE:", chunk.get("source"),
        "| PAGES:", metadata.get("page_numbers"),
        "| SCORE:", round(result["score"], 4)
    )
    
            source_info = {
    "source": chunk.get("source"),
    "type": chunk.get("type"),
    "score": result["score"],
    "text": chunk.get("text"),
    "video_id": metadata.get("video_id"),
    "video_title": metadata.get("video_title"),
    "playlist_title": metadata.get("playlist_title")
}
    
            if "start_time" in metadata:
                source_info["start_time"] = metadata["start_time"]
                source_info["end_time"] = metadata["end_time"]
    
                source_info["start_timestamp"] = format_timestamp(
                    metadata["start_time"]
                )
    
                source_info["end_timestamp"] = format_timestamp(
                    metadata["end_time"]
                )
    
            if "page_numbers" in metadata:
                source_info["page_numbers"] = metadata["page_numbers"]
    
            if "slide_numbers" in metadata:
                source_info["slide_numbers"] = metadata["slide_numbers"]
    
            sources.append(source_info)

        print("DEBUG ANSWER:", answer)
        print("DEBUG SOURCE COUNT:", len(sources))
    
        return {
            "answer": answer,
            "sources": sources
        }

    def save(self, directory="vector_data"):
        self.retriever.save_index(directory)

    def load(self, directory="vector_data"):
        self.retriever.load_index(directory)

    def replace_document(self, document):

        chunks = chunk_document(
            document,
            chunk_size=self.chunk_size,
            overlap=self.overlap
        )

        self.retriever.replace_document(
            chunks=chunks,
            source=document["source"]
        )

        print(f"Document replaced: {document['source']}")
        print(f"Total chunks: {len(chunks)}")

        return chunks
