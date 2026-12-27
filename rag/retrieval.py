import re
from rag.embeddings import (
    generate_document_embeddings,
    generate_query_embedding
)
from rag.vector_store import VectorStore
from rag.generator import AnswerGenerator


class Retriever:

    def __init__(self):
        self.store = VectorStore()
        self.generator = AnswerGenerator()

    def index_documents(self, chunks):
        if not chunks:
            raise ValueError("Chunks cannot be empty")

        embeddings = generate_document_embeddings(chunks)
        self.store.add(chunks, embeddings)

        print("Documents indexed successfully!")

    def search(self, query, top_k=3, source=None):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")

        query_embedding = generate_query_embedding(query)

        return self.store.search(
             query_embedding,
             top_k=top_k,
             source=source
)

    STOPWORDS = {
        "a", "an", "the", "is", "are", "was", "were", "what", "which",
        "who", "how", "why", "when", "where", "in", "on", "of", "to",
        "for", "with", "and", "or", "by", "as", "at", "from", "explain",
        "define", "describe", "tell", "me", "about"
    }

    
    @classmethod
    def _tokenize(cls, text, remove_stopwords=False):
        tokens = re.findall(
            r"[^\W_]+",
            str(text).casefold(),
            flags=re.UNICODE
        )

        if remove_stopwords:
            return [
                token for token in tokens
                if token not in cls.STOPWORDS
            ]

        return tokens


    def search_keyword(self, query, top_k=5, source=None):
        import math
    
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")
    
        query_tokens = self._tokenize(query, remove_stopwords=True)
    
        if not query_tokens:
            return []
    
        documents = []
    
        for chunk in self.store.chunks:
            if source:
                chunk_source = (
                    str(chunk.get("source", ""))
                    .replace("\\", "/")
                    .split("/")[-1]
                )
    
                if chunk_source.casefold() != source.casefold():
                    continue
                
            tokens = self._tokenize(
                chunk.get("text", ""),
                remove_stopwords=True
            )
    
            if tokens:
                documents.append((chunk, tokens))
    
        if not documents:
            return []
    
        N = len(documents)
        avgdl = sum(len(tokens) for _, tokens in documents) / N
    
        document_frequency = {}
    
        for _, tokens in documents:
            for token in set(tokens):
                document_frequency[token] = (
                    document_frequency.get(token, 0) + 1
                )
    
        k1 = 1.5
        b = 0.75
        scored = []
    
        for chunk, tokens in documents:
            term_frequency = {}
    
            for token in tokens:
                term_frequency[token] = (
                    term_frequency.get(token, 0) + 1
                )
    
            score = 0.0
            doc_length = len(tokens)
    
            for token in set(query_tokens):
                tf = term_frequency.get(token, 0)
    
                if tf == 0:
                    continue
                
                df = document_frequency[token]
    
                idf = math.log(
                    1 + (N - df + 0.5) / (df + 0.5)
                )
    
                numerator = tf * (k1 + 1)
    
                denominator = (
                    tf + k1 * (
                        1 - b + b * doc_length / avgdl
                    )
                )
    
                score += idf * numerator / denominator
    
            if score > 0:
                scored.append({
                    "chunk": chunk,
                    "score": float(score)
                })
    
        scored.sort(
            key=lambda item: item["score"],
            reverse=True
        )
    
        return scored[:top_k]

    def search_hybrid(
        self,
        query,
        top_k=3,
        source=None,
        rrf_k=60,
        candidate_k=20,
        semantic_weight=1.0,
        keyword_weight=0.0
    ):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")

        semantic_results = self.search(
            query,
            top_k=candidate_k,
            source=source
        )
        keyword_results = self.search_keyword(
            query,
            top_k=candidate_k,
            source=source
        )

        rrf_scores = {}
        chunk_map = {}

        for rank, item in enumerate(semantic_results, start=1):
            chunk = item["chunk"]
            key = id(chunk)
            chunk_map[key] = chunk
            rrf_scores[key] = rrf_scores.get(key, 0.0) + (
                semantic_weight / (rrf_k + rank)
            )

        for rank, item in enumerate(keyword_results, start=1):
            chunk = item["chunk"]
            key = id(chunk)
            chunk_map[key] = chunk
            rrf_scores[key] = rrf_scores.get(key, 0.0) + (
                keyword_weight / (rrf_k + rank)
            )

        ranked_keys = sorted(
            rrf_scores.keys(),
            key=lambda k: rrf_scores[k],
            reverse=True
        )

        return [
            {"chunk": chunk_map[k], "score": float(rrf_scores[k])}
            for k in ranked_keys[:top_k]
        ]

    def search_mmr(
    self,
    query,
    top_k=5,
    lambda_param=0.7,
    min_score=0.20,
    source=None
):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")

        query_embedding = generate_document_embeddings([
            {"text": query}
        ])[0]

        return self.store.search_mmr(
            query_embedding,
            top_k=top_k,
            lambda_param=lambda_param,
            min_score=min_score,
            source=source
        )

    
    def search_videos(self, query, top_k=3, chunks_per_video=3):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")
    
        if top_k <= 0:
            raise ValueError("top_k must be positive")
    
        if chunks_per_video <= 0:
            raise ValueError("chunks_per_video must be positive")
    
        if self.store.embeddings is None or not self.store.chunks:
            raise ValueError("Vector store is empty")
    
        query_embedding = generate_document_embeddings([
            {"text": query}
        ])[0]
    
        results = self.store.search(
            query_embedding,
            top_k=len(self.store.chunks)
        )
    
        video_groups = {}
    
        # Group retrieved chunks by video
        for result in results:
            chunk = result["chunk"]
            metadata = chunk.get("metadata", {})
            video_id = metadata.get("video_id")
    
            if not video_id:
                continue
            
            if video_id not in video_groups:
                video_groups[video_id] = {
                    "video_url": (
                        f"https://www.youtube.com/watch?v={video_id}"
                    ),
                    "video_id": video_id,
                    "video_title": metadata.get("video_title"),
                    "playlist_title": metadata.get("playlist_title"),
                    "chunks": []
                }
    
            video_groups[video_id]["chunks"].append(result)
    
        relevant_videos = []
        partially_relevant_videos = []
    
        # Evaluate each video separately
        for video in video_groups.values():
        
            sorted_chunks = sorted(
                video["chunks"],
                key=lambda item: item["score"],
                reverse=True
            )
    
            candidate_chunks = sorted_chunks[:20]
    
            if not candidate_chunks:
                continue
            
            evaluation = self.generator.generate_recommendation_reason(
                query=query,
                video_title=video["video_title"],
                retrieved_chunks=candidate_chunks
            )
    
            # DEBUG: inspect what Gemini receives
            print("\n" + "=" * 80)
            print(f"VIDEO: {video['video_title']}")
            print("--- CANDIDATE CHUNKS SENT TO GEMINI ---")
    
            for i, item in enumerate(candidate_chunks, start=1):
                chunk = item["chunk"]
                metadata = chunk.get("metadata", {})
    
                print(f"\nIndex: {i}")
                print(f"Start: {metadata.get('start_time')}")
                print(f"End: {metadata.get('end_time')}")
                print(f"Score: {item.get('score')}")
                print(f"Text: {chunk.get('text', '')[:500]}")
    
            print("\n--- GEMINI RESPONSE ---")
            print(evaluation)
            print("=" * 80)
    
            status = evaluation.get("status", "NOT_RELEVANT")
            selected_indices = evaluation.get("relevant_chunk_indices")
    
            # Backward compatibility with existing fake generators
            if "relevant_chunk_indices" not in evaluation:
                best_chunks = candidate_chunks
    
            else:
                best_chunks = [
                    candidate_chunks[index - 1]
                    for index in selected_indices or []
                    if isinstance(index, int)
                    and 1 <= index <= len(candidate_chunks)
                ]
    
                # Exclude videos without valid evidence
                if not best_chunks:
                    continue
                
            if status not in {"RELEVANT", "PARTIALLY_RELEVANT"}:
                continue
            
            scores = [
                item["score"]
                for item in best_chunks
            ]
    
            video_score = (
                0.6 * max(scores)
                + 0.4 * (sum(scores) / len(scores))
            )
    
            video["score"] = float(video_score)
            video["chunks"] = best_chunks
            video["status"] = status
            video["reason"] = evaluation.get(
                "reason",
                "No explanation provided."
            )
            video["evidence"] = evaluation.get("evidence", [])
    
            # Generate timestamp links for selected evidence
            for result in video["chunks"]:
                metadata = result["chunk"].get("metadata", {})
                start_time = metadata.get("start_time", 0)
    
                result["timestamp_url"] = (
                    f"https://www.youtube.com/watch?v={video['video_id']}"
                    f"&t={round(start_time)}s"
                )
    
            if status == "RELEVANT":
                relevant_videos.append(video)
    
            elif status == "PARTIALLY_RELEVANT":
                partially_relevant_videos.append(video)
    
        relevant_videos.sort(
            key=lambda item: item["score"],
            reverse=True
        )
    
        partially_relevant_videos.sort(
            key=lambda item: item["score"],
            reverse=True
        )
    
        return {
            "relevant_videos": relevant_videos[:top_k],
            "partially_relevant_videos": partially_relevant_videos[:top_k]
        }



    
    def get_playlist_recommendation(self, query, search_results):
        """
        Return actual teaching videos with timestamp links.
        Ignore partially relevant videos as final recommendations.
        """

        relevant_videos = search_results.get("relevant_videos", [])

        if not relevant_videos:
            return {
                "status": "NOT_FOUND",
                "message": (
                    "This topic is not explained in the available videos."
                ),
                "recommendations": []
            }

        recommendations = []

        for video in relevant_videos:
            timestamps = []

            for result in video.get("chunks", []):
                metadata = result["chunk"].get("metadata", {})

                timestamps.append({
                    "start_time": metadata.get("start_time"),
                    "end_time": metadata.get("end_time"),
                    "timestamp_url": result.get("timestamp_url")
                })

            recommendations.append({
                "video_title": video["video_title"],
                "video_url": video["video_url"],
                "reason": video["reason"],
                "timestamps": timestamps
            })

        return {
            "status": "RELEVANT",
            "message": "The requested topic is explained in these videos.",
            "recommendations": recommendations
        }


    def save_index(self, directory="vector_data"):
        self.store.save(directory)
        print("Index saved successfully!")

    def load_index(self, directory="vector_data"):
        self.store.load(directory)
        print("Index loaded successfully!")

    def replace_document(self, chunks, source):

        if not chunks:
            raise ValueError("Chunks cannot be empty")

        embeddings = generate_document_embeddings(chunks)

        self.store.replace_source(
            chunks=chunks,
            embeddings=embeddings,
            source=source
        )

        print(f"Document replaced successfully: {source}")
