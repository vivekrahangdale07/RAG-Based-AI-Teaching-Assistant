
import numpy as np


class VectorStore:

    def __init__(self):
        self.chunks = []
        self.embeddings = None

    def add(self, chunks, embeddings):

        embeddings = np.asarray(embeddings, dtype=np.float32)

        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings count must match")

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D array")

        if len(chunks) == 0:
            raise ValueError("Chunks cannot be empty")

        if self.embeddings is not None:
            if embeddings.shape[1] != self.embeddings.shape[1]:
                raise ValueError("Embedding dimensions do not match")

            self.embeddings = np.vstack([
                self.embeddings,
                embeddings
            ])
        else:
            self.embeddings = embeddings

        self.chunks.extend(chunks)

    def _source_matches(self, chunk, source):
        if source is None:
            return True     
        chunk_source = str(chunk.get("source", ""))
        requested_source = str(source)      
        chunk_name = chunk_source.replace("\\", "/").split("/")[-1]
        requested_name = requested_source.replace("\\", "/").split("/")[-1]     
        return chunk_name.casefold() == requested_name.casefold()

    def search(self, query_embedding, top_k=3, source=None):

        if self.embeddings is None:
            raise ValueError("Vector store is empty")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        query_embedding = np.asarray(
            query_embedding, dtype=np.float32
        ).reshape(-1)

        if query_embedding.shape[0] != self.embeddings.shape[1]:
            raise ValueError("Query embedding dimension mismatch")

        norm = np.linalg.norm(query_embedding)

        if norm == 0:
            raise ValueError("Query embedding cannot be zero")

        query_embedding /= norm

        candidate_indices = [
            i for i, chunk in enumerate(self.chunks)
            if self._source_matches(chunk, source)
        ]

        if not candidate_indices:
            return []

        candidate_embeddings = self.embeddings[candidate_indices]
        scores = candidate_embeddings @ query_embedding

        ranked_positions = np.argsort(scores)[::-1][:top_k]

        results = []

        for position in ranked_positions:
            index = candidate_indices[position]

            results.append({
                "chunk": self.chunks[index],
                "score": float(scores[position])
            })

        return results

    def get_similarity_scores(self, query_embedding):
        if self.embeddings is None:
            raise ValueError("Vector store is empty")
    
        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        ).reshape(-1)
    
        if query_embedding.shape[0] != self.embeddings.shape[1]:
            raise ValueError("Query embedding dimension mismatch")
    
        norm = np.linalg.norm(query_embedding)
    
        if norm == 0:
            raise ValueError("Query embedding cannot be zero")
    
        query_embedding /= norm
    
        return self.embeddings @ query_embedding

    def search_mmr(
        self,
        query_embedding,
        top_k=5,
        lambda_param=0.7,
        min_score=0.20,
        source=None
):  
    
        if self.embeddings is None:
            raise ValueError("Vector store is empty")
    
        if top_k <= 0:
            raise ValueError("top_k must be positive")
    
        if not 0 <= lambda_param <= 1:
            raise ValueError("lambda_param must be between 0 and 1")
    
        query_embedding = np.asarray(
            query_embedding, dtype=np.float32
        ).reshape(-1)
    
        if query_embedding.shape[0] != self.embeddings.shape[1]:
            raise ValueError("Query embedding dimension mismatch")
    
        norm = np.linalg.norm(query_embedding)
    
        if norm == 0:
            raise ValueError("Query embedding cannot be zero")
    
        query_embedding /= norm
    
        candidate_indices = [
            i for i, chunk in enumerate(self.chunks)
            if self._source_matches(chunk, source)
        ]
    
        if not candidate_indices:
            return []
    
        candidate_embeddings = self.embeddings[candidate_indices]
    
        norms = np.linalg.norm(
            candidate_embeddings, axis=1, keepdims=True
        )
    
        normalized_embeddings = candidate_embeddings / np.maximum(
            norms, 1e-10
        )
    
        relevance_scores = normalized_embeddings @ query_embedding
    
        selected_positions = []
        remaining_positions = list(range(len(candidate_indices)))
    
        while remaining_positions and len(selected_positions) < top_k:
        
            mmr_scores = []
    
            for position in remaining_positions:
            
                relevance = relevance_scores[position]
    
                if selected_positions:
                    similarities = (
                        normalized_embeddings[selected_positions]
                        @ normalized_embeddings[position]
                    )
                    redundancy = np.max(similarities)
                else:
                    redundancy = 0
    
                score = (
                    lambda_param * relevance
                    - (1 - lambda_param) * redundancy
                )
    
                mmr_scores.append((position, score))
    
            best_position = max(
                mmr_scores, key=lambda item: item[1]
            )[0]
    
            selected_positions.append(best_position)
            remaining_positions.remove(best_position)
    
        results = []
    
        for position in selected_positions:
        
            score = float(relevance_scores[position])
    
            if score < min_score:
                continue
            
            original_index = candidate_indices[position]
    
            results.append({
                "chunk": self.chunks[original_index],
                "score": score
            })
    
        return results
    
    
    def save(self, directory="vector_data"):

        from pathlib import Path
        import json
        import numpy as np

        if self.embeddings is None:
            raise ValueError("Vector store is empty")

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        # Save embeddings
        np.save(
            directory / "embeddings.npy",
            self.embeddings
        )

        # Save chunks
        with open(
            directory / "chunks.json",
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                self.chunks,
                file,
                ensure_ascii=False,
                indent=4
            )

        print("Vector store saved successfully!")

    def load(self, directory="vector_data"):

        from pathlib import Path
        import json
        import numpy as np

        directory = Path(directory)

        embeddings_path = directory / "embeddings.npy"
        chunks_path = directory / "chunks.json"

        if not embeddings_path.exists() or not chunks_path.exists():
            raise FileNotFoundError("Saved vector store not found")

        embeddings = np.load(embeddings_path)

        with open(
            chunks_path,
            "r",
            encoding="utf-8"
        ) as file:
            chunks = json.load(file)

        if embeddings.ndim != 2 or len(chunks) != len(embeddings):
            raise ValueError("Invalid saved vector store")

        self.embeddings = embeddings
        self.chunks = chunks

        print("Vector store loaded successfully!")


    def replace_source(self, chunks, embeddings, source):

        embeddings = np.asarray(embeddings, dtype=np.float32)

        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings count must match")

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D array")

        if not chunks:
            raise ValueError("Chunks cannot be empty")

        if self.embeddings is None:
            self.add(chunks, embeddings)
            return

        if embeddings.shape[1] != self.embeddings.shape[1]:
            raise ValueError("Embedding dimensions do not match")

        keep_indices = [
            i for i, chunk in enumerate(self.chunks)
            if chunk.get("source") != source
        ]

        remaining_chunks = [
            self.chunks[i] for i in keep_indices
        ]

        remaining_embeddings = self.embeddings[keep_indices]

        self.chunks = remaining_chunks + chunks

        self.embeddings = np.vstack([
            remaining_embeddings,
            embeddings
        ])

        print(f"Replaced existing document: {source}")

