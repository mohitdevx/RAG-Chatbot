import logging
import uuid
from typing import List, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.http import models
from sentence_transformers import SentenceTransformer
from config import settings

logger = logging.getLogger(__name__)

class VectorStore:
    def __init__(self):
        self.collection_name = "knowledge_base"
        self.host = settings.QDRANT_HOST
        self.port = settings.QDRANT_PORT
        
        logger.info(f"Connecting to Qdrant at {self.host}:{self.port}")
        self.client = QdrantClient(host=self.host, port=self.port)
        
        # Lazy loading embedding model to speed up server boot if needed
        self._encoder = None
        self.vector_size = 384 # BAAI/bge-small-en-v1.5 and all-MiniLM-L6-v2 are 384 dimensions
        
        self.ensure_collection()

    @property
    def encoder(self):
        if self._encoder is None:
            logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL_ID}")
            # SentenceTransformer respects HF_HOME env var
            self._encoder = SentenceTransformer(settings.EMBEDDING_MODEL_ID)
            logger.info("Embedding model loaded successfully")
        return self._encoder

    def ensure_collection(self):
        try:
            collections = self.client.get_collections().collections
            collection_names = [col.name for col in collections]
            
            if self.collection_name not in collection_names:
                logger.info(f"Creating Qdrant collection: {self.collection_name}")
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=self.vector_size,
                        distance=models.Distance.COSINE
                    )
                )
                logger.info(f"Collection {self.collection_name} created successfully.")
            else:
                logger.info(f"Qdrant collection {self.collection_name} already exists.")
        except Exception as e:
            logger.error(f"Error checking/creating Qdrant collection: {e}")

    def add_chunks(self, document_id: str, filename: str, chunks: List[Dict[str, Any]], username: str) -> bool:
        """
        chunks: list of dicts, each with keys 'text', 'chunk_index'
        """
        try:
            points = []
            texts = [chunk['text'] for chunk in chunks]
            
            logger.info(f"Generating embeddings for {len(texts)} chunks of {filename}")
            embeddings = self.encoder.encode(texts, normalize_embeddings=True)
            
            for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
                point_id = str(uuid.uuid4())
                points.append(
                    models.PointStruct(
                        id=point_id,
                        vector=embedding.tolist(),
                        payload={
                            "document_id": document_id,
                            "filename": filename,
                            "chunk_index": chunk['chunk_index'],
                            "text": chunk['text'],
                            "username": username
                        }
                    )
                )
            
            logger.info(f"Upserting {len(points)} vectors into Qdrant collection '{self.collection_name}' for user {username}")
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )
            return True
        except Exception as e:
            logger.error(f"Failed to index chunks in Qdrant: {e}")
            return False

    def search(self, query: str, username: str = None, limit: int = 5, score_threshold: float = 0.4) -> List[Dict[str, Any]]:
        try:
            logger.info(f"Searching Qdrant for: {query} (user: {username})")
            
            # Generate query vector
            query_vector_np = self.encoder.encode(query, normalize_embeddings=True)
            query_vector = query_vector_np.tolist()
            
            # 1. Lexical search for numbers/identifiers in the query
            import re
            numbers = re.findall(r"\b\d+\.\d+|\b\d{2,}\b", query)
            floats = re.findall(r"\b\d\.\d\b", query)
            numeric_tokens = list(set(numbers + floats))
            
            # Generate variants
            variants = []
            for token in numeric_tokens:
                clean_token = token.replace(",", "")
                try:
                    if "." in clean_token:
                        val = float(clean_token)
                        variants.append(f"{val:,.2f}")
                        variants.append(f"{val:,.1f}")
                    else:
                        val = int(clean_token)
                        variants.append(f"{val:,}")
                except ValueError:
                    pass
            
            # Filter tokens
            combined_tokens = list(set(numeric_tokens + variants))
            filtered_tokens = []
            for t in combined_tokens:
                if "." in t:
                    if len(t) >= 3:
                        filtered_tokens.append(t)
                else:
                    if len(t) >= 2:
                        filtered_tokens.append(t)
            numeric_tokens = filtered_tokens
            
            lexical_results = []
            if numeric_tokens:
                logger.info(f"Numeric tokens extracted for lexical search: {numeric_tokens}")
                for token in numeric_tokens:
                    try:
                        must_conditions = [
                            models.FieldCondition(
                                key="text",
                                match=models.MatchText(text=token)
                            )
                        ]
                        if username is not None:
                            must_conditions.append(
                                models.FieldCondition(
                                    key="username",
                                    match=models.MatchValue(value=username)
                                )
                            )
                            
                        scroll_res = self.client.scroll(
                            collection_name=self.collection_name,
                            scroll_filter=models.Filter(must=must_conditions),
                            limit=5,
                            with_vectors=True
                        )
                        for point in scroll_res[0]:
                            if point.vector:
                                # Calculate cosine similarity (dot product of normalized vectors)
                                sim = sum(q * v for q, v in zip(query_vector, point.vector))
                                # Only keep if it is semantically relevant to filter out wrong dataset pollution
                                if sim >= score_threshold:
                                    boosted_score = min(1.0, sim + 0.15)
                                    lexical_results.append({
                                        "text": point.payload["text"],
                                        "filename": point.payload["filename"],
                                        "document_id": point.payload["document_id"],
                                        "chunk_index": point.payload["chunk_index"],
                                        "score": boosted_score
                                    })
                    except Exception as scroll_err:
                        logger.error(f"Scroll search error for token {token}: {scroll_err}")

            # 2. Vector search for semantic context
            must_conditions = []
            if username is not None:
                must_conditions.append(
                    models.FieldCondition(
                        key="username",
                        match=models.MatchValue(value=username)
                    )
                )
                
            search_result = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                query_filter=models.Filter(must=must_conditions) if must_conditions else None,
                limit=limit,
                score_threshold=score_threshold
            )
            
            vector_results = []
            for hit in search_result:
                vector_results.append({
                    "text": hit.payload["text"],
                    "filename": hit.payload["filename"],
                    "document_id": hit.payload["document_id"],
                    "chunk_index": hit.payload["chunk_index"],
                    "score": hit.score
                })
            
            # 3. Merge, deduplicate and sort by score descending
            seen = set()
            merged = []
            for item in lexical_results + vector_results:
                key = (item["document_id"], item["chunk_index"])
                if key not in seen:
                    seen.add(key)
                    merged.append(item)
                    
            merged.sort(key=lambda x: x["score"], reverse=True)
            
            logger.info(f"Retrieved {len(merged)} unique chunks (Lexical: {len(lexical_results)}, Vector: {len(vector_results)})")
            return merged[:limit]
            
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []

    def delete_document_chunks(self, document_id: str) -> bool:
        try:
            logger.info(f"Deleting chunks for document_id: {document_id}")
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="document_id",
                                match=models.MatchValue(value=document_id)
                            )
                        ]
                    )
                )
            )
            return True
        except Exception as e:
            logger.error(f"Failed to delete document chunks from Qdrant: {e}")
            return False

# Singleton instance
vector_store = VectorStore()
