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

    def add_chunks(self, document_id: str, filename: str, chunks: List[Dict[str, Any]]) -> bool:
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
                            "text": chunk['text']
                        }
                    )
                )
            
            logger.info(f"Upserting {len(points)} vectors into Qdrant collection '{self.collection_name}'")
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )
            return True
        except Exception as e:
            logger.error(f"Failed to index chunks in Qdrant: {e}")
            return False

    def search(self, query: str, limit: int = 5, score_threshold: float = 0.4) -> List[Dict[str, Any]]:
        try:
            logger.info(f"Searching Qdrant for: {query}")
            query_vector = self.encoder.encode(query, normalize_embeddings=True).tolist()
            
            search_result = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=limit,
                score_threshold=score_threshold
            )
            
            results = []
            for hit in search_result:
                results.append({
                    "text": hit.payload["text"],
                    "filename": hit.payload["filename"],
                    "document_id": hit.payload["document_id"],
                    "chunk_index": hit.payload["chunk_index"],
                    "score": hit.score
                })
            return results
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
