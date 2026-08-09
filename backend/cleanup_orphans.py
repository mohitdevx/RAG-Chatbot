import logging
from qdrant_client import QdrantClient
from qdrant_client.http import models
from pymongo import MongoClient
from bson import ObjectId
from config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("cleanup")

def cleanup():
    logger.info("Connecting to databases...")
    mongo_client = MongoClient(settings.MONGODB_URI)
    db = mongo_client.get_default_database()
    qdrant_client = QdrantClient(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT)
    
    # 1. Fetch valid doc IDs from MongoDB
    valid_docs = list(db.documents.find())
    valid_ids = {str(d["_id"]) for d in valid_docs}
    logger.info(f"Found {len(valid_ids)} valid documents in MongoDB: {valid_ids}")
    
    collection_name = "knowledge_base"
    
    try:
        # Check if collection exists
        collections = qdrant_client.get_collections().collections
        if not any(c.name == collection_name for c in collections):
            logger.info("Qdrant collection does not exist. No cleanup needed.")
            return

        # 2. Scroll and identify orphaned vector points
        offset = None
        orphaned_point_ids = []
        
        while True:
            scroll_result = qdrant_client.scroll(
                collection_name=collection_name,
                limit=100,
                with_payload=True,
                with_vectors=False,
                offset=offset
            )
            points, next_offset = scroll_result
            
            for point in points:
                doc_id = point.payload.get("document_id")
                if doc_id not in valid_ids:
                    logger.info(f"Orphaned vector chunk found: Point ID: {point.id}, Payload Doc ID: {doc_id}, File: {point.payload.get('filename')}")
                    orphaned_point_ids.append(point.id)
            
            if next_offset is None:
                break
            offset = next_offset
            
        # 3. Delete orphaned points
        if orphaned_point_ids:
            logger.info(f"Deleting {len(orphaned_point_ids)} orphaned vectors from Qdrant...")
            qdrant_client.delete(
                collection_name=collection_name,
                points_selector=models.PointIdsList(points=orphaned_point_ids)
            )
            logger.info("Orphaned vectors cleaned successfully.")
        else:
            logger.info("No orphaned vectors found in Qdrant.")
            
    except Exception as e:
        logger.error(f"Failed to run Qdrant cleanup: {e}")

if __name__ == "__main__":
    cleanup()
