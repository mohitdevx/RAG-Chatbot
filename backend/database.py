import logging
from pymongo import MongoClient
import redis
from config import settings

logger = logging.getLogger(__name__)

_mongo_client = None
_db = None
_redis_client = None

def get_db():
    global _mongo_client, _db
    if _db is not None:
        try:
            # Check connection is still alive
            _mongo_client.admin.command('ping')
            return _db
        except Exception:
            logger.warning("MongoDB connection lost, resetting client...")
            _db = None
            _mongo_client = None

    try:
        _mongo_client = MongoClient(settings.MONGODB_URI, serverSelectionTimeoutMS=2000)
        _mongo_client.admin.command('ping')
        _db = _mongo_client.get_default_database()
        logger.info("Successfully connected to MongoDB")
        return _db
    except Exception as e:
        logger.error(f"Failed to connect to MongoDB: {e}")
        return None

def get_redis():
    global _redis_client
    if _redis_client is not None:
        try:
            _redis_client.ping()
            return _redis_client
        except Exception:
            logger.warning("Redis connection lost, resetting client...")
            _redis_client = None

    try:
        _redis_client = redis.Redis.from_url(settings.REDIS_URL, decode_responses=True, socket_connect_timeout=2)
        _redis_client.ping()
        logger.info("Successfully connected to Redis")
        return _redis_client
    except Exception as e:
        logger.error(f"Failed to connect to Redis: {e}")
        return None
