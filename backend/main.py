import json
import logging
import asyncio
from typing import List, Optional
from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks, HTTPException, Depends, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from bson import ObjectId
from datetime import datetime

# Import local services
from config import settings
from database import get_db, get_redis
from vector_store import vector_store
from document_processor import process_document
from llm import llm_service

# Configure logger
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("main")

app = FastAPI(
    title="RAG Chatbot Backend",
    description="FastAPI Backend for local custom knowledge-based AI Chatbot running Qwen-0.5B.",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Startup event
@app.on_event("startup")
async def startup_event():
    logger.info("Starting up RAG Chatbot Backend...")
    db = get_db()
    if db is None:
        logger.warning("MongoDB connection is not available! Some features will be disabled.")
    redis_client = get_redis()
    if redis_client is None:
        logger.warning("Redis connection is not available! Caching features will be disabled.")
    
    # Warm up embedding model to avoid lag on first user upload/query
    try:
        logger.info("Initializing embedding model encoder...")
        _ = vector_store.encoder
        logger.info("Embedding model is ready.")
    except Exception as e:
        logger.error(f"Failed to pre-load embedding model: {e}")

# Pydantic Schemas
class ChatMessage(BaseModel):
    role: str # 'user' or 'assistant'
    content: str
    timestamp: datetime = datetime.now()

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None

class UpdateSessionRequest(BaseModel):
    title: str

# Background Task for parsing, chunking, and embedding
def process_and_index_document(doc_id: str, filename: str, file_bytes: bytes):
    db = get_db()
    try:
        logger.info(f"Background processing started for document: {filename} ({doc_id})")
        
        # 1. Process and chunk the document
        chunks = process_document(filename, file_bytes)
        
        if not chunks:
            raise ValueError("No text content could be extracted from document.")
            
        # 2. Add chunks to vector database
        success = vector_store.add_chunks(doc_id, filename, chunks)
        
        if not success:
            raise ValueError("Failed to index chunks in vector store.")
            
        # 3. Update MongoDB status
        if db is not None:
            db.documents.update_one(
                {"_id": ObjectId(doc_id)},
                {
                    "$set": {
                        "status": "completed",
                        "total_chunks": len(chunks),
                        "processed_at": datetime.utcnow()
                    }
                }
            )
        logger.info(f"Successfully processed and indexed document: {filename}")
        
    except Exception as e:
        logger.error(f"Error processing document {filename}: {e}")
        if db is not None:
            db.documents.update_one(
                {"_id": ObjectId(doc_id)},
                {
                    "$set": {
                        "status": "failed",
                        "error_message": str(e),
                        "processed_at": datetime.utcnow()
                    }
                }
            )

@app.post("/api/upload")
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    db = get_db()
    if db is None:
        raise HTTPException(status_code=500, detail="Database connection not available")
        
    # Read file contents
    file_bytes = await file.read()
    filename = file.filename
    size_bytes = len(file_bytes)
    
    # Check if a document with the same filename already exists to prevent duplicate chunks in Qdrant and metadata entries
    existing_doc = db.documents.find_one({"filename": filename})
    if existing_doc:
        logger.info(f"Overwriting existing document: {filename} (ID: {existing_doc['_id']})")
        # Delete old document's chunks from Qdrant
        vector_store.delete_document_chunks(str(existing_doc["_id"]))
        # Delete old document's metadata entry from MongoDB
        db.documents.delete_one({"_id": existing_doc["_id"]})
        
    # Save document entry with status "processing"
    doc_metadata = {
        "filename": filename,
        "size_bytes": size_bytes,
        "status": "processing",
        "total_chunks": 0,
        "uploaded_at": datetime.utcnow(),
        "error_message": None
    }
    
    insert_result = db.documents.insert_one(doc_metadata)
    doc_id = str(insert_result.inserted_id)
    
    # Run processing asynchronously
    background_tasks.add_task(process_and_index_document, doc_id, filename, file_bytes)
    
    return {
        "message": "File uploaded and processing started.",
        "document_id": doc_id,
        "filename": filename,
        "status": "processing"
    }

@app.get("/api/documents")
async def list_documents():
    db = get_db()
    if db is None:
        return []
        
    documents = []
    cursor = db.documents.find().sort("uploaded_at", -1)
    for doc in cursor:
        doc["id"] = str(doc["_id"])
        del doc["_id"]
        documents.append(doc)
    return documents

@app.delete("/api/documents/{document_id}")
async def delete_document(document_id: str):
    db = get_db()
    if db is None:
        raise HTTPException(status_code=500, detail="Database connection not available")
        
    # Check if doc exists
    doc = db.documents.find_one({"_id": ObjectId(document_id)})
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
        
    # 1. Delete chunks from Qdrant
    qdrant_deleted = vector_store.delete_document_chunks(document_id)
    if not qdrant_deleted:
        logger.warning(f"Could not delete Qdrant chunks for document {document_id}")
        
    # 2. Delete document entry from MongoDB
    db.documents.delete_one({"_id": ObjectId(document_id)})
    
    return {"message": "Document and associated chunks deleted successfully"}

@app.get("/api/sessions")
async def list_sessions():
    db = get_db()
    if db is None:
        return []
        
    sessions = []
    cursor = db.chat_sessions.find().sort("updated_at", -1)
    for session in cursor:
        session["id"] = str(session["_id"])
        del session["_id"]
        # Include last message preview if available
        messages = session.get("messages", [])
        session["last_message"] = messages[-1]["content"] if messages else "No messages"
        
        # Determine standard title
        if "title" not in session or not session["title"]:
            first_user_msg = "New Chat"
            for m in messages:
                if m.get("role") == "user":
                    first_user_msg = m.get("content", "New Chat")
                    break
            session["title"] = first_user_msg
            
        sessions.append(session)
    return sessions

@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str):
    db = get_db()
    if db is None:
        raise HTTPException(status_code=500, detail="Database connection not available")
        
    try:
        session = db.chat_sessions.find_one({"_id": ObjectId(session_id)})
    except Exception:
        # Check if query is string instead of ObjectId
        session = db.chat_sessions.find_one({"session_id": session_id})
        
    if not session:
        # Create session if it doesn't exist yet (for custom user session IDs)
        new_session = {
            "session_id": session_id,
            "messages": [],
            "created_at": datetime.utcnow(),
            "updated_at": datetime.utcnow()
        }
        db.chat_sessions.insert_one(new_session)
        return {"session_id": session_id, "messages": []}
        
    session["id"] = str(session["_id"])
    del session["_id"]
    return session

@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str):
    db = get_db()
    if db is None:
        raise HTTPException(status_code=500, detail="Database connection not available")
        
    try:
        db.chat_sessions.delete_one({"_id": ObjectId(session_id)})
    except Exception:
        db.chat_sessions.delete_one({"session_id": session_id})
        
    return {"message": "Session history deleted successfully"}

@app.patch("/api/sessions/{session_id}")
async def update_session(session_id: str, request: UpdateSessionRequest):
    db = get_db()
    if db is None:
        raise HTTPException(status_code=500, detail="Database connection not available")
        
    try:
        db.chat_sessions.update_one(
            {"_id": ObjectId(session_id)},
            {"$set": {"title": request.title, "updated_at": datetime.utcnow()}}
        )
    except Exception:
        db.chat_sessions.update_one(
            {"session_id": session_id},
            {"$set": {"title": request.title, "updated_at": datetime.utcnow()}}
        )
        
    return {"message": "Session updated successfully"}

@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    db = get_db()
    if db is None:
        raise HTTPException(status_code=500, detail="Database connection not available")
        
    session_id = request.session_id
    if not session_id:
        # Create a new session
        new_session = {
            "messages": [],
            "created_at": datetime.utcnow(),
            "updated_at": datetime.utcnow()
        }
        res = db.chat_sessions.insert_one(new_session)
        session_id = str(res.inserted_id)
        
    # Get session history
    session = None
    try:
        session = db.chat_sessions.find_one({"_id": ObjectId(session_id)})
    except Exception:
        session = db.chat_sessions.find_one({"session_id": session_id})
        
    history = []
    if session:
        history = session.get("messages", [])
        
    # 1. Search vector database for context
    sources = vector_store.search(request.message, limit=4, score_threshold=0.55)
    contexts = [src["text"] for src in sources]
    
    # Create an asyncio queue to pass tokens between the generator thread and the event loop
    queue = asyncio.Queue()
    loop = asyncio.get_running_loop()
    
    # Thread worker that consumes the synchronous generator
    def thread_worker():
        try:
            for token in llm_service.generate_stream(request.message, contexts, history):
                loop.call_soon_threadsafe(queue.put_nowait, {"type": "token", "token": token})
        except Exception as e:
            logger.error(f"Error in stream thread worker: {e}")
            loop.call_soon_threadsafe(queue.put_nowait, {"type": "error", "error": str(e)})
        finally:
            # Signal end of stream
            loop.call_soon_threadsafe(queue.put_nowait, None)

    # Launch generation in Starlette's threadpool executor
    loop.run_in_executor(None, thread_worker)
    
    async def event_generator():
        # First send sources to client so UI can show them immediately
        yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"
        await asyncio.sleep(0.01) # Yield to event loop to force flush
        
        full_answer = ""
        while True:
            item = await queue.get()
            if item is None:
                break
                
            if item.get("type") == "error":
                err_msg = item.get("error")
                yield f"data: {json.dumps({'type': 'token', 'token': f' [Error: {err_msg}]'})}\n\n"
                break
                
            token = item.get("token", "")
            full_answer += token
            yield f"data: {json.dumps({'type': 'token', 'token': token})}\n\n"
            # Hand back control to the asyncio event loop to force a socket write/flush
            await asyncio.sleep(0.002)
            
        # Save interaction to DB
        new_messages = [
            {"role": "user", "content": request.message, "timestamp": datetime.utcnow()},
            {"role": "assistant", "content": full_answer, "timestamp": datetime.utcnow()}
        ]
        
        set_payload = {"updated_at": datetime.utcnow()}
        if not session or not session.get("title"):
            set_payload["title"] = request.message

        try:
            db.chat_sessions.update_one(
                {"_id": ObjectId(session_id)},
                {
                    "$push": {"messages": {"$each": new_messages}},
                    "$set": set_payload
                }
            )
        except Exception:
            db.chat_sessions.update_one(
                {"session_id": session_id},
                {
                    "$push": {"messages": {"$each": new_messages}},
                    "$set": set_payload
                }
            )
            
        yield f"data: {json.dumps({'type': 'done', 'session_id': str(session_id)})}\n\n"
        
    return StreamingResponse(event_generator(), media_type="text/event-stream")

@app.websocket("/ws/chat")
async def websocket_chat_endpoint(websocket: WebSocket):
    await websocket.accept()
    db = get_db()
    logger.info("New WebSocket connection accepted")
    
    try:
        while True:
            # Receive query data
            data = await websocket.receive_text()
            request_data = json.loads(data)
            
            message = request_data.get("message", "")
            session_id = request_data.get("session_id", None)
            
            if not message:
                await websocket.send_json({"type": "error", "error": "Message is empty"})
                continue
                
            if db is None:
                await websocket.send_json({"type": "error", "error": "Database connection not available"})
                continue
                
            if not session_id:
                # Create a new session
                new_session = {
                    "messages": [],
                    "created_at": datetime.utcnow(),
                    "updated_at": datetime.utcnow()
                }
                res = db.chat_sessions.insert_one(new_session)
                session_id = str(res.inserted_id)
                
            # Get session message history
            session = None
            try:
                session = db.chat_sessions.find_one({"_id": ObjectId(session_id)})
            except Exception:
                session = db.chat_sessions.find_one({"session_id": session_id})
                
            history = []
            if session:
                history = session.get("messages", [])
                
            # 1. Search vector database for context
            sources = vector_store.search(message, limit=4)
            contexts = [src["text"] for src in sources]
            
            # Send source references first so the UI displays them immediately
            await websocket.send_json({"type": "sources", "sources": sources})
            
            # 2. Generate and stream tokens via WebSocket
            full_answer = ""
            for token in llm_service.generate_stream(message, contexts, history):
                full_answer += token
                await websocket.send_json({"type": "token", "token": token})
                
            # 3. Save the interaction in MongoDB
            new_messages = [
                {"role": "user", "content": message, "timestamp": datetime.utcnow()},
                {"role": "assistant", "content": full_answer, "timestamp": datetime.utcnow()}
            ]
            
            set_payload = {"updated_at": datetime.utcnow()}
            if not session or not session.get("title"):
                set_payload["title"] = message

            try:
                db.chat_sessions.update_one(
                    {"_id": ObjectId(session_id)},
                    {
                        "$push": {"messages": {"$each": new_messages}},
                        "$set": set_payload
                    }
                )
            except Exception:
                db.chat_sessions.update_one(
                    {"session_id": session_id},
                    {
                        "$push": {"messages": {"$each": new_messages}},
                        "$set": set_payload
                    }
                )
                
            # Notify streaming completed and pass session ID
            await websocket.send_json({"type": "done", "session_id": str(session_id)})
            
    except WebSocketDisconnect:
        logger.info("WebSocket connection closed by client")
    except Exception as e:
        logger.error(f"Error in WebSocket handler: {e}")
        try:
            await websocket.send_json({"type": "error", "error": str(e)})
        except Exception:
            pass

# Simple health check endpoint
@app.get("/api/health")
async def health_check():
    db_connected = False
    redis_connected = False
    
    try:
        db = get_db()
        if db is not None:
            db.command('ping')
            db_connected = True
    except Exception:
        pass
        
    try:
        redis_client = get_redis()
        if redis_client is not None:
            redis_client.ping()
            redis_connected = True
    except Exception:
        pass
        
    return {
        "status": "healthy" if db_connected else "unhealthy",
        "mongodb": "connected" if db_connected else "disconnected",
        "redis": "connected" if redis_connected else "disconnected",
        "qdrant": f"connected to {settings.QDRANT_HOST}:{settings.QDRANT_PORT}"
    }
