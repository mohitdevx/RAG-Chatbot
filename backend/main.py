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
import hashlib
import secrets
import hmac
import time
import base64
from fastapi import Header

SECRET_KEY = "rag-chatbot-super-secret-signing-key"

def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    hashed = hashlib.sha256((password + salt).encode('utf-8')).hexdigest()
    return f"{salt}:{hashed}"

def verify_password(password: str, hashed_password: str) -> bool:
    try:
        salt, hashed = hashed_password.split(":")
        check = hashlib.sha256((password + salt).encode('utf-8')).hexdigest()
        return hmac.compare_digest(check, hashed)
    except Exception:
        return False

def create_access_token(data: dict, expires_in: int = 86400) -> str:
    payload = data.copy()
    payload["exp"] = int(time.time()) + expires_in
    payload_bytes = json.dumps(payload).encode('utf-8')
    payload_b64 = base64.urlsafe_b64encode(payload_bytes).decode('utf-8').rstrip('=')
    signature = hmac.new(SECRET_KEY.encode('utf-8'), payload_b64.encode('utf-8'), hashlib.sha256).hexdigest()
    return f"{payload_b64}.{signature}"

def decode_access_token(token: str) -> Optional[dict]:
    try:
        parts = token.split(".")
        if len(parts) != 2:
            return None
        payload_b64, signature = parts
        expected_sig = hmac.new(SECRET_KEY.encode('utf-8'), payload_b64.encode('utf-8'), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected_sig, signature):
            return None
        padding = '=' * (4 - len(payload_b64) % 4)
        payload_bytes = base64.urlsafe_b64decode(payload_b64 + padding)
        payload = json.loads(payload_bytes.decode('utf-8'))
        if payload.get("exp", 0) < time.time():
            return None
        return payload
    except Exception:
        return None

async def get_current_user(authorization: Optional[str] = Header(None)):
    if not authorization:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        parts = authorization.split(" ")
        if len(parts) != 2 or parts[0].lower() != "bearer":
            raise HTTPException(status_code=401, detail="Invalid authorization header format")
        token = parts[1]
        payload = decode_access_token(token)
        if not payload:
            raise HTTPException(status_code=401, detail="Token is invalid or expired")
        return payload
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid token")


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
    llm_mode: Optional[str] = None

class UpdateSessionRequest(BaseModel):
    title: str

class TruncateSessionRequest(BaseModel):
    message_index: int

class UserRegister(BaseModel):
    email: str
    password: str
    fullname: str

class UserLogin(BaseModel):
    email: str
    password: str

class UpdateProfileRequest(BaseModel):
    fullname: Optional[str] = None
    current_password: Optional[str] = None
    new_password: Optional[str] = None



# Background Task for parsing, chunking, and embedding
def process_and_index_document(doc_id: str, filename: str, file_bytes: bytes):
    db = get_db()
    try:
        logger.info(f"Background processing started for document: {filename} ({doc_id})")
        
        # 1. Process and chunk the document
        chunks = process_document(filename, file_bytes)
        
        if not chunks:
            raise ValueError("No text content could be extracted from document.")
            
        # Get username from MongoDB metadata
        username = "anonymous"
        if db is not None:
            doc = db.documents.find_one({"_id": ObjectId(doc_id)})
            if doc:
                username = doc.get("username", "anonymous")

        # 2. Add chunks to vector database
        success = vector_store.add_chunks(doc_id, filename, chunks, username)
        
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
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user)
):
    db = get_db()
    if db is None:
        raise HTTPException(status_code=500, detail="Database connection not available")
        
    username = current_user["sub"]
    file_bytes = await file.read()
    filename = file.filename
    size_bytes = len(file_bytes)
    
    # Check if a document with the same filename already exists to prevent duplicate chunks in Qdrant and metadata entries
    existing_doc = db.documents.find_one({"filename": filename, "username": username})
    if existing_doc:
        logger.info(f"Overwriting existing document for user {username}: {filename} (ID: {existing_doc['_id']})")
        # Delete old document's chunks from Qdrant
        vector_store.delete_document_chunks(str(existing_doc["_id"]))
        # Delete old document's metadata entry from MongoDB
        db.documents.delete_one({"_id": existing_doc["_id"]})
        
    # Save document entry with status "processing"
    doc_metadata = {
        "username": username,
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
async def list_documents(current_user: dict = Depends(get_current_user)):
    db = get_db()
    if db is None:
        return []
        
    username = current_user["sub"]
    documents = []
    cursor = db.documents.find({"username": username}).sort("uploaded_at", -1)
    for doc in cursor:
        doc["id"] = str(doc["_id"])
        del doc["_id"]
        documents.append(doc)
    return documents

@app.delete("/api/documents/{document_id}")
async def delete_document(document_id: str, current_user: dict = Depends(get_current_user)):
    db = get_db()
    if db is None:
        raise HTTPException(status_code=500, detail="Database connection not available")
        
    username = current_user["sub"]
    # Check if doc exists
    doc = db.documents.find_one({"_id": ObjectId(document_id), "username": username})
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found or unauthorized")
        
    # 1. Delete chunks from Qdrant
    qdrant_deleted = vector_store.delete_document_chunks(document_id)
    if not qdrant_deleted:
        logger.warning(f"Could not delete Qdrant chunks for document {document_id}")
        
    # 2. Delete document entry from MongoDB
    db.documents.delete_one({"_id": ObjectId(document_id)})
    
    return {"message": "Document and associated chunks deleted successfully"}

@app.post("/api/register")
async def register(user: UserRegister):
    db = get_db()
    if db is None:
        raise HTTPException(status_code=500, detail="Database connection not available")
        
    existing_user = db.users.find_one({"email": user.email})
    if existing_user:
        raise HTTPException(status_code=400, detail="Email already exists")
        
    hashed = hash_password(user.password)
    new_user = {
        "email": user.email,
        "username": user.email, # fallback
        "password": hashed,
        "fullname": user.fullname,
        "created_at": datetime.utcnow()
    }
    db.users.insert_one(new_user)
    return {"message": "User registered successfully"}

@app.post("/api/login")
async def login(user: UserLogin):
    db = get_db()
    if db is None:
        raise HTTPException(status_code=500, detail="Database connection not available")
        
    db_user = db.users.find_one({"email": user.email})
    if not db_user or not verify_password(user.password, db_user["password"]):
        raise HTTPException(status_code=401, detail="Invalid email or password")
        
    token = create_access_token({"sub": user.email})
    return {
        "access_token": token,
        "token_type": "bearer",
        "email": user.email,
        "fullname": db_user.get("fullname", user.email)
    }

@app.get("/api/me")
async def get_me(current_user: dict = Depends(get_current_user)):
    db = get_db()
    if db is None:
        raise HTTPException(status_code=500, detail="Database connection not available")
    db_user = db.users.find_one({"email": current_user["sub"]})
    fullname = db_user.get("fullname", current_user["sub"]) if db_user else current_user["sub"]
    return {"email": current_user["sub"], "fullname": fullname}

@app.patch("/api/users/profile")
async def update_profile(request: UpdateProfileRequest, current_user: dict = Depends(get_current_user)):
    db = get_db()
    if db is None:
        raise HTTPException(status_code=500, detail="Database connection not available")
        
    email = current_user["sub"]
    db_user = db.users.find_one({"email": email})
    if not db_user:
        raise HTTPException(status_code=404, detail="User not found")
        
    update_fields = {}
    if request.fullname is not None:
        if not request.fullname.strip():
            raise HTTPException(status_code=400, detail="Fullname cannot be empty")
        update_fields["fullname"] = request.fullname.strip()
        
    if request.new_password is not None:
        if not request.current_password:
            raise HTTPException(status_code=400, detail="Current password is required to change password")
        if not verify_password(request.current_password, db_user["password"]):
            raise HTTPException(status_code=400, detail="Incorrect current password")
        if len(request.new_password) < 6:
            raise HTTPException(status_code=400, detail="New password must be at least 6 characters long")
        update_fields["password"] = hash_password(request.new_password)
        
    if not update_fields:
        return {"message": "No changes made"}
        
    db.users.update_one({"email": email}, {"$set": update_fields})
    return {"message": "Profile updated successfully"}

@app.get("/api/sessions")
async def list_sessions(current_user: dict = Depends(get_current_user)):
    db = get_db()
    if db is None:
        return []
        
    username = current_user["sub"]
    sessions = []
    cursor = db.chat_sessions.find({"username": username}).sort("updated_at", -1)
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
async def get_session(session_id: str, current_user: dict = Depends(get_current_user)):
    db = get_db()
    if db is None:
        raise HTTPException(status_code=500, detail="Database connection not available")
        
    username = current_user["sub"]
    try:
        session = db.chat_sessions.find_one({"_id": ObjectId(session_id), "username": username})
    except Exception:
        # Check if query is string instead of ObjectId
        session = db.chat_sessions.find_one({"session_id": session_id, "username": username})
        
    if not session:
        # Create session if it doesn't exist yet (for custom user session IDs)
        new_session = {
            "session_id": session_id,
            "username": username,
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
async def delete_session(session_id: str, current_user: dict = Depends(get_current_user)):
    db = get_db()
    if db is None:
        raise HTTPException(status_code=500, detail="Database connection not available")
        
    username = current_user["sub"]
    try:
        db.chat_sessions.delete_one({"_id": ObjectId(session_id), "username": username})
    except Exception:
        db.chat_sessions.delete_one({"session_id": session_id, "username": username})
        
    return {"message": "Session history deleted successfully"}

@app.patch("/api/sessions/{session_id}")
async def update_session(session_id: str, request: UpdateSessionRequest, current_user: dict = Depends(get_current_user)):
    db = get_db()
    if db is None:
        raise HTTPException(status_code=500, detail="Database connection not available")
        
    username = current_user["sub"]
    try:
        db.chat_sessions.update_one(
            {"_id": ObjectId(session_id), "username": username},
            {"$set": {"title": request.title, "updated_at": datetime.utcnow()}}
        )
    except Exception:
        db.chat_sessions.update_one(
            {"session_id": session_id, "username": username},
            {"$set": {"title": request.title, "updated_at": datetime.utcnow()}}
        )
        
    return {"message": "Session updated successfully"}

@app.post("/api/sessions/{session_id}/truncate")
async def truncate_session(session_id: str, request: TruncateSessionRequest, current_user: dict = Depends(get_current_user)):
    db = get_db()
    if db is None:
        raise HTTPException(status_code=500, detail="Database connection not available")
        
    username = current_user["sub"]
    try:
        session = db.chat_sessions.find_one({"_id": ObjectId(session_id), "username": username})
    except Exception:
        session = db.chat_sessions.find_one({"session_id": session_id, "username": username})
        
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
        
    messages = session.get("messages", [])
    truncated_messages = messages[:request.message_index]
    
    try:
        db.chat_sessions.update_one(
            {"_id": ObjectId(session_id), "username": username},
            {"$set": {"messages": truncated_messages, "updated_at": datetime.utcnow()}}
        )
    except Exception:
        db.chat_sessions.update_one(
            {"session_id": session_id, "username": username},
            {"$set": {"messages": truncated_messages, "updated_at": datetime.utcnow()}}
        )
        
    return {"message": "Session history truncated successfully"}

@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest, current_user: dict = Depends(get_current_user)):
    db = get_db()
    if db is None:
        raise HTTPException(status_code=500, detail="Database connection not available")
        
    username = current_user["sub"]
    session_id = request.session_id
    if not session_id:
        # Create a new session
        new_session = {
            "username": username,
            "messages": [],
            "created_at": datetime.utcnow(),
            "updated_at": datetime.utcnow()
        }
        res = db.chat_sessions.insert_one(new_session)
        session_id = str(res.inserted_id)
        
    # Get session history
    session = None
    try:
        session = db.chat_sessions.find_one({"_id": ObjectId(session_id), "username": username})
    except Exception:
        session = db.chat_sessions.find_one({"session_id": session_id, "username": username})
        
    history = []
    if session:
        history = session.get("messages", [])
        
    # 1. Search vector database for context
    sources = vector_store.search(request.message, username=username, limit=3, score_threshold=0.40)
    contexts = [src["text"] for src in sources]
    
    # Create an asyncio queue to pass tokens between the generator thread and the event loop
    queue = asyncio.Queue()
    loop = asyncio.get_running_loop()
    
    # Thread worker that consumes the synchronous generator
    def thread_worker():
        try:
            llm_mode = request.llm_mode or settings.LLM_MODE
            for token in llm_service.generate_stream(request.message, contexts, history, llm_mode=llm_mode):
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
                {"_id": ObjectId(session_id), "username": username},
                {
                    "$push": {"messages": {"$each": new_messages}},
                    "$set": set_payload
                }
            )
        except Exception:
            db.chat_sessions.update_one(
                {"session_id": session_id, "username": username},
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
            llm_mode = request_data.get("llm_mode") or settings.LLM_MODE
            for token in llm_service.generate_stream(message, contexts, history, llm_mode=llm_mode):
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

@app.get("/api/config")
async def get_config():
    return {
        "llm_mode": settings.LLM_MODE,
        "llm_model_id": settings.LLM_MODEL_ID,
        "nvidia_model": settings.NVIDIA_MODEL,
        "gemini_model": settings.GEMINI_MODEL
    }
