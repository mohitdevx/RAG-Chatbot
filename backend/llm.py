import logging
import threading
import json
import requests
from typing import Iterator, List, Dict
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
import torch
from config import settings

logger = logging.getLogger(__name__)

class LLMService:
    def __init__(self):
        self.model_id = settings.LLM_MODEL_ID
        self._tokenizer = None
        self._model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"LLM Service initialized. Selected device: {self.device}")

    def load_model(self):
        """Loads tokenizer and model from local cache or HuggingFace."""
        if getattr(settings, "LLM_MODE", "local") in ["nvidia", "gemini"]:
            return
            
        if self._model is not None:
            return
            
        logger.info(f"Loading LLM model: {self.model_id} on {self.device}")
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, 
                cache_dir=settings.HF_HOME,
                trust_remote_code=True
            )
            
            # Load model in float16 for GPU or default for CPU
            torch_dtype = torch.float16 if self.device == "cuda" else torch.float32
            
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                cache_dir=settings.HF_HOME,
                torch_dtype=torch_dtype,
                device_map="auto" if self.device == "cuda" else None,
                trust_remote_code=True
            )
            
            logger.info("LLM model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load LLM model: {e}")
            raise e

    @property
    def tokenizer(self):
        self.load_model()
        return self._tokenizer

    @property
    def model(self):
        self.load_model()
        return self._model

    def format_prompt(self, query: str, contexts: List[str], history: List[Dict[str, str]]) -> str:
        """
        Formats the chat template using Qwen-Instruct format.
        Differentiates between RAG mode (when context is available) and General Chat mode.
        """
        if contexts:
            context_str = "\n\n".join([f"--- Source Chunk ---\n{ctx}" for ctx in contexts])
            system_content = (
                "You are H4X, a friendly, precise, and helpful AI assistant.\n"
                "You have access to retrieved source document contexts below to help answer questions about the documents.\n\n"
                "Follow these guidelines:\n"
                "1. If the user's question is asking about the documents, files, or data, answer using the Context below. Identify specific matching records, retrieve all details (such as Bedrooms, Age, Distance, Price, Salary) exactly as they appear in the Context, and do not make up details. If the Context does not contain the answer to a document-related query, state that the information is not found in the documents.\n"
                "2. If the user's question is a greeting, general knowledge query, code request, or general conversation that has no relation to the documents, ignore the Context and chat/answer normally using your general knowledge. Do not say 'the information is not found in the documents' for general questions.\n\n"
                f"Context:\n{context_str}"
            )
        else:
            system_content = (
                "You are H4X, a friendly, precise, and helpful AI assistant.\n"
                "No specific document context is retrieved for this query. Answer the user's query directly and conversationally using your general knowledge."
            )
        
        # Build chat messages array
        messages = [
            {"role": "system", "content": system_content}
        ]
        
        # Add conversation history (last 6 messages to prevent context overflow in a 0.5B model)
        for msg in history[-6:]:
            messages.append({"role": msg["role"], "content": msg["content"]})
            
        # Add the current user query
        messages.append({"role": "user", "content": query})
        
        # Qwen-2.5-Instruct tokenizer supports apply_chat_template
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

    def generate_stream(self, query: str, contexts: List[str], history: List[Dict[str, str]], llm_mode: str = None) -> Iterator[str]:
        """
        Generates token response stream. Supports both local and external NVIDIA/Gemini models.
        With graceful fallback to the local model when external APIs fail.
        """
        mode = llm_mode or getattr(settings, "LLM_MODE", "local")
        if mode == "nvidia":
            try:
                yield from self.generate_stream_nvidia(query, contexts, history)
                return
            except Exception as e:
                logger.error(f"NVIDIA API failed, falling back to local model: {e}")
                yield f"\n\n*(System Note: NVIDIA API failed ({str(e)}). Falling back to local Qwen model...)*\n\n"
                mode = "local"
        elif mode == "gemini":
            try:
                yield from self.generate_stream_gemini(query, contexts, history)
                return
            except Exception as e:
                logger.error(f"Gemini API failed, falling back to local model: {e}")
                yield f"\n\n*(System Note: Gemini API failed ({str(e)}). Falling back to local Qwen model...)*\n\n"
                mode = "local"

        if mode == "local":
            try:
                # Ensure model is loaded
                self.load_model()
                
                prompt_text = self.format_prompt(query, contexts, history)
                
                inputs = self.tokenizer([prompt_text], return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                streamer = TextIteratorStreamer(
                    self.tokenizer, 
                    skip_prompt=True, 
                    skip_special_tokens=True
                )
                
                generation_kwargs = dict(
                    **inputs,
                    streamer=streamer,
                    max_new_tokens=512,
                    do_sample=False  # Greedy decoding for high-fidelity exact copy
                )
                
                # Run generation in a separate thread to prevent blocking the async event loop
                thread = threading.Thread(target=self.model.generate, kwargs=generation_kwargs)
                thread.start()
                
                for new_text in streamer:
                    # Yield tokens as they are generated
                    yield new_text
                    
            except Exception as e:
                logger.error(f"Error during streaming generation: {e}")
                yield f"Error: Unable to generate response. {str(e)}"

    def generate_stream_nvidia(self, query: str, contexts: List[str], history: List[Dict[str, str]]) -> Iterator[str]:
        """
        Streams response from the external NVIDIA Model API using the OpenAI-compatible completions endpoint.
        """
        logger.info(f"Generating response using NVIDIA model: {settings.NVIDIA_MODEL}")
        
        try:
            # Differentiates between RAG mode (when context is available) and General Chat mode.
            if contexts:
                context_str = "\n\n".join([f"--- Source Chunk ---\n{ctx}" for ctx in contexts])
                system_content = (
                    "You are H4X, a friendly, precise, and helpful AI assistant.\n"
                    "You have access to retrieved source document contexts below to help answer questions about the documents.\n\n"
                    "Follow these guidelines:\n"
                    "1. If the user's question is asking about the documents, files, or data, answer using the Context below. Identify specific matching records, retrieve all details (such as Bedrooms, Age, Distance, Price, Salary) exactly as they appear in the Context, and do not make up details. If the Context does not contain the answer to a document-related query, state that the information is not found in the documents.\n"
                    "2. If the user's question is a greeting, general knowledge query, code request, or general conversation that has no relation to the documents, ignore the Context and chat/answer normally using your general knowledge. Do not say 'the information is not found in the documents' for general questions.\n\n"
                    f"Context:\n{context_str}"
                )
            else:
                system_content = (
                    "You are H4X, a friendly, precise, and helpful AI assistant.\n"
                    "No specific document context is retrieved for this query. Answer the user's query directly and conversationally using your general knowledge."
                )

            # Build messages array in standard format
            messages = [
                {"role": "system", "content": system_content}
            ]
            
            # Add conversation history (up to 20 messages for NVIDIA model context window)
            for msg in history[-20:]:
                messages.append({"role": msg["role"], "content": msg["content"]})
                
            # Add current user query
            messages.append({"role": "user", "content": query})

            # Check for API Key
            if not settings.NVIDIA_API_KEY:
                raise ValueError("NVIDIA_API_KEY is not set in environment or .env file.")

            url = "https://integrate.api.nvidia.com/v1/chat/completions"
            headers = {
                "Authorization": f"Bearer {settings.NVIDIA_API_KEY}",
                "Content-Type": "application/json",
                "Accept": "text/event-stream"
            }
            payload = {
                "model": settings.NVIDIA_MODEL,
                "messages": messages,
                "stream": True,
                "temperature": 1.0,
                "top_p": 0.95,
                "max_tokens": 16384,
                "seed": 42
            }

            response = requests.post(url, headers=headers, json=payload, stream=True, timeout=120)
            response.raise_for_status()

            in_thinking = False
            thinking_started = False

            for line in response.iter_lines():
                if line:
                    decoded_line = line.decode('utf-8')
                    if decoded_line.startswith("data: "):
                        data_content = decoded_line[6:].strip()
                        if data_content == "[DONE]":
                            break
                        try:
                            data_json = json.loads(data_content)
                            delta = data_json.get("choices", [{}])[0].get("delta", {})
                            
                            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                            content = delta.get("content")
                            
                            if reasoning:
                                if not thinking_started:
                                    yield "<think>"
                                    thinking_started = True
                                    in_thinking = True
                                yield reasoning
                            elif content:
                                if in_thinking:
                                    yield "</think>"
                                    in_thinking = False
                                yield content
                        except Exception:
                            pass
            
            if in_thinking:
                yield "</think>"
                            
        except Exception as e:
            logger.error(f"Error during NVIDIA streaming generation: {e}")
            raise e

    def generate_stream_gemini(self, query: str, contexts: List[str], history: List[Dict[str, str]]) -> Iterator[str]:
        """
        Streams response from the external Google Gemini API using its OpenAI-compatible completions endpoint.
        """
        logger.info(f"Generating response using Gemini model: {settings.GEMINI_MODEL}")
        
        try:
            # Differentiates between RAG mode (when context is available) and General Chat mode.
            if contexts:
                context_str = "\n\n".join([f"--- Source Chunk ---\n{ctx}" for ctx in contexts])
                system_content = (
                    "You are H4X, a friendly, precise, and helpful AI assistant.\n"
                    "You have access to retrieved source document contexts below to help answer questions about the documents.\n\n"
                    "Follow these guidelines:\n"
                    "1. If the user's question is asking about the documents, files, or data, answer using the Context below. Identify specific matching records, retrieve all details (such as Bedrooms, Age, Distance, Price, Salary) exactly as they appear in the Context, and do not make up details. If the Context does not contain the answer to a document-related query, state that the information is not found in the documents.\n"
                    "2. If the user's question is a greeting, general knowledge query, code request, or general conversation that has no relation to the documents, ignore the Context and chat/answer normally using your general knowledge. Do not say 'the information is not found in the documents' for general questions.\n\n"
                    f"Context:\n{context_str}"
                )
            else:
                system_content = (
                    "You are H4X, a friendly, precise, and helpful AI assistant.\n"
                    "No specific document context is retrieved for this query. Answer the user's query directly and conversationally using your general knowledge."
                )

            # Build messages array in standard format
            messages = [
                {"role": "system", "content": system_content}
            ]
            
            # Add conversation history (up to 20 messages for Gemini model context window)
            for msg in history[-20:]:
                messages.append({"role": msg["role"], "content": msg["content"]})
                
            # Add current user query
            messages.append({"role": "user", "content": query})

            # Check for API Key
            if not settings.GEMINI_API_KEY:
                raise ValueError("GEMINI_API_KEY is not set in environment or .env file.")

            url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
            headers = {
                "Authorization": f"Bearer {settings.GEMINI_API_KEY}",
                "Content-Type": "application/json"
            }
            payload = {
                "model": settings.GEMINI_MODEL,
                "messages": messages,
                "stream": True,
                "temperature": 1.0,
                "max_tokens": 16384
            }

            response = requests.post(url, headers=headers, json=payload, stream=True, timeout=120)
            response.raise_for_status()

            in_thinking = False
            thinking_started = False

            for line in response.iter_lines():
                if line:
                    decoded_line = line.decode('utf-8')
                    if decoded_line.startswith("data: "):
                        data_content = decoded_line[6:].strip()
                        if data_content == "[DONE]":
                            break
                        try:
                            data_json = json.loads(data_content)
                            delta = data_json.get("choices", [{}])[0].get("delta", {})
                            
                            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                            content = delta.get("content")
                            
                            if reasoning:
                                if not thinking_started:
                                    yield "<think>"
                                    thinking_started = True
                                    in_thinking = True
                                yield reasoning
                            elif content:
                                if in_thinking:
                                    yield "</think>"
                                    in_thinking = False
                                yield content
                        except Exception:
                            pass
            
            if in_thinking:
                yield "</think>"
                            
        except Exception as e:
            logger.error(f"Error during Gemini streaming generation: {e}")
            raise e

# Singleton instance
llm_service = LLMService()
