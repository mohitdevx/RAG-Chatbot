import logging
import threading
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
                "You are H4X, a strict AI assistant that answers questions based ONLY on the Context below.\n"
                "If the answer is not explicitly mentioned in the Context, respond EXACTLY with: 'I cannot find the answer in the provided documents.' Do not make up any facts.\n\n"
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

    def generate_stream(self, query: str, contexts: List[str], history: List[Dict[str, str]]) -> Iterator[str]:
        """
        Generates token response stream using TextIteratorStreamer in a background thread.
        """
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
                do_sample=False  # Greedy decoding for high-fidelity QA and prompt coherence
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

# Singleton instance
llm_service = LLMService()
