import csv
import io
import logging
from typing import List, Dict, Any
from pypdf import PdfReader

logger = logging.getLogger(__name__)

def split_text_recursive(text: str, chunk_size: int = 600, chunk_overlap: int = 120) -> List[str]:
    """
    Splits text into chunks using simple recursive character splitting.
    Attempts to split by paragraphs first, then sentences, then spaces.
    """
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        
        # If we are not at the end of the text, look for a separator to split on
        if end < len(text):
            # Try to find a paragraph break
            p_break = text.rfind("\n\n", start + chunk_size // 2, end)
            if p_break != -1:
                end = p_break + 2
            else:
                # Try to find a newline
                n_break = text.rfind("\n", start + chunk_size // 2, end)
                if n_break != -1:
                    end = n_break + 1
                else:
                    # Try to find a space
                    s_break = text.rfind(" ", start + chunk_size // 2, end)
                    if s_break != -1:
                        end = s_break + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
            
        # Move forward, subtracting the overlap
        start = end - chunk_overlap
        if start >= len(text) or end >= len(text):
            break
            
    return chunks

def process_pdf(file_bytes: bytes) -> str:
    """Extracts text from PDF bytes."""
    reader = PdfReader(io.BytesIO(file_bytes))
    text_content = []
    for i, page in enumerate(reader.pages):
        page_text = page.extract_text()
        if page_text:
            text_content.append(page_text)
    return "\n\n".join(text_content)

def process_csv(file_bytes: bytes) -> List[str]:
    """
    Converts CSV rows into clean textual representations.
    e.g., 'Row 1: Header1 = value1, Header2 = value2'
    This format is much easier for an embedding model and LLM to parse than raw text.
    """
    text_data = file_bytes.decode('utf-8', errors='ignore')
    csv_reader = csv.reader(io.StringIO(text_data))
    
    try:
        headers = next(csv_reader)
    except StopIteration:
        return []
        
    headers = [h.strip() for h in headers]
    row_texts = []
    
    for row_idx, row in enumerate(csv_reader):
        if not row:
            continue
        row_cells = []
        for col_idx, cell in enumerate(row):
            header = headers[col_idx] if col_idx < len(headers) else f"Column_{col_idx}"
            row_cells.append(f"{header}: {cell.strip()}")
        row_text = f"Row {row_idx + 1}: {', '.join(row_cells)}"
        row_texts.append(row_text)
        
    return row_texts

def process_document(filename: str, file_bytes: bytes) -> List[Dict[str, Any]]:
    """
    Main entry point to parse a document and chunk it.
    Returns a list of dicts: [{'text': str, 'chunk_index': int}]
    """
    ext = filename.split('.')[-1].lower()
    chunks = []
    
    try:
        if ext == 'pdf':
            full_text = process_pdf(file_bytes)
            text_chunks = split_text_recursive(full_text)
            chunks = [{"text": chunk, "chunk_index": idx} for idx, chunk in enumerate(text_chunks)]
            
        elif ext == 'csv':
            row_chunks = process_csv(file_bytes)
            # Group rows if they are short, or just return them as individual chunks.
            # Usually grouping 3-5 rows helps preserve neighborhood, or single rows if detailed.
            # Let's group rows into chunks of ~500 chars to avoid too many small points
            current_chunk = []
            current_len = 0
            chunk_idx = 0
            
            for row_text in row_chunks:
                if current_len + len(row_text) > 600 and current_chunk:
                    chunks.append({
                        "text": "\n".join(current_chunk),
                        "chunk_index": chunk_idx
                    })
                    chunk_idx += 1
                    current_chunk = []
                    current_len = 0
                current_chunk.append(row_text)
                current_len += len(row_text)
                
            if current_chunk:
                chunks.append({
                    "text": "\n".join(current_chunk),
                    "chunk_index": chunk_idx
                })
                
        else: # Default to plain text parser (txt, md, log, etc.)
            full_text = file_bytes.decode('utf-8', errors='ignore')
            text_chunks = split_text_recursive(full_text)
            chunks = [{"text": chunk, "chunk_index": idx} for idx, chunk in enumerate(text_chunks)]
            
        logger.info(f"Processed {filename}: created {len(chunks)} chunks.")
        return chunks
    except Exception as e:
        logger.error(f"Error processing document {filename}: {e}")
        raise e
