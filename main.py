"""
FastAPI Backend for Yotta Chatbot - Updated with better link extraction
"""

from fastapi import FastAPI, HTTPException, Header, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
from contextlib import asynccontextmanager
from datetime import datetime
import uvicorn
import re
import logging
import json
from pathlib import Path
from urllib.parse import unquote, quote
from chatbot import Yotta_Chatbot

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

chatbot_instance: Optional[Yotta_Chatbot] = None
certificate_links_map: Dict[str, str] = {}


def load_certificate_links() -> Dict[str, str]:
    """
    Load certificate links from JSON file and create URL to name mapping
    Returns: Dict mapping URLs to certificate names
    """
    try:
        json_path = Path("certificate_links.json")
        if not json_path.exists():
            logger.warning(f"Certificate links file not found: {json_path}")
            return {}
        
        with open(json_path, 'r', encoding='utf-8') as f:
            certificates = json.load(f)
        
        # Create mapping: URL -> Name with multiple variations
        url_to_name = {}
        for cert in certificates:
            url = cert.get('url', '').strip()
            name = cert.get('name', '').strip()
            if url and name:
                # Store original URL
                url_to_name[url] = name
                
                # Store URL decoded version
                decoded_url = unquote(url)
                url_to_name[decoded_url] = name
                
                # Store URL without query parameters
                base_url = url.split('?')[0]
                url_to_name[base_url] = name
                url_to_name[unquote(base_url)] = name
                
                # Store lowercase versions for case-insensitive matching
                url_to_name[url.lower()] = name
                url_to_name[decoded_url.lower()] = name
        
        logger.info(f"Loaded {len(certificates)} certificates with {len(url_to_name)} URL variations")
        return url_to_name
    
    except Exception as e:
        logger.error(f"Error loading certificate links: {str(e)}")
        return {}


def clean_url(url: str) -> str:
    """Clean and normalize URL for matching"""
    if not url:
        return ""
    
    # Remove whitespace
    url = url.strip()
    
    # Remove markdown link syntax if present
    url = re.sub(r'[\[\]\(\)]', '', url)
    
    # Remove trailing punctuation
    url = url.rstrip('.,;:!?')
    
    return url


def fuzzy_match_url(extracted_url: str, url_map: Dict[str, str]) -> Optional[str]:
    """
    Perform fuzzy matching to find the best certificate name for a URL
    
    Args:
        extracted_url: The URL extracted from response
        url_map: Dictionary mapping URLs to certificate names
    
    Returns:
        Certificate name or None if no match found
    """
    if not extracted_url or not url_map:
        return None
    
    cleaned_url = clean_url(extracted_url)
    
    # Try exact matches first (case-sensitive)
    if cleaned_url in url_map:
        return url_map[cleaned_url]
    
    # Try decoded version
    decoded = unquote(cleaned_url)
    if decoded in url_map:
        return url_map[decoded]
    
    # Try without query parameters
    base_url = cleaned_url.split('?')[0]
    if base_url in url_map:
        return url_map[base_url]
    
    decoded_base = unquote(base_url)
    if decoded_base in url_map:
        return url_map[decoded_base]
    
    # Try case-insensitive matching
    cleaned_lower = cleaned_url.lower()
    if cleaned_lower in url_map:
        return url_map[cleaned_lower]
    
    decoded_lower = decoded.lower()
    if decoded_lower in url_map:
        return url_map[decoded_lower]
    
    # Try partial matching - find URLs that contain significant parts
    from urllib.parse import urlparse
    try:
        parsed_extracted = urlparse(cleaned_url)
        extracted_path = parsed_extracted.path
        extracted_domain = parsed_extracted.netloc
        
        # Must have meaningful domain and path
        if not extracted_domain or not extracted_path or len(extracted_path) < 10:
            return None
        
        # Look for URLs with same domain and similar path
        best_match = None
        max_similarity = 0
        
        for stored_url, name in url_map.items():
            try:
                parsed_stored = urlparse(stored_url)
                stored_path = parsed_stored.path
                stored_domain = parsed_stored.netloc
                
                # Must be same domain
                if extracted_domain.lower() != stored_domain.lower():
                    continue
                
                # Check path similarity
                if extracted_path in stored_path or stored_path in extracted_path:
                    overlap = min(len(extracted_path), len(stored_path))
                    similarity = overlap / max(len(extracted_path), len(stored_path))
                    
                    if similarity > max_similarity and similarity > 0.7:
                        max_similarity = similarity
                        best_match = name
                        
            except Exception:
                continue
        
        if best_match:
            logger.info(f"Fuzzy matched URL with {max_similarity:.2%} similarity: {extracted_url[:100]}")
            return best_match
                
    except Exception as e:
        logger.debug(f"Fuzzy match error: {str(e)}")
    
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event handler for startup and shutdown"""
    global chatbot_instance, certificate_links_map
    try:
        logger.info("=" * 80)
        logger.info("INITIALIZING YOTTA CHATBOT")
        logger.info("=" * 80)
        
        # Load certificate links mapping
        certificate_links_map = load_certificate_links()
        
        chatbot_instance = Yotta_Chatbot(
            knowledge_base_path="knowledge_base",
            chunk_size=1500,
            chunk_overlap=200
        )
        chatbot_instance.index_documents()
        logger.info("✅ Chatbot initialized successfully!")
        logger.info(f"✅ Text correction enabled with model: {chatbot_instance.correction_model}")
        logger.info(f"✅ Loaded {len(certificate_links_map)} certificate URL mappings")
        logger.info(f"✅ Certificate JSON database: {len(chatbot_instance.certificates_database)} certificates")
        logger.info(f"✅ Master list content: {len(chatbot_instance.master_list_content)} characters")
        logger.info("=" * 80)
    except Exception as e:
        logger.error(f"❌ Error initializing chatbot: {str(e)}")
        chatbot_instance = None
    yield
    logger.info("Shutting down Yotta Chatbot API...")


# Initialize FastAPI Application
app = FastAPI(
    title="Yotta Certificate Chatbot API",
    description="REST API for certificate search with text correction and master list injection",
    version="2.1.0",
    lifespan=lifespan
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request/Response Models
class QueryRequest(BaseModel):
    """Request model for user queries"""
    query: str = Field(..., description="User's query", min_length=1)


class QueryResponse(BaseModel):
    """Response model for chatbot queries"""
    summary: str = Field(..., description="Generated answer")
    download_link: List[Dict[str, str]] = Field(default_factory=list, description="List of download links with certificate names")


# Utility Functions
def extract_download_links_from_response(
    summary: str, 
    docs: List[Dict]
) -> List[Dict[str, str]]:
    """
    Extract all URLs from AI response and match them with certificate names from JSON mapping
    
    Args:
        summary: AI generated response text
        docs: Retrieved documents with metadata (not used in new logic)
        
    Returns:
        List of dicts with format: {"certificate_name": "url"}
    """
    if not summary:
        return []
    
    # More comprehensive URL extraction pattern
    url_pattern = r'https?://[^\s<>"{}|\\^`\[\]\)\(]+'
    urls = re.findall(url_pattern, summary)
    
    if not urls:
        logger.info("No URLs found in response")
        return []
    
    logger.info(f"Found {len(urls)} URLs in response")
    
    download_links = []
    seen_urls = set()
    matched_count = 0
    
    # For each extracted URL, find the corresponding certificate name from JSON
    for url in urls:
        # Clean the URL
        cleaned_url = clean_url(url)
        
        # Skip duplicates
        if cleaned_url in seen_urls:
            continue
        seen_urls.add(cleaned_url)
        
        # Find certificate name using fuzzy matching
        certificate_name = fuzzy_match_url(cleaned_url, certificate_links_map)
        
        if certificate_name:
            matched_count += 1
            logger.info(f"✓ Matched: {certificate_name}")
        else:
            certificate_name = "Unknown Certificate"
            logger.warning(f"✗ No match for URL: {cleaned_url[:100]}")
        
        # Format: {"certificate_name": "url"}
        download_links.append({certificate_name: cleaned_url})
    
    logger.info(f"Extracted {len(download_links)} unique links ({matched_count} matched, {len(download_links)-matched_count} unknown)")
    return download_links


# API Endpoints
@app.get("/health", tags=["System"])
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy" if chatbot_instance is not None else "unhealthy",
        "chatbot_initialized": chatbot_instance is not None,
        "text_correction_enabled": True if chatbot_instance else False,
        "correction_model": chatbot_instance.correction_model if chatbot_instance else None,
        "certificates_loaded": len(set(certificate_links_map.values())),
        "url_variations": len(certificate_links_map),
        "json_database_size": len(chatbot_instance.certificates_database) if chatbot_instance else 0,
        "master_list_loaded": bool(chatbot_instance.master_list_content) if chatbot_instance else False,
        "timestamp": datetime.now().isoformat()
    }


@app.post("/ask", response_model=QueryResponse, tags=["Chatbot"])
async def ask_question(
    request: QueryRequest,
    user_id: str = Header(..., description="Unique user identifier (UUID)")
):
    """
    Process user queries and return summary with download links.
    Includes automatic text correction, master list injection, and JSON-based link matching.
    """
    if chatbot_instance is None:
        raise HTTPException(status_code=503, detail="Chatbot not initialized")
    
    if not user_id:
        raise HTTPException(status_code=400, detail="user_id header is required")
    
    try:
        logger.info(f"Query from user {user_id}: '{request.query}'")
        
        # Process with chatbot (includes text correction and smart routing)
        summary, docs = chatbot_instance.chat(request.query, user_id)
        
        # Log received context docs at API level for visibility
        try:
            logger.info(f"Received {len(docs) if docs is not None else 0} context documents from chatbot")
            if docs:
                for d in docs:
                    meta = d.get('metadata', {}) if isinstance(d, dict) else {}
                    name = meta.get('name', meta.get('doc_id', 'Unknown'))
                    content = d.get('content', '') if isinstance(d, dict) else ''
                    preview = content[:200] + '...' if len(content) > 200 else content
                    logger.info(f"API view - Document: {name}")
                    logger.info(f"API view - Preview: {preview}")
        except Exception as e:
            logger.error(f"Error logging context docs in API: {e}")
        
        # Check if summary is empty
        if not summary or not summary.strip():
            logger.error(f"Empty response for query: {request.query}")
            raise HTTPException(
                status_code=500, 
                detail="Generated empty response. Please try rephrasing your query."
            )
        
        # Extract download links from AI response using JSON mapping
        download_links = extract_download_links_from_response(summary, docs)
        
        logger.info(f"Response generated successfully ({len(download_links)} links found)")
        
        return QueryResponse(
            summary=summary, 
            download_link=download_links
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing query: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")


@app.post("/clear-history", tags=["Chatbot"])
async def clear_chat_history(
    user_id: str = Header(..., description="Unique user identifier (UUID)")
):
    """Clear the chatbot's conversation history for a specific user"""
    if chatbot_instance is None:
        raise HTTPException(status_code=503, detail="Chatbot not initialized")
    
    if not user_id:
        raise HTTPException(status_code=400, detail="user_id header is required")
    
    try:
        chatbot_instance.clear_history(user_id)
        logger.info(f"Cleared history for user: {user_id}")
        return {
            "status": "success",
            "message": f"Chat history cleared for user {user_id}",
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Error clearing history: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error clearing history: {str(e)}")


@app.delete("/session/{user_id}", tags=["Chatbot"])
async def delete_user_session(user_id: str):
    """Delete all memory for a specific user session"""
    if chatbot_instance is None:
        raise HTTPException(status_code=503, detail="Chatbot not initialized")
    
    try:
        success = chatbot_instance.delete_user_memory(user_id)
        logger.info(f"Deleted session for user: {user_id}")
        return {
            "status": "success" if success else "info",
            "message": f"Session {'deleted' if success else 'not found'} for user {user_id}",
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Error deleting session: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error deleting session: {str(e)}")


@app.websocket("/ws/{user_id}")
async def websocket_endpoint(websocket: WebSocket, user_id: str):
    """WebSocket endpoint for real-time chat with automatic text correction"""
    await websocket.accept()
    logger.info(f"WebSocket connected: {user_id}")
    
    if chatbot_instance is None:
        await websocket.send_json({"type": "error", "message": "Chatbot not initialized"})
        await websocket.close()
        return
    
    try:
        while True:
            data = await websocket.receive_json()
            
            if data.get('type') == 'query':
                try:
                    query = data.get('query')
                    if not query:
                        raise ValueError("Query is required")
                    
                    # Send processing status
                    await websocket.send_json({'type': 'status', 'message': 'Processing query...'})
                    
                    # Process with chatbot
                    summary, docs = chatbot_instance.chat(query, user_id)
                    
                    # Extract download links from AI response using JSON mapping
                    download_links = extract_download_links_from_response(summary, docs)
                    
                    # Send response
                    await websocket.send_json({
                        'type': 'response',
                        'data': {
                            'summary': summary,
                            'download_link': download_links
                        }
                    })
                except Exception as e:
                    logger.error(f"WebSocket query error: {str(e)}")
                    await websocket.send_json({'type': 'error', 'message': str(e)})
            
            elif data.get('type') == 'clear_history':
                try:
                    chatbot_instance.clear_history(user_id)
                    await websocket.send_json({'type': 'history_cleared'})
                except Exception as e:
                    logger.error(f"WebSocket clear history error: {str(e)}")
                    await websocket.send_json({'type': 'error', 'message': str(e)})
    
    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected: {user_id}")
        chatbot_instance.delete_user_memory(user_id)


# Main Entry Point
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )