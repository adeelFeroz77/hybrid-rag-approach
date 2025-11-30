from fastapi import APIRouter, Depends, HTTPException, status, UploadFile, File, Form
from fastapi.security import OAuth2PasswordRequestForm
from datetime import timedelta
from typing import List, Optional
import uuid
import os
import logging

from app.models import (
    Token, User, UploadResponse, ChatQuery, ChatResponse, 
    HealthResponse, DocumentMetadata, DocumentType
)
from app.auth import (
    authenticate_user, create_access_token, 
    get_current_active_user
)
from app.config import settings

# Import services (will be initialized in main.py)
from app.services.elasticsearch_service import ElasticsearchService
from app.services.chroma_service import ChromaDBService
from app.services.embeddings import EmbeddingService
from app.services.rag_engine import RAGEngine

logger = logging.getLogger(__name__)

router = APIRouter()

# Service instances (will be set from main.py)
es_service: Optional[ElasticsearchService] = None
chroma_service: Optional[ChromaDBService] = None
embedding_service: Optional[EmbeddingService] = None
rag_engine: Optional[RAGEngine] = None


def init_services(es, chroma, embeddings, rag):
    """Initialize service instances."""
    global es_service, chroma_service, embedding_service, rag_engine
    es_service = es
    chroma_service = chroma
    embedding_service = embeddings
    rag_engine = rag


@router.post("/token", response_model=Token)
async def login(form_data: OAuth2PasswordRequestForm = Depends()):
    """Login endpoint to get JWT token.
    
    Args:
        form_data: OAuth2 form with username and password
        
    Returns:
        JWT token
    """
    user = authenticate_user(form_data.username, form_data.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token_expires = timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user.username}, expires_delta=access_token_expires
    )
    return {"access_token": access_token, "token_type": "bearer"}


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint.
    
    Returns:
        Health status of all services
    """
    services = {
        "api": "healthy",
        "elasticsearch": "healthy" if es_service and es_service.health_check() else "unhealthy",
        "chroma": "healthy" if chroma_service and chroma_service.health_check() else "unhealthy"
    }
    
    overall_status = "healthy" if all(s == "healthy" for s in services.values()) else "degraded"
    
    return HealthResponse(status=overall_status, services=services)


@router.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_active_user)
):
    """Upload a document for processing.
    
    Args:
        file: Uploaded file
        current_user: Current authenticated user
        
    Returns:
        Upload response with document ID and task ID
    """
    # Validate file size
    contents = await file.read()
    if len(contents) > settings.MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File size exceeds maximum of {settings.MAX_FILE_SIZE} bytes"
        )
    
    # Determine file type
    file_extension = file.filename.split('.')[-1].lower()
    if file_extension not in ['pdf', 'docx', 'txt']:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file type. Supported types: pdf, docx, txt"
        )
    
    # Generate document ID
    document_id = str(uuid.uuid4())
    
    # Create metadata
    metadata = DocumentMetadata(
        filename=file.filename,
        file_type=DocumentType(file_extension),
        file_size=len(contents),
        user_id=current_user.username
    )
    
    # Import Celery task
    from celery_worker import process_document_task
    
    # Queue document processing task
    task = process_document_task.delay(
        document_id=document_id,
        file_content=contents,
        file_type=file_extension,
        metadata=metadata.dict()
    )
    
    logger.info(f"Queued document {document_id} for processing (task: {task.id})")
    
    return UploadResponse(
        document_id=document_id,
        filename=file.filename,
        status="processing",
        message="Document queued for processing",
        task_id=task.id
    )


@router.post("/chat", response_model=ChatResponse)
async def chat(
    query: ChatQuery,
    current_user: User = Depends(get_current_active_user)
):
    """Chat endpoint for RAG queries.
    
    Args:
        query: Chat query
        current_user: Current authenticated user
        
    Returns:
        Chat response with answer and sources
    """
    import time
    start_time = time.time()
    
    if not rag_engine:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG engine not initialized"
        )
    
    try:
        # Generate answer using RAG engine
        result = rag_engine.generate_answer(
            query=query.query,
            max_results=query.max_results,
            filters={"user_id": current_user.username} if query.user_id else None
        )
        
        processing_time = time.time() - start_time
        
        # Format sources if requested
        sources = []
        if query.include_sources:
            sources = result.get("sources", [])
        
        return ChatResponse(
            answer=result.get("answer", ""),
            sources=sources,
            query=query.query,
            processing_time=processing_time
        )
    
    except Exception as e:
        logger.error(f"Error processing chat query: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing query: {str(e)}"
        )


@router.get("/documents")
async def list_documents(current_user: User = Depends(get_current_active_user)):
    """List all documents for the current user.
    
    Args:
        current_user: Current authenticated user
        
    Returns:
        List of documents
    """
    # This would query ElasticSearch for unique documents
    # For now, return a placeholder
    return {"message": "Document listing not yet implemented"}


@router.delete("/documents/{document_id}")
async def delete_document(
    document_id: str,
    current_user: User = Depends(get_current_active_user)
):
    """Delete a document and all its chunks.
    
    Args:
        document_id: Document ID
        current_user: Current authenticated user
        
    Returns:
        Success message
    """
    try:
        # Delete from ElasticSearch
        if es_service:
            es_service.delete_document(document_id)
        
        # Delete from ChromaDB
        if chroma_service:
            chroma_service.delete_by_document_id(document_id)
        
        logger.info(f"Deleted document {document_id}")
        
        return {"message": f"Document {document_id} deleted successfully"}
    
    except Exception as e:
        logger.error(f"Error deleting document: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error deleting document: {str(e)}"
        )
