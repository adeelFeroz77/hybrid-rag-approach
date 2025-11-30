from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
from enum import Enum


class DocumentType(str, Enum):
    """Supported document types."""
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"
    URL = "url"


class DocumentMetadata(BaseModel):
    """Document metadata model."""
    filename: str
    file_type: DocumentType
    file_size: Optional[int] = None
    upload_date: datetime = Field(default_factory=datetime.utcnow)
    num_chunks: Optional[int] = None
    source_url: Optional[str] = None
    user_id: Optional[str] = None


class DocumentChunk(BaseModel):
    """Document chunk model."""
    chunk_id: str
    document_id: str
    text: str
    chunk_index: int
    metadata: Dict[str, Any]


class UploadResponse(BaseModel):
    """Response for document upload."""
    document_id: str
    filename: str
    status: str
    message: str
    task_id: Optional[str] = None


class ChatQuery(BaseModel):
    """Chat query request model."""
    query: str
    max_results: int = 5
    include_sources: bool = True
    user_id: Optional[str] = None


class Source(BaseModel):
    """Source citation model."""
    document_id: str
    filename: str
    chunk_text: str
    similarity_score: float
    metadata: Dict[str, Any] = {}


class ChatResponse(BaseModel):
    """Chat response model."""
    answer: str
    sources: List[Source] = []
    query: str
    processing_time: float


class Token(BaseModel):
    """JWT token model."""
    access_token: str
    token_type: str


class TokenData(BaseModel):
    """Token data model."""
    username: Optional[str] = None


class User(BaseModel):
    """User model."""
    username: str
    email: Optional[str] = None
    full_name: Optional[str] = None
    disabled: Optional[bool] = None


class UserInDB(User):
    """User in database model."""
    hashed_password: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    services: Dict[str, str]
    timestamp: datetime = Field(default_factory=datetime.utcnow)
