from pathlib import Path
from uuid import UUID
from datetime import datetime
from typing import Optional, List
from pydantic import BaseModel, Field
from typing import List


class SessionCreate(BaseModel):
    goal: str = Field(..., description="High-level goal for this research/workflow session")
    description: Optional[str] = Field(
        None,
        description="Optional extra context about what you want the agents to do",
    )


class SessionRead(BaseModel):
    id: UUID
    goal: str
    description: Optional[str]
    status: str
    created_at: datetime
    updated_at: datetime
    plan: Optional[str]

    class Config:
        from_attributes = True  # allows converting from ORM-like objects


class DocumentRead(BaseModel):
    id: UUID
    session_id: UUID
    filename: str
    content_type: str
    stored_path: str
    created_at: datetime

    class Config:
        from_attributes = True


class DocumentChunkRead(BaseModel):
    id: UUID
    session_id: UUID
    document_id: UUID
    index: int
    text: str
    created_at: datetime

    class Config:
        from_attributes = True

class ChunkSearchResult(BaseModel):
    chunk_id: UUID
    session_id: UUID
    document_id: UUID
    index: int
    text: str
    score: float


class ChatRequest(BaseModel):
    query: str = Field(..., description="User question for this session")


class ChatResponse(BaseModel):
    answer: str
    sources: List[ChunkSearchResult]

class WebFetchRequest(BaseModel):
    urls: List[str] = Field(..., description="List of URLs to fetch and attach as documents")