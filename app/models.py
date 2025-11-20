from pathlib import Path
from uuid import uuid4, UUID
from datetime import datetime
from typing import Optional

from sqlalchemy import String, Text, DateTime, JSON, Integer
from sqlalchemy.orm import Mapped, mapped_column
from .db import Base


class Session:
    """
    Simple in-memory session model.
    Later, this will map to a DB table.
    """

    def __init__(self, goal: str, description: Optional[str] = None):
        self.id: UUID = uuid4()
        self.goal: str = goal
        self.description: Optional[str] = description
        self.status: str = "pending"  # pending | running | completed | failed
        self.created_at: datetime = datetime.utcnow()
        self.updated_at: datetime = datetime.utcnow()
        self.plan: Optional[str] = None  # later used by the Coordinator Agent

# for stroing in the db
class SessionDB(Base):
    __tablename__ = "sessions"

    id: Mapped[UUID] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    goal: Mapped[str] = mapped_column(Text)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="pending")
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )
    plan: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class DocumentDB(Base):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    session_id: Mapped[str] = mapped_column(String(36), index=True)
    filename: Mapped[str] = mapped_column(Text)
    content_type: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    stored_path: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow
    )
class DocumentChunkDB(Base):
    __tablename__ = "document_chunks"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    session_id: Mapped[str] = mapped_column(String(36), index=True)
    document_id: Mapped[str] = mapped_column(String(36), index=True)
    index: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow
    )


class ChunkEmbeddingDB(Base):
    __tablename__ = "chunk_embeddings"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    session_id: Mapped[str] = mapped_column(String(36), index=True)
    chunk_id: Mapped[str] = mapped_column(String(36), index=True)
    vector: Mapped[list[float]] = mapped_column(JSON)  # stored as JSON array
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow
    )





class Document:
    """
    Very simple in-memory document model.
    Later this can map to a DB table, include embeddings, etc.
    """

    def __init__(
        self,
        session_id: UUID,
        filename: str,
        content_type: str,
        stored_path: Path,
    ):
        self.id: UUID = uuid4()
        self.session_id: UUID = session_id
        self.filename: str = filename
        self.content_type: str = content_type
        self.stored_path: Path = stored_path
        self.created_at: datetime = datetime.utcnow()



class DocumentChunk:
    """
    Represents a chunk of text extracted from a document.
    Prepared for later embeddings / RAG.
    """

    def __init__(
        self,
        session_id: UUID,
        document_id: UUID,
        index: int,
        text: str,
    ):
        self.id: UUID = uuid4()
        self.session_id: UUID = session_id
        self.document_id: UUID = document_id
        self.index: int = index
        self.text: str = text
        self.created_at: datetime = datetime.utcnow()

class ChunkEmbedding:
    """
    In-memory embedding for a chunk.
    Later this can map to a DB table / vector store.
    """

    def __init__(
        self,
        session_id: UUID,
        chunk_id: UUID,
        vector: list[float],
    ):
        self.id: UUID = uuid4()
        self.session_id: UUID = session_id
        self.chunk_id: UUID = chunk_id
        self.vector: list[float] = vector
        self.created_at: datetime = datetime.utcnow()
