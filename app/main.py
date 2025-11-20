from pathlib import Path
from uuid import UUID
import math, re
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, delete
import importlib
from .config import settings
from .models import Session, Document, DocumentChunk, ChunkEmbedding, SessionDB, DocumentDB, DocumentChunkDB, ChunkEmbeddingDB
from .schemas import (
    SessionCreate,
    SessionRead,
    DocumentRead,
    DocumentChunkRead,
    ChunkSearchResult,
    ChatRequest,
    ChatResponse,   
    WebFetchRequest,
)
from .agents import (
    generate_plan,
    AzureOpenAIError,
    reader_agent_ack,
    process_documents_for_session,
    embed_texts,
    chat_completion,
    fetch_url_to_text,
)
from .db import Base, engine, get_db 



# Temporary "database"
SESSIONS: list[Session] = []
DOCUMENTS: list[Document] = []
DOCUMENT_CHUNKS: list[DocumentChunk] = []
CHUNK_EMBEDDINGS: list[ChunkEmbedding] = []


UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)



def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.app_name,
        debug=settings  .debug,
    )

    # CORS – will be useful once we add frontend
    origins = ["*"]
    if settings.frontend_origin:
        origins = [settings.frontend_origin]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def cosine_similarity(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)
    
    @app.on_event("startup")
    async def on_startup():
        # create tables if not exist
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)



    @app.get("/health", tags=["system"])
    async def health_check():
        return {"status": "ok", "app": settings.app_name}

    # new create session endpoint with the db.
    @app.post("/api/sessions", response_model=SessionRead, tags=["sessions"])
    async def create_session(
        payload: SessionCreate,
        db: AsyncSession = Depends(get_db),
    ):
        """
        Create a new AgentDesk session with a high-level goal.
        Persist to Postgres and also run the Coordinator Agent for the plan.
        """
        from uuid import uuid4

        db_session = SessionDB(
            id=str(uuid4()),
            goal=payload.goal,
            description=payload.description,
            status="pending",
        )

        # Generate plan
        try:
            plan = await generate_plan(payload.goal)
            db_session.plan = plan
            db_session.status = "planned"
        except AzureOpenAIError as e:
            db_session.plan = f"Plan generation failed: {e}"
            db_session.status = "failed"
        except Exception as e:
            db_session.plan = f"Unexpected error: {e}"
            db_session.status = "failed"

        db.add(db_session)
        await db.commit()
        await db.refresh(db_session)

        # Map to SessionRead
        return SessionRead(
            id=db_session.id,
            goal=db_session.goal,
            description=db_session.description,
            status=db_session.status,
            created_at=db_session.created_at,
            updated_at=db_session.updated_at,
            plan=db_session.plan,
        )





    @app.get("/api/sessions", response_model=list[SessionRead], tags=["sessions"])
    async def list_sessions(db: AsyncSession = Depends(get_db)):
        result = await db.execute(
            # SQLAlchemy 2.0 style
            importlib.import_module("sqlalchemy").select(SessionDB)
        )
        sessions = result.scalars().all()

        return [
            SessionRead(
                id=s.id,
                goal=s.goal,
                description=s.description,
                status=s.status,
                created_at=s.created_at,
                updated_at=s.updated_at,
                plan=s.plan,
            )
            for s in sessions
        ]

    



    @app.post(
        "/api/sessions/{session_id}/documents",
        response_model=DocumentRead,
        tags=["documents"],
    )
    async def upload_document(
        session_id: UUID,
        file: UploadFile = File(...),
        db: AsyncSession = Depends(get_db),
    ):
        # 1. Check session exists in Postgres
        result = await db.execute(
            select(SessionDB).where(SessionDB.id == str(session_id))
        )
        db_session = result.scalar_one_or_none()
        if db_session is None:
            raise HTTPException(status_code=404, detail="Session not found")

        # 2. Store file on disk (local for now)
        target_path = UPLOAD_DIR / f"{session_id}_{file.filename}"
        content = await file.read()
        target_path.write_bytes(content)

        # 3. In-memory Document (for now, for the reader agent)
        doc = Document(
            session_id=session_id,
            filename=file.filename,
            content_type=file.content_type or "application/octet-stream",
            stored_path=target_path,
        )
        DOCUMENTS.append(doc)

        # 4. Persist to Postgres as DocumentDB
        db_doc = DocumentDB(
            session_id=str(session_id),
            filename=file.filename,
            content_type=file.content_type or "application/octet-stream",
            stored_path=str(target_path),
        )
        db.add(db_doc)
        await db.commit()
        await db.refresh(db_doc)

        # 5. Reader Agent stub (still)
        _ = await reader_agent_ack(file.filename)

        return DocumentRead(
            id=db_doc.id,  # use DB id for API
            session_id=session_id,
            filename=db_doc.filename,
            content_type=db_doc.content_type,
            stored_path=db_doc.stored_path,
            created_at=db_doc.created_at,
        )


    

    @app.get(
        "/api/sessions/{session_id}/documents",
        response_model=list[DocumentRead],
        tags=["documents"],
    )
    async def list_session_documents(
        session_id: UUID,
        db: AsyncSession = Depends(get_db),
    ):
        # 1. Ensure session exists
        result = await db.execute(
            select(SessionDB).where(SessionDB.id == str(session_id))
        )
        db_session = result.scalar_one_or_none()
        if db_session is None:
            raise HTTPException(status_code=404, detail="Session not found")

        # 2. Load documents from Postgres
        result = await db.execute(
            select(DocumentDB).where(DocumentDB.session_id == str(session_id))
        )
        docs = result.scalars().all()

        return [
            DocumentRead(
                id=d.id,
                session_id=session_id,
                filename=d.filename,
                content_type=d.content_type,
                stored_path=d.stored_path,
                created_at=d.created_at,
            )
            for d in docs
        ]


    # ##########################
    @app.post(
        "/api/sessions/{session_id}/process",
        response_model=list[DocumentChunkRead],
        tags=["processing"],
    )
    async def process_session_documents(
        session_id: UUID,
        db: AsyncSession = Depends(get_db),
    ):
        """
        Run the Reader Agent on all documents for a session:
        - extract text (PDF/txt)
        - chunk it
        - store chunks in Postgres
        """
        # 1. Ensure session exists
        result = await db.execute(
            select(SessionDB).where(SessionDB.id == str(session_id))
        )
        db_session = result.scalar_one_or_none()
        if db_session is None:
            raise HTTPException(status_code=404, detail="Session not found")

        # 2. Collect documents for this session (from in-memory list)
        docs = [d for d in DOCUMENTS if d.session_id == session_id]
        if not docs:
            raise HTTPException(
                status_code=400,
                detail="No documents found for this session. Upload at least one file first.",
            )

        # 3. Run Reader Agent to create chunks (in memory)
        chunks = await process_documents_for_session(docs)

        # 4. Clear old chunks for this session in DB
        await db.execute(
            delete(DocumentChunkDB).where(
                DocumentChunkDB.session_id == str(session_id)
            )
        )
        await db.commit()

        # 5. Insert new chunks into DB
        db_chunks: list[DocumentChunkDB] = []
        for c in chunks:
            db_chunk = DocumentChunkDB(
                session_id=str(session_id),
                document_id=str(c.document_id),
                index=c.index,
                text=c.text,
            )
            db.add(db_chunk)
            db_chunks.append(db_chunk)

        await db.commit()

        # 6. Refresh session status
        db_session.status = "processed"
        db.add(db_session)
        await db.commit()
        await db.refresh(db_session)

        # 7. Load chunks back from DB to return
        result = await db.execute(
            select(DocumentChunkDB).where(
                DocumentChunkDB.session_id == str(session_id)
            )
        )
        db_chunks = result.scalars().all()

        return [
            DocumentChunkRead(
                id=c.id,
                session_id=session_id,
                document_id=UUID(c.document_id) if len(c.document_id) == 36 else session_id,
                index=c.index,
                text=c.text,
                created_at=c.created_at,
            )
            for c in db_chunks
        ]


    @app.get(
        "/api/sessions/{session_id}/chunks",
        response_model=list[DocumentChunkRead],
        tags=["processing"],
    )
    async def list_session_chunks(
        session_id: UUID,
        db: AsyncSession = Depends(get_db),
    ):
        """
        List all chunks generated for this session (from DB).
        """
        result = await db.execute(
            select(SessionDB).where(SessionDB.id == str(session_id))
        )
        db_session = result.scalar_one_or_none()
        if db_session is None:
            raise HTTPException(status_code=404, detail="Session not found")

        result = await db.execute(
            select(DocumentChunkDB).where(
                DocumentChunkDB.session_id == str(session_id)
            )
        )
        chunks = result.scalars().all()

        return [
            DocumentChunkRead(
                id=c.id,
                session_id=session_id,
                document_id=UUID(c.document_id) if len(c.document_id) == 36 else session_id,
                index=c.index,
                text=c.text,
                created_at=c.created_at,
            )
            for c in chunks
        ]

    
    @app.post(
        "/api/sessions/{session_id}/embed",
        response_model=list[DocumentChunkRead],
        tags=["embeddings"],
    )
    async def embed_session_chunks(
        session_id: UUID,
        db: AsyncSession = Depends(get_db),
    ):
        """
        Generate embeddings for all chunks in this session and store in Postgres.
        """
        # 1. Ensure session exists
        result = await db.execute(
            select(SessionDB).where(SessionDB.id == str(session_id))
        )
        db_session = result.scalar_one_or_none()
        if db_session is None:
            raise HTTPException(status_code=404, detail="Session not found")

        # 2. Load chunks from DB
        result = await db.execute(
            select(DocumentChunkDB).where(
                DocumentChunkDB.session_id == str(session_id)
            )
        )
        chunks = result.scalars().all()
        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="No chunks for this session. Run /process first.",
            )

        texts = [c.text for c in chunks]

        # 3. Call Azure embeddings
        try:
            vectors = await embed_texts(texts)
        except AzureOpenAIError as e:
            raise HTTPException(status_code=500, detail=str(e))

        # 4. Clear existing embeddings for this session
        await db.execute(
            delete(ChunkEmbeddingDB).where(
                ChunkEmbeddingDB.session_id == str(session_id)
            )
        )
        await db.commit()

        # 5. Insert new embeddings
        for chunk, vec in zip(chunks, vectors):
            emb = ChunkEmbeddingDB(
                session_id=str(session_id),
                chunk_id=chunk.id,
                vector=vec,
            )
            db.add(emb)

        await db.commit()

        # 6. Return chunks (same as /chunks)
        return [
            DocumentChunkRead(
                id=c.id,
                session_id=session_id,
                document_id=UUID(c.document_id) if len(c.document_id) == 36 else session_id,
                index=c.index,
                text=c.text,
                created_at=c.created_at,
            )
            for c in chunks
        ]


    
    @app.post(
        "/api/sessions/{session_id}/search",
        response_model=list[ChunkSearchResult],
        tags=["embeddings"],
    )
    async def search_session_chunks(
        session_id: UUID,
        query: dict,
        db: AsyncSession = Depends(get_db),
    ):
        """
        Semantic search over this session's chunks using embeddings stored in DB.
        """
        q = query.get("query")
        if not q or not isinstance(q, str):
            raise HTTPException(status_code=400, detail="Missing 'query' string")

        # 1. Ensure session exists
        result = await db.execute(
            select(SessionDB).where(SessionDB.id == str(session_id))
        )
        db_session = result.scalar_one_or_none()
        if db_session is None:
            raise HTTPException(status_code=404, detail="Session not found")

        # 2. Load embeddings for this session
        result = await db.execute(
            select(ChunkEmbeddingDB).where(
                ChunkEmbeddingDB.session_id == str(session_id)
            )
        )
        embeddings = result.scalars().all()
        if not embeddings:
            raise HTTPException(
                status_code=400,
                detail="No embeddings for this session. Run /embed first.",
            )

        # 3. Map chunk_id -> chunk
        result = await db.execute(
            select(DocumentChunkDB).where(
                DocumentChunkDB.session_id == str(session_id)
            )
        )
        chunks = result.scalars().all()
        chunk_map = {c.id: c for c in chunks}

        # 4. Embed the query
        try:
            query_vecs = await embed_texts([q])
        except AzureOpenAIError as e:
            raise HTTPException(status_code=500, detail=str(e))
        query_vec = query_vecs[0]

        # 5. Compute similarities
        scored: list[tuple[float, ChunkEmbeddingDB]] = []
        for emb in embeddings:
            score = cosine_similarity(query_vec, emb.vector)
            scored.append((score, emb))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:5]

        results: list[ChunkSearchResult] = []
        for score, emb in top:
            chunk = chunk_map.get(emb.chunk_id)
            if not chunk:
                continue
            results.append(
                ChunkSearchResult(
                    chunk_id=chunk.id,
                    session_id=session_id,
                    document_id=UUID(chunk.document_id) if len(chunk.document_id) == 36 else session_id,
                    index=chunk.index,
                    text=chunk.text,
                    score=score,
                )
            )

        return results

    
    ###########
    @app.post(
        "/api/sessions/{session_id}/chat",
        response_model=ChatResponse,
        tags=["chat"],
    )
    async def chat_with_session(
        session_id: UUID,
        body: ChatRequest,
        db: AsyncSession = Depends(get_db),
    ):
        """
        RAG Chat:
        - Embed the user query
        - Retrieve top-k chunks for this session (from DB)
        - Call Azure OpenAI (gpt-4o-mini -> gpt-4o) with context
        - Return answer + source chunks
        """
        query = body.query.strip()
        if not query:
            raise HTTPException(status_code=400, detail="Query cannot be empty")

        # 1. Ensure session exists
        result = await db.execute(
            select(SessionDB).where(SessionDB.id == str(session_id))
        )
        db_session = result.scalar_one_or_none()
        if db_session is None:
            raise HTTPException(status_code=404, detail="Session not found")

        # 2. Load embeddings & chunks
        result = await db.execute(
            select(ChunkEmbeddingDB).where(
                ChunkEmbeddingDB.session_id == str(session_id)
            )
        )
        embeddings = result.scalars().all()
        if not embeddings:
            raise HTTPException(
                status_code=400,
                detail=(
                    "No embeddings for this session. "
                    "Run /process then /embed before chatting."
                ),
            )

        result = await db.execute(
            select(DocumentChunkDB).where(
                DocumentChunkDB.session_id == str(session_id)
            )
        )
        chunks = result.scalars().all()
        chunk_map = {c.id: c for c in chunks}

        # 3. Embed the query
        try:
            query_vecs = await embed_texts([query])
        except AzureOpenAIError as e:
            raise HTTPException(status_code=500, detail=str(e))
        query_vec = query_vecs[0]

        # 4. Compute similarities
        scored: list[tuple[float, ChunkEmbeddingDB]] = []
        for emb in embeddings:
            score = cosine_similarity(query_vec, emb.vector)
            scored.append((score, emb))

        scored.sort(key=lambda x: x[0], reverse=True)
        top_k = 5
        top = scored[:top_k]

        top_chunks: list[tuple[float, DocumentChunkDB]] = []
        for score, emb in top:
            chunk = chunk_map.get(emb.chunk_id)
            if chunk:
                top_chunks.append((score, chunk))

        if not top_chunks:
            raise HTTPException(
                status_code=400,
                detail="No chunks found for this session, even though embeddings exist.",
            )

        # 5. Build context
        context_pieces: list[str] = []
        for score, chunk in top_chunks:
            snippet = chunk.text.replace("\n", " ")
            context_pieces.append(
                f"[chunk {chunk.index}] (score={score:.3f}) {snippet}"
            )

        context_text = "\n\n".join(context_pieces)
        max_context_chars = 6000
        if len(context_text) > max_context_chars:
            context_text = context_text[:max_context_chars] + "\n\n...[truncated]"

        system_msg = (
            "You are an AI assistant helping the user answer questions based on "
            "the provided context chunks, which come from documents the user uploaded. "
            "Use ONLY this context; if the answer is not in the context, say you "
            "are not sure. When possible, cite the relevant [chunk N] tags."
        )
        user_msg = (
            f"User question:\n{query}\n\n"
            f"Context chunks:\n{context_text}\n\n"
            "Answer the question clearly and concisely. If you use specific facts, "
            "mention which [chunk N] they came from."
        )

        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]

        try:
            answer = await chat_completion(messages, use_mini_first=True)
        except AzureOpenAIError as e:
            raise HTTPException(status_code=500, detail=str(e))

        sources: list[ChunkSearchResult] = []
        for score, chunk in top_chunks:
            sources.append(
                ChunkSearchResult(
                    chunk_id=chunk.id,
                    session_id=session_id,
                    document_id=UUID(chunk.document_id) if len(chunk.document_id) == 36 else session_id,
                    index=chunk.index,
                    text=chunk.text,
                    score=score,
                )
            )

        return ChatResponse(answer=answer, sources=sources)

    

    @app.get("/api/sessions/{session_id}", response_model=SessionRead, tags=["sessions"])
    async def get_session(
        session_id: str,
        db: AsyncSession = Depends(get_db),
    ):
        result = await db.execute(
            select(SessionDB).where(SessionDB.id == session_id)
        )
        s = result.scalar_one_or_none()
        if s is None:
            raise HTTPException(status_code=404, detail="Session not found")

        return SessionRead(
            id=s.id,
            goal=s.goal,
            description=s.description,
            status=s.status,
            created_at=s.created_at,
            updated_at=s.updated_at,
            plan=s.plan,
        )

    
    # for fetching the weburls:
    @app.post(
        "/api/sessions/{session_id}/web",
        response_model=list[DocumentRead],
        tags=["documents"],
    )
    async def add_web_documents(session_id: UUID, payload: WebFetchRequest,db: AsyncSession = Depends(get_db)):
        """
        Fetch a list of URLs, extract text, save as .txt files,
        and register them as documents for this session.
        """
        result = await db.execute(
            select(SessionDB).where(SessionDB.id == str(session_id))
        )
        db_session = result.scalar_one_or_none()
        if db_session is None:
            raise HTTPException(status_code=404, detail="Session not found")

        if not payload.urls:
            raise HTTPException(status_code=400, detail="No URLs provided")

        new_docs: list[Document] = []

        for url in payload.urls:
            url = url.strip()
            if not url:
                continue

            try:
                text = await fetch_url_to_text(url)
            except Exception as e:
                # Skip bad URLs but don't kill whole request
                print(f"Error fetching {url}: {e}")
                continue

            if not text:
                continue

            # Store as a .txt file in uploads
            safe_name = re.sub(r"[^a-zA-Z0-9]+", "_", url)[:40] or "page"
            filename = f"web_{safe_name}.txt"
            target_path = UPLOAD_DIR / f"{session_id}_{filename}"
            target_path.write_text(text, encoding="utf-8")

            doc = Document(
                session_id=session_id,
                filename=filename,
                content_type="text/plain",
                stored_path=target_path,
            )
            DOCUMENTS.append(doc)
            new_docs.append(doc)

        return [
            DocumentRead(
                id=d.id,
                session_id=d.session_id,
                filename=d.filename,
                content_type=d.content_type,
                stored_path=str(d.stored_path),
                created_at=d.created_at,
            )
            for d in new_docs
        ]





    





    return app


app = create_app()
