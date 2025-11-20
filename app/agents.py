import httpx, math, re
from pathlib import Path
from typing import List

from pypdf import PdfReader

from .config import settings
from .models import Document, DocumentChunk


from .config import settings


class AzureOpenAIError(RuntimeError):
    pass


def _check_azure_config():
    if not settings.azure_openai_endpoint:
        raise AzureOpenAIError("AZURE_OPENAI_ENDPOINT is not set")
    if not settings.azure_openai_api_key:
        raise AzureOpenAIError("AZURE_OPENAI_API_KEY is not set")
    if not settings.azure_openai_deployment:
        raise AzureOpenAIError("AZURE_OPENAI_DEPLOYMENT is not set")


async def generate_plan(goal: str) -> str:
    """
    Coordinator Agent:
    Given a high-level goal, produce a numbered step-by-step plan.
    Uses Azure OpenAI chat completions over HTTP.
    """
    _check_azure_config()

    url = (
        f"{settings.azure_openai_endpoint}"
        f"/openai/deployments/{settings.azure_openai_deployment}"
        f"/chat/completions"
        f"?api-version={settings.azure_openai_api_version}"
    )

    headers = {
        "api-key": settings.azure_openai_api_key,
        "Content-Type": "application/json",
    }

    prompt = f"""
You are the Coordinator Agent for a research/workflow system.

USER GOAL:
{goal}

Produce a short, clear multi-step plan (3–7 numbered steps).
Each step should be actionable and describe what specialized agents
(Reader Agent, Research Agent, Synthesizer Agent, Action Agent)
will do in this system.
"""

    payload = {
        "messages": [
            {"role": "system", "content": "You write concise, structured, numbered plans."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.3,
        "max_tokens": 300,
        "top_p": 1.0,
        "n": 1,
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(url, headers=headers, json=payload)
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise AzureOpenAIError(
                f"Azure OpenAI request failed: {e.response.status_code} {e.response.text}"
            ) from e

        data = resp.json()
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            raise AzureOpenAIError(f"Unexpected Azure OpenAI response: {data}") from e


async def reader_agent_ack(filename: str) -> str:
    """
    Simple stub used earlier. We keep it for now.
    """
    return f"Reader Agent has registered document: {filename}"


def _extract_text_from_file(path: Path, content_type: str) -> str:
    """
    Extract text from a file, supporting PDFs and plain text.
    """
    suffix = path.suffix.lower()

    # PDF handling
    if suffix == ".pdf" or content_type == "application/pdf":
        reader = PdfReader(str(path))
        parts: list[str] = []
        for page in reader.pages:
            try:
                txt = page.extract_text() or ""
            except Exception:
                txt = ""
            if txt:
                parts.append(txt)
        return "\n\n".join(parts)

    # Fallback: treat as text file
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        # Last resort: binary read and decode
        data = path.read_bytes()
        return data.decode("utf-8", errors="ignore")


def _chunk_text(text: str, max_chars: int = 800, overlap: int = 100) -> list[str]:
    """
    Naive chunking: split text into overlapping windows of max_chars.
    Overlap helps context continuity for later embeddings.
    """
    text = text.strip()
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    n = len(text)

    while start < n:
        end = min(start + max_chars, n)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == n:
            break
        start = end - overlap

    return chunks

# for fetching the web urls
async def fetch_url_to_text(url: str) -> str:
    """
    Fetch a web page and extract rough text content.
    This is a simple heuristic: strip scripts/styles/tags and compress whitespace.
    """
    async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        html = resp.text

    # Remove script/style blocks
    html = re.sub(r"<script.*?</script>", "", html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r"<style.*?</style>", "", html, flags=re.DOTALL | re.IGNORECASE)

    # Strip all tags
    text = re.sub(r"<[^>]+>", " ", html)

    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Safety limit (so we don't explode context)
    max_chars = 50000
    if len(text) > max_chars:
        text = text[:max_chars]

    return text


async def process_documents_for_session(documents: List[Document]) -> List[DocumentChunk]:
    """
    Reader Agent:
    - Reads each document (PDF/txt)
    - Extracts text
    - Splits into chunks
    - Returns a list of DocumentChunk objects
    """
    all_chunks: list[DocumentChunk] = []

    for doc in documents:
        text = _extract_text_from_file(doc.stored_path, doc.content_type)
        if not text.strip():
            continue

        raw_chunks = _chunk_text(text)
        for i, chunk_text in enumerate(raw_chunks):
            chunk = DocumentChunk(
                session_id=doc.session_id,
                document_id=doc.id,
                index=i,
                text=chunk_text,
            )
            all_chunks.append(chunk)

    return all_chunks

################################
async def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Call Azure OpenAI embeddings for a list of texts.
    Returns one vector (list[float]) per text.
    """
    if not settings.azure_openai_endpoint:
        raise AzureOpenAIError("AZURE_OPENAI_ENDPOINT is not set")
    if not settings.azure_openai_api_key:
        raise AzureOpenAIError("AZURE_OPENAI_API_KEY is not set")
    if not settings.azure_openai_embedding_deployment:
        raise AzureOpenAIError("AZURE_OPENAI_EMBEDDING_DEPLOYMENT is not set")

    url = (
        f"{settings.azure_openai_endpoint}"
        f"/openai/deployments/{settings.azure_openai_embedding_deployment}"
        f"/embeddings"
        f"?api-version={settings.azure_openai_api_version}"
    )

    headers = {
        "api-key": settings.azure_openai_api_key,
        "Content-Type": "application/json",
    }

    payload = {
        "input": texts,
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(url, headers=headers, json=payload)
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise AzureOpenAIError(
                f"Azure embeddings request failed: {e.response.status_code} {e.response.text}"
            ) from e

        data = resp.json()

    try:
        vectors: List[List[float]] = [
            item["embedding"] for item in data["data"]
        ]
        return vectors
    except (KeyError, TypeError) as e:
        raise AzureOpenAIError(f"Unexpected embeddings response: {data}") from e


################
async def chat_completion(
    messages: list[dict],
    use_mini_first: bool = True,
) -> str:
    """
    Call Azure OpenAI chat completions.
    - Try gpt-4o-mini first (if configured)
    - Fallback to main deployment (gpt-4o) on error or if mini missing
    """
    if not settings.azure_openai_endpoint:
        raise AzureOpenAIError("AZURE_OPENAI_ENDPOINT is not set")
    if not settings.azure_openai_api_key:
        raise AzureOpenAIError("AZURE_OPENAI_API_KEY is not set")
    if not settings.azure_openai_deployment:
        raise AzureOpenAIError("AZURE_OPENAI_DEPLOYMENT is not set")

    # Decide primary & fallback deployments
    primary = None
    fallback = None

    if use_mini_first and settings.azure_openai_mini_deployment:
        primary = settings.azure_openai_mini_deployment
        fallback = settings.azure_openai_deployment
    else:
        primary = settings.azure_openai_deployment

    async def _call(deployment: str) -> str:
        url = (
            f"{settings.azure_openai_endpoint}"
            f"/openai/deployments/{deployment}"
            f"/chat/completions"
            f"?api-version={settings.azure_openai_api_version}"
        )
        headers = {
            "api-key": settings.azure_openai_api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 700,
        }
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return data["choices"][0]["message"]["content"]

    # Try primary (mini or main)
    try:
        return await _call(primary)
    except Exception as e:
        # If we have a fallback (4o) and primary was mini, try once more
        if fallback is not None:
            try:
                return await _call(fallback)
            except Exception as e2:
                raise AzureOpenAIError(f"Chat completion failed (fallback): {e2}") from e2
        raise AzureOpenAIError(f"Chat completion failed: {e}") from e
