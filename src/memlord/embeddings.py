"""Local ONNX embeddings + optional OpenAI-compatible remote embeddings.

Local paraphrase-multilingual-MiniLM-L12-v2 (384-d) is always available.
When MEMLORD_EMBEDDING_PROVIDER=openai_compatible is configured, callers that
need both vectors use ``embed_pair``: remote is attempted first for the remote
slot, and failures fall back to local-only (remote=None).
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass
from functools import cache

import httpx
import numpy as np
from onnxruntime import InferenceSession
from tokenizers import Tokenizer

from memlord.config import REMOTE_EMBEDDING_DIM, settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EmbedPair:
    """Local vector always present; remote only when the cloud call succeeds."""

    local: list[float]
    remote: list[float] | None
    error: str | None = None

    @property
    def used_remote(self) -> bool:
        return self.remote is not None


@cache
def _get_session() -> InferenceSession:
    return InferenceSession(str(settings.model_dir / "model.onnx"))


@cache
def _get_tokenizer() -> Tokenizer:
    # No truncation/padding: long inputs are chunked and padded manually in `embed_local`.
    return Tokenizer.from_file(str(settings.model_dir / "tokenizer.json"))


def _split_ids(ids: list[int], window: int = 510, stride: int = 384) -> list[list[int]]:
    if len(ids) <= window:
        return [ids]
    return [ids[i : i + window] for i in range(0, len(ids) - window + stride, stride)]


async def embed_local(text: str) -> list[float]:
    """Embed with the local ONNX MiniLM model (384-d)."""
    tokenizer = _get_tokenizer()
    session = _get_session()

    # XLM-R special tokens (paraphrase-multilingual-MiniLM-L12-v2).
    cls_id = tokenizer.token_to_id("<s>")
    sep_id = tokenizer.token_to_id("</s>")
    pad_id = tokenizer.token_to_id("<pad>")
    if cls_id is None or sep_id is None or pad_id is None:
        raise RuntimeError("tokenizer missing expected special tokens (<s>/</s>/<pad>)")

    # Encode without special tokens, chunk on content, then wrap each chunk in
    # <s> ... </s> so every window matches the framing the model was trained on.
    encoding = tokenizer.encode(text, add_special_tokens=False)
    chunks = [[cls_id, *c, sep_id] for c in _split_ids(encoding.ids)]
    width = max(len(c) for c in chunks)

    input_ids = np.full((len(chunks), width), pad_id, dtype=np.int64)
    attention_mask = np.zeros((len(chunks), width), dtype=np.int64)
    for i, chunk in enumerate(chunks):
        input_ids[i, : len(chunk)] = chunk
        attention_mask[i, : len(chunk)] = 1
    token_type_ids = np.zeros_like(input_ids, dtype=np.int64)

    loop = asyncio.get_running_loop()
    future: asyncio.Future[list[np.ndarray]] = loop.create_future()

    def _callback(results: list[np.ndarray], _user_data: None, err: str) -> None:
        if err:
            loop.call_soon_threadsafe(future.set_exception, RuntimeError(err))
        else:
            loop.call_soon_threadsafe(future.set_result, results)

    session.run_async(
        None,
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
        },
        _callback,
        None,
    )

    outputs = await future

    # per-chunk mean pooling with attention mask
    token_embeddings = np.asarray(outputs[0])  # (n_chunks, seq_len, 384)
    mask = attention_mask[..., np.newaxis].astype(np.float32)  # (n_chunks, seq_len, 1)
    pooled = (token_embeddings * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1e-9)

    # L2 normalize each chunk, then average chunks and normalize again
    pooled /= np.linalg.norm(pooled, axis=1, keepdims=True).clip(min=1e-9)
    mean = pooled.mean(axis=0)
    mean /= np.linalg.norm(mean).clip(min=1e-9)

    return mean.astype(np.float32).tolist()


def _embeddings_url() -> str:
    base = (settings.embedding_base_url or "").rstrip("/")
    if base.endswith("/embeddings"):
        return base
    return f"{base}/embeddings"


_client: httpx.AsyncClient | None = None


@asynccontextmanager
async def embedding_pool():
    global _client
    async with httpx.AsyncClient(
        timeout=settings.embedding_timeout, limits=httpx.Limits(keepalive_expiry=60)
    ) as client:
        _client = client
        try:
            yield
        finally:
            _client = None


async def embed_remote(text: str) -> list[float]:
    """Call an OpenAI-compatible embeddings API. Raises on failure."""
    if not settings.remote_embedding_configured:
        raise RuntimeError("remote embedding is not configured")

    headers = {
        "Authorization": f"Bearer {settings.embedding_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": settings.embedding_model,
        "input": text,
        "encoding_format": "float",
    }
    url = _embeddings_url()
    connection = (
        nullcontext(_client)
        if _client is not None
        else httpx.AsyncClient(timeout=settings.embedding_timeout)
    )
    async with asyncio.timeout(settings.embedding_timeout), connection as client:
        resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("data"), list)
        or len(data["data"]) != 1
    ):
        raise RuntimeError("Invalid embedding response")
    item = data["data"][0]
    vec = item.get("embedding") if isinstance(item, dict) else None
    if not isinstance(vec, list) or len(vec) != settings.embedding_dim:
        raise RuntimeError("remote embedding dim mismatch")
    if not all(type(x) in (int, float) for x in vec):
        raise RuntimeError("Invalid vector elements")
    arr = np.asarray(vec, dtype=np.float32)
    norm = np.linalg.norm(arr)
    if not np.isfinite(norm) or norm == 0:
        raise RuntimeError("Invalid vector norm")
    return (arr / norm).tolist()


async def try_remote(text: str) -> tuple[list[float] | None, str | None]:
    try:
        return await embed_remote(text), None
    except httpx.HTTPStatusError as exc:
        code = f"http_{exc.response.status_code}"
        if (
            exc.response.status_code == 400
            and "exceeding max" in exc.response.text
            and "tokens" in exc.response.text
        ):
            code = "input_too_long"
    except (TimeoutError, httpx.TimeoutException):
        code = "timeout"
    except httpx.RequestError:
        code = "network"
    except (RuntimeError, ValueError, OverflowError):
        code = "invalid_response"
    logger.warning("Remote embedding unavailable (%s)", code)
    return None, code


async def embed_pair(text: str) -> EmbedPair:
    local = await embed_local(text)
    if not settings.remote_embedding_configured:
        return EmbedPair(local=local, remote=None)
    remote, error = await try_remote(text)
    return EmbedPair(local=local, remote=remote, error=error)


async def embed(text: str) -> list[float]:
    """Backward-compatible alias: local ONNX embedding (384-d)."""
    return await embed_local(text)


# Re-export for callers that need the constant without importing config.
__all__ = [
    "EmbedPair",
    "REMOTE_EMBEDDING_DIM",
    "embed",
    "embed_local",
    "embed_pair",
    "embedding_pool",
    "embed_remote",
    "try_remote",
]
