"""Remote embedding provider + local fallback."""

from __future__ import annotations

import json
from unittest.mock import patch

import httpx
import pytest
from sqlalchemy import select

from memlord.config import LOCAL_EMBEDDING_DIM, REMOTE_EMBEDDING_DIM, settings
from memlord.dao import MemoryDao
from memlord.embeddings import embed_pair, embed_remote, embedding_pool
from memlord.models import Memory
from memlord.schemas import MemoryType

_RealAsyncClient = httpx.AsyncClient


def _enable_remote(monkeypatch, *, dim: int = REMOTE_EMBEDDING_DIM) -> None:
    monkeypatch.setattr(settings, "embedding_provider", "openai_compatible")
    monkeypatch.setattr(settings, "embedding_base_url", "https://api.example.com/v1")
    monkeypatch.setattr(settings, "embedding_api_key", "sk-test-not-real")
    monkeypatch.setattr(settings, "embedding_model", "BAAI/bge-m3")
    monkeypatch.setattr(settings, "embedding_dim", dim)
    monkeypatch.setattr(settings, "embedding_timeout", 5.0)


def _mock_client(handler):
    transport = httpx.MockTransport(handler)

    def factory(*args, **kwargs):
        kwargs = dict(kwargs)
        kwargs["transport"] = transport
        return _RealAsyncClient(*args, **kwargs)

    return factory


@pytest.mark.asyncio
async def test_embed_pair_local_only_when_unconfigured():
    assert settings.embedding_provider == "local"
    assert not settings.remote_embedding_configured
    pair = await embed_pair("中文语义测试 hello")
    assert len(pair.local) == LOCAL_EMBEDDING_DIM
    assert pair.remote is None
    assert not pair.used_remote


@pytest.mark.asyncio
async def test_embed_remote_success(monkeypatch):
    _enable_remote(monkeypatch)
    vec = [0.01] * REMOTE_EMBEDDING_DIM

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url).endswith("/embeddings")
        assert request.headers.get("Authorization") == "Bearer sk-test-not-real"
        assert b"BAAI/bge-m3" in request.content
        return httpx.Response(200, json={"data": [{"embedding": vec, "index": 0}]})

    with patch("memlord.embeddings.httpx.AsyncClient", _mock_client(handler)):
        out = await embed_remote("北京购房预算")
    assert len(out) == REMOTE_EMBEDDING_DIM
    # L2-normalized
    assert abs(sum(x * x for x in out) - 1.0) < 1e-3


@pytest.mark.asyncio
async def test_embed_pair_falls_back_on_remote_error(monkeypatch):
    _enable_remote(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "busy"})

    with patch("memlord.embeddings.httpx.AsyncClient", _mock_client(handler)):
        pair = await embed_pair("fallback please")
    assert len(pair.local) == LOCAL_EMBEDDING_DIM
    assert pair.remote is None


@pytest.mark.asyncio
async def test_embed_remote_dim_mismatch(monkeypatch):
    _enable_remote(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"embedding": [0.1] * 8}]})

    with patch("memlord.embeddings.httpx.AsyncClient", _mock_client(handler)):
        with pytest.raises(RuntimeError, match="dim mismatch"):
            await embed_remote("x")


@pytest.mark.asyncio
async def test_store_writes_remote_when_available(session, user_id, workspace_id, monkeypatch):
    _enable_remote(monkeypatch)
    remote_vec = [0.02] * REMOTE_EMBEDDING_DIM

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"embedding": remote_vec}]})

    with patch("memlord.embeddings.httpx.AsyncClient", _mock_client(handler)):
        mid, created = await MemoryDao(session, user_id).create(
            content="硅基流动 bge-m3 测试记忆",
            memory_type=MemoryType.fact,
            metadata={"source": "test"},
            tags=set(),
            name="remote-embed-smoke",
            workspace_id=workspace_id,
            force=True,
            policy_version=1,
        )
    assert created
    row = (
        await session.execute(
            select(Memory.embedding, Memory.embedding_candidate).where(Memory.id == mid)
        )
    ).one()
    assert row.embedding is not None
    assert len(list(row.embedding)) == LOCAL_EMBEDDING_DIM
    assert row.embedding_candidate is not None
    assert len(list(row.embedding_candidate)) == REMOTE_EMBEDDING_DIM


@pytest.mark.asyncio
async def test_store_local_only_when_remote_fails(session, user_id, workspace_id, monkeypatch):
    _enable_remote(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    with patch("memlord.embeddings.httpx.AsyncClient", _mock_client(handler)):
        mid, created = await MemoryDao(session, user_id).create(
            content="远端挂了仍应写入本地向量",
            memory_type=MemoryType.fact,
            metadata={"source": "test"},
            tags=set(),
            name="remote-fail-local-ok",
            workspace_id=workspace_id,
            force=True,
            policy_version=1,
        )
    assert created
    row = (
        await session.execute(
            select(Memory.embedding, Memory.embedding_candidate).where(Memory.id == mid)
        )
    ).one()
    assert row.embedding is not None
    assert row.embedding_candidate is None


async def test_candidate_rollout(session, user_id, workspace_id, monkeypatch, api_client):
    dao = MemoryDao(session, user_id)
    ids = []
    for n in (1, 2):
        mid, _ = await dao.create(
            content=f"中文无线电 {n}",
            tags={"B", "a"},
            name=f"test{n}",
            memory_type=MemoryType.fact,
            metadata={"source": "fixture"},
            policy_version=1,
            force=True,
        )
        ids.append(mid)
    await session.execute(Memory.__table__.update().values(embedding_remote=[0.1] * 1024))
    _enable_remote(monkeypatch)
    monkeypatch.setattr(settings, "embedding_model", "mistral-embed")
    monkeypatch.setattr(settings, "embedding_read_remote", True)
    calls = []
    status = 200

    def handler(request):
        calls.append(json.loads(request.content)["input"])
        return httpx.Response(status, json={"data": [{"embedding": [0.01] * 1024}]})

    async def search(path):
        result = await api_client.get("/api/search", params={"q": "无线电"})
        assert result.json()["results"]
        info = (await api_client.get("/api/search/diagnostics")).json()
        assert info["path"] == path
        assert "无线电" not in str(info)
        return info

    with patch("memlord.embeddings.httpx.AsyncClient", _mock_client(handler)):
        await search("incomplete")
        assert not calls
        assert await dao.reembed(ids[0]) == "ready"
        assert calls == ["中文无线电 1 a b"]
        await search("incomplete")
        assert await dao.reembed(ids[0]) == "current"
        assert len(calls) == 1
        assert await dao.reembed(ids[1]) == "ready"
        info = await search("remote")
        assert info["workspaces"][0]["ready"] == 2
        assert len(calls) == 3
        status = 402
        info = await search("http_402")
        assert info["fallbacks"] >= 1 and info["last_success"]
        assert len(calls) == 4
        await dao.update(ids[0], content="中文无线电 更新", expected_revision=1, policy_version=1)
        info = await search("incomplete")
        assert info["workspaces"][0]["failed"] == 1
        assert len(calls) == 5
        assert await dao.reembed(ids[0]) == "http_402"
        row = (await session.execute(select(Memory).where(Memory.id == ids[0]))).scalar_one()
        assert row.embedding_candidate is not None and row.embedding_revision == 1
        assert row.embedding_remote[0] == pytest.approx(0.1)
        status = 200
        assert await dao.reembed(ids[0]) == "ready"
        await search("remote")
        monkeypatch.setattr(settings, "embedding_model", "other")
        await search("incomplete")
        assert len(calls) == 8


async def test_keepalive_and_overlong_input(monkeypatch):
    _enable_remote(monkeypatch)
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(400, text="Input id 0 has 10833 tokens, exceeding max 8192 tokens.")

    with patch(
        "memlord.embeddings.httpx.AsyncClient", side_effect=_mock_client(handler)
    ) as factory:
        async with embedding_pool():
            for _ in range(2):
                pair = await embed_pair("完整原文")
                assert pair.error == "input_too_long"
        assert factory.call_count == 1 and len(seen) == 2


async def test_timeout_and_changed_revision(
    session, user_id, workspace_id, monkeypatch, api_client
):
    dao = MemoryDao(session, user_id)
    mid, _ = await dao.create(
        "需要回填", MemoryType.fact, {"source": "test"}, set(), "row", force=True, policy_version=1
    )
    _enable_remote(monkeypatch)
    monkeypatch.setattr(settings, "embedding_read_remote", True)

    async def changed(request):
        await session.execute(Memory.__table__.update().where(Memory.id == mid).values(revision=2))
        return httpx.Response(200, json={"data": [{"embedding": [0.02] * 1024}]})

    with patch("memlord.embeddings.httpx.AsyncClient", _mock_client(changed)):
        assert await dao.reembed(mid) == "changed"
    assert await session.scalar(select(Memory.embedding_candidate).where(Memory.id == mid)) is None
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) > 1:
            raise httpx.ReadTimeout("timeout")
        return httpx.Response(200, json={"data": [{"embedding": [0.02] * 1024}]})

    with patch("memlord.embeddings.httpx.AsyncClient", _mock_client(handler)):
        assert await dao.reembed(mid) == "ready"
        assert (await api_client.get("/api/search", params={"q": "需要回填"})).json()["results"]
        assert (await api_client.get("/api/search/diagnostics")).json()["path"] == "timeout"
        assert len(calls) == 2
