from datetime import timedelta

import pyotp
import pytest
from fastmcp.exceptions import ToolError
from sqlalchemy import select, update

from memlord.dao import MemoryDao, PolicyDao
from memlord.dao.user import UserDao
from memlord.dao.workspace import WorkspaceDao
from memlord.models import User
from memlord.models.workspace_policy import PolicyDraft
from memlord.schemas import MemoryType
from memlord.utils.dt import utcnow


async def test_workspace_settings(mcp_client, api_client, workspace_id):
    call = mcp_client.call_tool
    ws = (await call("create_workspace", {"name": "radio"})).data
    assert ws.default_search and ws.role == "owner" and ws.member_count == 1
    assert (await call("get_memory_policy", {"workspace": "radio"})).data.version == 1
    with pytest.raises(ToolError):
        await call("update_workspace", {"workspace_id": workspace_id, "new_name": "other"})
    url = f"/api/workspaces/{ws.id}/default-search"
    assert (await api_client.put(url, json={"default_search": False})).status_code == 200
    changed = (
        await call(
            "update_workspace",
            {"workspace_id": ws.id, "description": "notes", "new_name": "radio2"},
        )
    ).data
    assert not changed.default_search and changed.name == "radio2"
    assert any(
        w.id == ws.id and not w.default_search for w in (await call("list_workspaces", {})).data
    )
    with pytest.raises(ToolError, match="unavailable"):
        await call("create_workspace", {"name": "radio2"})


async def test_member_settings(session, user_id, mcp_client):
    owner = WorkspaceDao(session, user_id)
    ws = await owner.create("team")
    other = await UserDao(session).create(
        email="viewer@example.com", display_name="viewer", hashed_password="unused"
    )
    await owner.add_member(ws.id, other.id)
    member = WorkspaceDao(session, other.id)
    with pytest.raises(PermissionError):
        await member.update_settings(ws.id, new_name="unsafe", default_search=False)
    assert (await member.get_by_name("team")).default_search
    assert not (await member.update_settings(ws.id, default_search=False)).default_search
    assert (await owner.get_by_name("team")).default_search
    with pytest.raises(PermissionError):
        await PolicyDao(session, other.id).propose(ws.id, 1, "new", "test")
    token = await owner.create_invite((await owner.create("another")).id)
    assert not (await member.use_invite(token, default_search=False)).default_search


async def test_scope(session, user_id, workspace_id, mcp_client, api_client):
    call = mcp_client.call_tool
    work = (await call("create_workspace", {"name": "work"})).data
    logs = (await call("create_workspace", {"name": "logs", "default_search": False})).data
    for wid in [workspace_id, work.id, logs.id]:
        await MemoryDao(session, user_id).create(
            content=f"无线电练习 {wid}",
            name=f"无线电{wid}",
            tags={"radio"},
            memory_type=MemoryType.fact,
            metadata={"source": "test"},
            workspace_id=wid,
            policy_version=1,
            force=True,
        )
    cases = [
        ("list_memories", {}),
        ("search_by_tag", {"tags": ["radio"]}),
        ("retrieve_memory", {"query": "无线电"}),
        ("recall_memory", {"query": "无线电"}),
    ]
    for tool, args in cases:
        for scope, count in [({}, 2), ({"workspace": "logs"}, 1)]:
            result = (await call(tool, {**args, **scope})).data
            items = result if isinstance(result, list) else result.items
            assert len(items) == count
            assert all((i.workspace == "logs") == bool(scope) for i in items)
        with pytest.raises(ToolError):
            await call(tool, {**args, "workspace": "unknown"})
    assert (await call("list_memories", {"page_size": 1})).data.total == 2
    assert (
        await api_client.post("/api/memories", json={"workspace": "unknown"})
    ).status_code == 404
    assert len((await api_client.get("/api/search", params={"q": "无线电"})).json()["results"]) == 2
    for wid in [work.id, workspace_id]:
        await call("update_workspace", {"workspace_id": wid, "default_search": False})
    for tool, args in cases:
        result = (await call(tool, args)).data
        assert not (result if isinstance(result, list) else result.items)
    assert (await call("get_memory", {"name": f"无线电{workspace_id}"})).data


async def test_draft_review(mcp_client, api_client, workspace_id):
    call = mcp_client.call_tool
    args = {"workspace_id": workspace_id, "expected_version": 1, "body": "新规范", "reason": "补充"}
    receipt = (await call("update_memory_policy", args)).data
    assert receipt.status == "pending"
    assert (await call("get_memory_policy", {})).data.version == 1
    url = f"/api/workspaces/{workspace_id}/policy"
    drafts = (await api_client.get(url + "/drafts")).json()
    assert "+新规范" in drafts[0]["diff"]
    payload = {
        "draft_id": receipt.id,
        "body": "新规范",
        "expected_version": 1,
        "current_password": "wrong",
    }
    assert (await api_client.put(url, json=payload)).status_code == 403
    payload["current_password"] = "test-password"
    assert (await api_client.put(url, json={**payload, "body": "篡改"})).status_code == 409
    stale = (await call("update_memory_policy", args)).data
    assert (await api_client.put(url, json=payload)).json()["version"] == 2
    assert (await call("get_memory_policy", {})).data.body == "新规范"
    assert (await api_client.put(url, json={**payload, "draft_id": stale.id})).status_code == 409
    assert (await api_client.get(url + "/drafts")).json() == []
    rejected = (await call("update_memory_policy", {**args, "expected_version": 2})).data
    assert (await api_client.delete(f"{url}/drafts/{rejected.id}")).status_code == 204
    assert (
        await api_client.put(url, json={**payload, "draft_id": rejected.id, "expected_version": 2})
    ).status_code == 409


async def test_failed_creation_and_expired_draft(
    session, user_id, mcp_client, api_client, workspace_id, monkeypatch
):

    async def fail(*args):
        raise ValueError("no policy")

    with monkeypatch.context() as m:
        m.setattr(WorkspaceDao, "_create_default_policy", fail)
        with pytest.raises(ToolError, match="no policy"):
            await mcp_client.call_tool("create_workspace", {"name": "broken"})
    assert await WorkspaceDao(session, user_id).get_by_name("broken") is None
    tools = {t.name for t in await mcp_client.list_tools()}
    assert tools.isdisjoint({"delete_workspace", "add_member", "approve_policy", "remove_member"})
    receipt = await PolicyDao(session, user_id).propose(workspace_id, 1, "expired", "test")
    await session.execute(update(PolicyDraft).values(expires_at=utcnow() - timedelta(days=1)))
    url = f"/api/workspaces/{workspace_id}/policy"
    payload = {
        "draft_id": receipt.id,
        "expected_version": 1,
        "body": "expired",
        "current_password": "test-password",
    }
    assert (await api_client.put(url, json=payload)).status_code == 409
    assert (await api_client.get(url + "/drafts")).json() == []
    assert (await session.scalar(select(PolicyDraft))).body is None
    assert (await PolicyDao(session, user_id).get(workspace_id)).version == 1


async def test_web_duplicate_names(api_client):
    first = await api_client.post(
        "/api/workspaces", json={"name": "existing", "default_search": False}
    )
    assert first.json()["default_search"] is False
    second = await api_client.post("/api/workspaces", json={"name": "rename-me"})
    url = f"/api/workspaces/{second.json()['id']}/rename"
    assert (await api_client.put(url, json={"name": "existing"})).status_code == 409


async def test_draft_totp(session, user_id, workspace_id, api_client):
    secret = pyotp.random_base32()
    await session.execute(update(User).where(User.id == user_id).values(totp_secret=secret))
    receipt = await PolicyDao(session, user_id).propose(workspace_id, 1, "完整正文", "测试")
    payload = {
        "draft_id": receipt.id,
        "body": "完整正文",
        "expected_version": 1,
        "current_password": "test-password",
    }
    url = f"/api/workspaces/{workspace_id}/policy"
    assert (await api_client.put(url, json=payload)).status_code == 403
    assert (
        await api_client.put(url, json={**payload, "totp_code": pyotp.TOTP(secret).now()})
    ).status_code == 200
    api_client.cookies.clear()
    assert (await api_client.get(url + "/drafts")).status_code == 307
    assert (await api_client.get("/api/search/diagnostics")).status_code == 307
