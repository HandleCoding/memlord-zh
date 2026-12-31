"""Full MCP tool pipeline: list_workspaces → policy → store → get → update → search → delete."""

import json

import pytest
from fastmcp.exceptions import ToolError

from memlord.dao.workspace import WorkspaceDao
from memlord.schemas import MemoryType


async def test_pipeline(mcp_client, session, user_id):
    # --- list_workspaces (a fresh user has exactly one personal workspace) ---
    r = await mcp_client.call_tool("list_workspaces", {})
    personal = [w for w in r.data if w.is_personal]
    assert len(personal) == 1
    personal_ws = personal[0].name

    # --- policy ---
    r = await mcp_client.call_tool("get_memory_policy", {})
    policy_version = r.data.version
    assert r.data.workspace == personal_ws

    # --- store ---
    r = await mcp_client.call_tool(
        "store_memory",
        {
            "content": "pipeline test memory",
            "memory_type": MemoryType.fact,
            "tags": ["pipeline", "test"],
            "name": "pipeline-test",
            "source": "test",
            "policy_version": policy_version,
        },
    )
    assert r.data.created is True
    assert r.data.revision == 1
    mid = r.data.name

    # --- get ---
    r = await mcp_client.call_tool("get_memory", {"name": mid})
    assert r.data.content == "pipeline test memory"
    assert r.data.memory_type == MemoryType.fact
    assert sorted(r.data.tags) == ["pipeline", "test"]
    assert r.data.revision == 1

    # --- update ---
    r = await mcp_client.call_tool(
        "update_memory",
        {
            "name": mid,
            "memory_type": MemoryType.fact,
            "content": "updated pipeline memory",
            "tags": ["pipeline", "updated"],
            "policy_version": policy_version,
            "expected_revision": 1,
        },
    )
    assert r.data.name == mid
    assert r.data.revision == 2

    r = await mcp_client.call_tool("get_memory", {"name": mid})
    assert r.data.content == "updated pipeline memory"
    assert sorted(r.data.tags) == ["pipeline", "updated"]

    # --- retrieve ---
    r = await mcp_client.call_tool(
        "retrieve_memory",
        {"query": "updated pipeline memory", "limit": 10},
    )
    names = [m.name for m in r.data]
    assert mid in names

    # --- list_memories ---
    r = await mcp_client.call_tool("list_memories", {"page": 1, "page_size": 50})
    names = [m.name for m in r.data.items]
    assert mid in names
    assert next(m for m in r.data.items if m.name == mid).revision == 2

    # --- search by tag ---
    r = await mcp_client.call_tool(
        "search_by_tag", {"tags": ["pipeline", "updated"], "operation": "AND"}
    )
    ids = [m.name for m in r.data.items]
    assert mid in ids

    # --- move to another workspace: refused while the policy is enforced ---
    target_ws = await WorkspaceDao(session, user_id).create(name="pipeline-target")
    with pytest.raises(ToolError, match="cross_workspace_move_disabled"):
        await mcp_client.call_tool(
            "move_memory",
            {"name": mid, "to_workspace": target_ws.name, "from_workspace": personal_ws},
        )

    # --- delete ---
    await mcp_client.call_tool(
        "delete_memory",
        {"name": mid, "policy_version": policy_version, "expected_revision": 2},
    )

    with pytest.raises(ToolError):
        await mcp_client.call_tool("get_memory", {"name": mid})


async def test_near_duplicate_review_and_retry(mcp_client):
    call = mcp_client.call_tool
    workspace = '设备 "A"'
    await call("create_workspace", {"name": workspace, "default_search": False})
    first = {
        "name": '上海 "设备"\\1',
        "workspace": workspace,
        "content": "上海办公室的无线电设备本周四下午三点安排例行检查。",
        "memory_type": "fact",
        "source": "test",
        "policy_version": 1,
    }
    await call("store_memory", first)
    second = {**first, "name": "北京设备", "content": first["content"].replace("上海", "北京")}
    with pytest.raises(ToolError, match="Near-duplicate found") as exc:
        await call("store_memory", second)

    message = str(exc.value)
    assert "force=true" in message
    assert "get_memory" in message
    assert first["content"] not in message
    args, _ = json.JSONDecoder().raw_decode(message[message.index("{") :])
    assert args == {"name": first["name"], "workspace": workspace}
    assert (await call("get_memory", args)).data.content == first["content"]
    assert (await call("list_memories", {"workspace": workspace})).data.total == 1
    retry = {**second, "force": True}
    assert (await call("store_memory", retry)).data.created
    same = (await call("store_memory", {**retry, "name": "副本"})).data
    assert not same.created and same.name == second["name"]
