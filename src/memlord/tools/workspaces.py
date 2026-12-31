from fastmcp import FastMCP
from mcp.types import ToolAnnotations
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from memlord.auth import MCPUserDep
from memlord.dao.workspace import WorkspaceDao
from memlord.db import MCPSessionDep
from memlord.schemas import WorkspaceInfo

mcp = FastMCP()


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False))
async def list_workspaces(
    s: AsyncSession = MCPSessionDep,  # type: ignore[assignment]
    uid: int = MCPUserDep,  # type: ignore[assignment]
) -> list[WorkspaceInfo]:
    """List all workspaces you are a member of (including those with default_search=false)."""
    return await WorkspaceDao(s, uid).list_workspaces()


@mcp.tool(annotations=ToolAnnotations(destructiveHint=False))
async def create_workspace(
    name: str,
    description: str | None = None,
    default_search: bool = True,
    s: AsyncSession = MCPSessionDep,
    uid: int = MCPUserDep,
) -> WorkspaceInfo:
    """Create only on explicit request. Check list_workspaces first and reuse a matching space.
    Pass default_search=false for logs, tests and temporary spaces. Read the new policy.
    """
    try:
        async with s.begin_nested():
            return await WorkspaceDao(s, uid).create(name, description, default_search)
    except IntegrityError as e:
        if e.orig.sqlstate != "23505":
            raise
        raise ValueError("Workspace name unavailable") from None


@mcp.tool()
async def update_workspace(
    workspace_id: int,
    new_name: str | None = None,
    description: str | None = None,
    default_search: bool | None = None,
    s: AsyncSession = MCPSessionDep,
    uid: int = MCPUserDep,
) -> WorkspaceInfo:
    """On explicit request change your own default scope, or owner-only name/description.
    Warn about clients using the old name before renaming. Omit unchanged fields.
    An empty description clears it. This never changes the policy or permissions.
    """
    try:
        async with s.begin_nested():
            return await WorkspaceDao(s, uid).update_settings(
                workspace_id, new_name, description, default_search
            )
    except IntegrityError as e:
        if e.orig.sqlstate != "23505":
            raise
        raise ValueError("Workspace name unavailable") from None
