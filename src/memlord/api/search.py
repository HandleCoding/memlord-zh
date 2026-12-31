from fastapi import APIRouter, HTTPException
from sqlalchemy import func, select

from memlord.config import settings
from memlord.dao import MemoryDao
from memlord.dao.workspace import WorkspaceDao
from memlord.db import APISessionDep
from memlord.filters import current_embedding, not_expired
from memlord.models import Memory
from memlord.schemas.api import SearchItem, SearchResponse
from memlord.search import diagnostics, hybrid_search
from memlord.ui.utils import APIUserDep

router = APIRouter(prefix="/search")


@router.get("", response_model=SearchResponse)
async def search(
    s: APISessionDep,
    user: APIUserDep,
    q: str = "",
    workspace: str | None = None,
    similarity_threshold: float = settings.sim_threshold,
) -> SearchResponse:
    if not q:
        return SearchResponse(results=[], query=q)

    try:
        workspace_ids = await WorkspaceDao(s, user.id).search_ids(workspace)
    except ValueError as e:
        raise HTTPException(404, "Workspace not found") from e
    raw = await hybrid_search(
        s,
        query=q,
        workspace_ids=workspace_ids,
        user_id=user.id,
        limit=20,
        similarity_threshold=similarity_threshold,
    )

    if not raw:
        return SearchResponse(results=[], query=q)

    ids = [r.id for r in raw]
    tags_map = await MemoryDao(s, user.id).fetch_tags(ids)
    created_map = {
        row.id: row.created_at
        for row in (
            await s.execute(select(Memory.id, Memory.created_at).where(Memory.id.in_(ids)))
        ).all()
    }

    results = [
        SearchItem(
            id=r.id,
            content=r.content,
            memory_type=r.memory_type,
            created_at=created_map[r.id].strftime("%Y-%m-%d %H:%M:%S"),
            workspace_id=r.workspace_id,
            workspace_name=r.workspace,
            tags=sorted(tags_map.get(r.id, set())),
            rrf_score=round(r.rrf_score, 4),
        )
        for r in raw
    ]

    return SearchResponse(results=results, query=q)


@router.get("/diagnostics")
async def search_diagnostics(s: APISessionDep, user: APIUserDep) -> dict:
    workspaces = await WorkspaceDao(s, user.id).list_workspaces()
    rows = await s.execute(
        select(
            Memory.workspace_id,
            func.count(),
            func.count().filter(current_embedding()),
            func.count().filter(
                ~current_embedding(),
                Memory.embedding_error.isnot(None),
                Memory.embedding_error_model == settings.embedding_model,
            ),
        )
        .where(Memory.workspace_id.in_([w.id for w in workspaces]), not_expired())
        .group_by(Memory.workspace_id)
    )
    counts = {wid: (total, ready, failed) for wid, total, ready, failed in rows}
    result = diagnostics(user.id)
    result["workspaces"] = []
    for ws in workspaces:
        total, ready, failed = counts.get(ws.id, (0, 0, 0))
        result["workspaces"].append(
            {
                "id": ws.id,
                "total": total,
                "ready": ready,
                "failed": failed,
                "pending": total - ready - failed,
            }
        )
    return result
