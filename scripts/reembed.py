import asyncio
from collections import Counter

from sqlalchemy import select

from memlord.config import settings
from memlord.dao import MemoryDao
from memlord.db import session
from memlord.embeddings import embedding_pool
from memlord.filters import current_embedding, not_expired
from memlord.models import Memory


async def main() -> None:
    query = select(Memory.id, Memory.created_by).where(not_expired()).order_by(Memory.id)
    if settings.remote_embedding_configured:
        query = query.where(~current_embedding())
    async with session() as s:
        rows = (await s.execute(query)).all()

    counts = Counter()
    async with embedding_pool():
        for mid, creator in rows:
            async with session() as s:
                status = await MemoryDao(s, creator).reembed(mid)
            counts[status] += 1
            if status not in {"ready", "current", "skipped"}:
                print(f"id={mid} {status}", flush=True)
            if status in {"http_401", "http_402", "http_403"}:
                break
    print(f"eligible={len(rows)} results={dict(counts)}")
    if counts.keys() - {"ready", "current", "skipped"}:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
