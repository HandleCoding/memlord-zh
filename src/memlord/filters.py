from sqlalchemy import and_, or_

from memlord.config import settings
from memlord.models import Memory
from memlord.utils.dt import utcnow

INPUT_VERSION = 1


def current_embedding():
    return and_(
        Memory.embedding_candidate.isnot(None),
        Memory.embedding_model == settings.embedding_model,
        Memory.embedding_input_version == INPUT_VERSION,
        Memory.embedding_revision == Memory.revision,
    ).is_(True)


def not_expired(model=Memory):
    """SQL condition matching memories that have not expired.

    A memory is active when it has no expiry (`expires_at IS NULL`) or its
    expiry is still in the future. Compared against naive-UTC `utcnow()` to
    match the `expires_at` column type.

    Pass an `aliased(Memory)` as `model` to apply the condition to that alias
    in self-join queries.
    """
    return or_(model.expires_at.is_(None), model.expires_at > utcnow())
