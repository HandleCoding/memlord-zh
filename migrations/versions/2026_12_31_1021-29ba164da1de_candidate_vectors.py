from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from pgvector.sqlalchemy import Vector


revision: str = "29ba164da1de"
down_revision: Union[str, Sequence[str], None] = "4b6e6f65ef63"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column("memories", sa.Column("embedding_candidate", Vector(1024), nullable=True))
    op.add_column("memories", sa.Column("embedding_model", sa.Text(), nullable=True))
    op.add_column("memories", sa.Column("embedding_input_version", sa.Integer(), nullable=True))
    op.add_column("memories", sa.Column("embedding_revision", sa.Integer(), nullable=True))
    op.add_column("memories", sa.Column("embedding_error", sa.Text(), nullable=True))
    op.add_column("memories", sa.Column("embedding_error_model", sa.Text(), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("memories", "embedding_error_model")
    op.drop_column("memories", "embedding_error")
    op.drop_column("memories", "embedding_revision")
    op.drop_column("memories", "embedding_input_version")
    op.drop_column("memories", "embedding_model")
    op.drop_column("memories", "embedding_candidate")
