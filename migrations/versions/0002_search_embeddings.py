"""Hybrid PO and line-item retrieval with pgvector."""

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector

revision = "0002_search_embeddings"
down_revision = "0001_po_storage"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.create_table(
        "search_embeddings",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "po_id",
            sa.Uuid(),
            sa.ForeignKey("purchase_orders.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "item_id",
            sa.Uuid(),
            sa.ForeignKey("po_line_items.id", ondelete="CASCADE"),
            unique=True,
        ),
        sa.Column("source_key", sa.String(80), nullable=False, unique=True),
        sa.Column("source_type", sa.String(20), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column("embedding_model", sa.String(255), nullable=False),
        sa.Column("embedding", Vector(1024), nullable=False),
    )
    op.create_index("ix_search_embeddings_po_id", "search_embeddings", ["po_id"])
    op.create_index(
        "ix_search_embeddings_cosine",
        "search_embeddings",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
    op.execute(
        "CREATE INDEX ix_search_embeddings_fts ON search_embeddings USING gin (to_tsvector('simple', content))"
    )


def downgrade():
    op.drop_table("search_embeddings")
    # Keep the extension: other applications may use it.
