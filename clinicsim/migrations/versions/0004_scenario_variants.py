"""scenario variants: parent_scenario_id and fault_type

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-25 00:00:00

Both nullable: clean scenarios, and every scenario stored before variants existed, have
neither.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
import sqlmodel  # noqa: F401  (AutoString in generated column types)


# revision identifiers, used by Alembic.
revision: str = '0004'
down_revision: Union[str, Sequence[str], None] = '0003'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    with op.batch_alter_table('scenarios', schema=None) as batch_op:
        batch_op.add_column(sa.Column('parent_scenario_id', sqlmodel.sql.sqltypes.AutoString(), nullable=True))
        batch_op.add_column(sa.Column('fault_type', sqlmodel.sql.sqltypes.AutoString(), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    with op.batch_alter_table('scenarios', schema=None) as batch_op:
        batch_op.drop_column('fault_type')
        batch_op.drop_column('parent_scenario_id')
