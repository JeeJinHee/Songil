"""add order_items

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-25 20:30:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = '0004'
down_revision: Union[str, Sequence[str], None] = '0003'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

goals = sa.table('order_goals', sa.column('id', sa.Integer), sa.column('menu', sa.String),
                 sa.column('options', sa.JSON), sa.column('quantity', sa.Integer))
items = sa.table('order_items', sa.column('id', sa.Integer), sa.column('goal_id', sa.Integer),
                 sa.column('menu', sa.String), sa.column('temperature', sa.String),
                 sa.column('options', sa.JSON), sa.column('quantity', sa.Integer))


def upgrade() -> None:
    op.create_table('order_items',
    sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
    sa.Column('goal_id', sa.Integer(), nullable=False),
    sa.Column('menu', sa.String(length=100), nullable=False),
    sa.Column('temperature', sa.String(length=10), nullable=True),
    sa.Column('options', sa.JSON(), nullable=False),
    sa.Column('quantity', sa.Integer(), nullable=False),
    sa.ForeignKeyConstraint(['goal_id'], ['order_goals.id'], ),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_order_items_goal_id'), 'order_items', ['goal_id'], unique=False)

    # 저장돼 있던 주문 옮기기
    conn = op.get_bind()
    for goal in conn.execute(sa.select(goals).where(goals.c.menu.is_not(None))).all():
        options = dict(goal.options or {})
        temperature = {'아이스': 'ICE', '따뜻한': 'HOT'}.get(options.pop('온도', None))
        conn.execute(items.insert().values(
            goal_id=goal.id, menu=goal.menu, temperature=temperature, options=options, quantity=goal.quantity))

    with op.batch_alter_table('order_goals') as batch_op:
        batch_op.drop_column('menu')
        batch_op.drop_column('options')
        batch_op.drop_column('quantity')

    with op.batch_alter_table('guide_steps') as batch_op:
        batch_op.add_column(sa.Column('order_item_id', sa.Integer(), nullable=True))
        batch_op.create_foreign_key('guide_steps_order_item_id_fkey', 'order_items', ['order_item_id'], ['id'], ondelete='SET NULL')


def downgrade() -> None:
    with op.batch_alter_table('guide_steps') as batch_op:
        batch_op.drop_constraint('guide_steps_order_item_id_fkey', type_='foreignkey')
        batch_op.drop_column('order_item_id')

    with op.batch_alter_table('order_goals') as batch_op:
        batch_op.add_column(sa.Column('menu', sa.String(length=100), nullable=True))
        batch_op.add_column(sa.Column('options', sa.JSON(), server_default='{}', nullable=False))
        batch_op.add_column(sa.Column('quantity', sa.Integer(), server_default='1', nullable=False))

    # 예전 구조는 메뉴를 하나만 저장해서 첫 번째 메뉴만 남김
    conn = op.get_bind()
    moved = set()
    for item in conn.execute(sa.select(items).order_by(items.c.id)).all():
        if item.goal_id in moved:
            continue
        moved.add(item.goal_id)
        options = dict(item.options or {})
        if item.temperature:
            options['온도'] = {'ICE': '아이스', 'HOT': '따뜻한'}[item.temperature]
        conn.execute(goals.update().where(goals.c.id == item.goal_id).values(
            menu=item.menu, options=options, quantity=item.quantity))

    op.drop_index(op.f('ix_order_items_goal_id'), table_name='order_items')
    op.drop_table('order_items')
