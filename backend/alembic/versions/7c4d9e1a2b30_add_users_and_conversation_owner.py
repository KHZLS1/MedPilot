"""add users table + conversations.user_id

阶段五 / T57：用户鉴权与数据隔离的 schema 变更。

本 revision 分四步，顺序不可交换
--------------------------------
1. 建 `users` 表（唯一约束 `uq_users_username`）。
2. 给 `conversations` 加**可空**的 `user_id` + 索引。
3. 建占位用户 `legacy` 并把存量会话回填给它（手写 DML）。
4. 把 `user_id` 收紧为 NOT NULL 并补外键（ON DELETE CASCADE）。

⚠️ 为什么不能一步 `ALTER ... NOT NULL`：真库里已有 68 个会话，直接加非空列会因为
   已有行的 NULL 值而失败。`alembic revision --autogenerate` **不会**生成第 3 步的
   回填 DML，所以这里手写。

⚠️ 约束名必须显式给（`fk_conversations_user_id`）：否则 MySQL 自动命名为
   `conversations_ibfk_1`，序号取决于建表顺序 —— 那正是 `database.py` 的
   `NAMING_CONVENTION` 注释里解释过的坑。

⚠️ 占位账号的密码写 `'!locked!'` 而不是一个真哈希：它**不是**合法 bcrypt 串，
   `auth.verify_password` 会走异常分支返回 False ⇒ 这个账号永远登不进去。
   存量数据只是"挂"在它名下，不应该有人能登进去看到它们。

Revision ID: 7c4d9e1a2b30
Revises: 0f6e3b0d0396
Create Date: 2026-09-28

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import mysql

# revision identifiers, used by Alembic.
revision: str = '7c4d9e1a2b30'
down_revision: Union[str, Sequence[str], None] = '0f6e3b0d0396'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# 存量会话的托管账号。密码是"不可能被校验通过"的占位串（见文件头说明）。
LEGACY_USERNAME = "legacy"
LEGACY_PASSWORD_HASH = "!locked!"


def upgrade() -> None:
    """Upgrade schema."""
    # 1) users 表
    op.create_table(
        'users',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False, comment='用户ID'),
        sa.Column('username', sa.String(length=64), nullable=False, comment='用户名'),
        sa.Column('password_hash', sa.String(length=255), nullable=False, comment='bcrypt 口令哈希'),
        sa.Column('role', sa.String(length=16), nullable=False, comment='角色: user|admin'),
        sa.Column('created_at', sa.DateTime(), nullable=True, comment='注册时间'),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_users')),
        sa.UniqueConstraint('username', name='uq_users_username'),
    )

    # 2) 先加可空列（真库已有数据，非空列加不上）
    op.add_column(
        'conversations',
        sa.Column('user_id', sa.Integer(), nullable=True, comment='所属用户ID'),
    )
    op.create_index(op.f('ix_conversations_user_id'), 'conversations', ['user_id'], unique=False)

    # 3) 占位用户 + 回填存量会话
    op.execute(
        "INSERT INTO users (username, password_hash, role, created_at) "
        f"VALUES ('{LEGACY_USERNAME}', '{LEGACY_PASSWORD_HASH}', 'user', NOW())"
    )
    op.execute(
        "UPDATE conversations "
        f"SET user_id = (SELECT id FROM users WHERE username = '{LEGACY_USERNAME}') "
        "WHERE user_id IS NULL"
    )

    # 4) 收紧约束
    op.alter_column(
        'conversations', 'user_id',
        existing_type=mysql.INTEGER(),
        nullable=False,
        existing_comment='所属用户ID',
    )
    op.create_foreign_key(
        op.f('fk_conversations_user_id'), 'conversations', 'users',
        ['user_id'], ['id'], ondelete='CASCADE',
    )


def downgrade() -> None:
    """Downgrade schema.

    只回退结构。存量会话的归属信息（以及 legacy 用户）随之丢失 —— 这是不可逆的，
    与 `0f6e3b0d0396` 里"降级不还原被删的孤儿行"同一口径。
    """
    op.drop_constraint(op.f('fk_conversations_user_id'), 'conversations', type_='foreignkey')
    op.drop_index(op.f('ix_conversations_user_id'), table_name='conversations')
    op.drop_column('conversations', 'user_id')
    op.drop_table('users')
