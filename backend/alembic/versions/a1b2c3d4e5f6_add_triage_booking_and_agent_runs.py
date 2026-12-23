"""add triage / booking / ai settings / agent runs

就诊闭环与可观测性的 schema 变更（阶段七）。

本 revision 新建 7 张表，顺序不可颠倒（被引用的表必须先建）：
  departments → doctors → schedules → appointments → triage_records
  → ai_settings → agent_runs

⚠️ 外键名全部显式给出 `fk_<表>_<列>`：MySQL 自动命名是 `xxx_ibfk_1`，
   序号随建表顺序变化，会让 autogenerate 反复生成噪音（见 database.NAMING_CONVENTION）。

⚠️ appointments.triage_id 与 triage_records.appointment_id **刻意不建外键**：
   两表互相引用会形成循环依赖，降级顺序也会变复杂；它们是弱关联，
   允许分诊记录先于预约存在、预约被删后分诊记录仍保留。

Revision ID: a1b2c3d4e5f6
Revises: 7c4d9e1a2b30
Create Date: 2026-11-20

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = 'a1b2c3d4e5f6'
down_revision: Union[str, Sequence[str], None] = '7c4d9e1a2b30'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    # 1) 科室字典
    op.create_table(
        'departments',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False, comment='科室ID'),
        sa.Column('name', sa.String(length=64), nullable=False, comment='科室名称'),
        sa.Column('description', sa.String(length=255), nullable=True, comment='科室简介'),
        sa.Column('created_at', sa.DateTime(), nullable=True, comment='创建时间'),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_departments')),
        sa.UniqueConstraint('name', name='uq_departments_name'),
    )

    # 2) 医生
    op.create_table(
        'doctors',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False, comment='医生ID'),
        sa.Column('department_id', sa.Integer(), nullable=False, comment='所属科室ID'),
        sa.Column('name', sa.String(length=64), nullable=False, comment='医生姓名'),
        sa.Column('title', sa.String(length=32), nullable=False, comment='职称'),
        sa.Column('specialty', sa.String(length=255), nullable=True, comment='擅长方向'),
        sa.Column('introduction', sa.Text(), nullable=True, comment='医生简介'),
        sa.Column('fee', sa.Integer(), nullable=False, comment='挂号费(元)'),
        sa.Column('active', sa.Boolean(), nullable=False, comment='是否在岗'),
        sa.Column('created_at', sa.DateTime(), nullable=True, comment='创建时间'),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_doctors')),
        sa.ForeignKeyConstraint(
            ['department_id'], ['departments.id'],
            name='fk_doctors_department_id', ondelete='CASCADE',
        ),
    )
    op.create_index('ix_doctors_department_id', 'doctors', ['department_id'], unique=False)

    # 3) 排班号源
    op.create_table(
        'schedules',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False, comment='排班ID'),
        sa.Column('doctor_id', sa.Integer(), nullable=False, comment='医生ID'),
        sa.Column('work_date', sa.Date(), nullable=False, comment='出诊日期'),
        sa.Column('period', sa.String(length=8), nullable=False, comment='时段: 上午|下午'),
        sa.Column('total_num', sa.Integer(), nullable=False, comment='总号源数'),
        sa.Column('remain_num', sa.Integer(), nullable=False, comment='剩余号源数'),
        sa.Column('version', sa.Integer(), nullable=False, comment='乐观锁版本号'),
        sa.Column('created_at', sa.DateTime(), nullable=True, comment='创建时间'),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_schedules')),
        sa.ForeignKeyConstraint(
            ['doctor_id'], ['doctors.id'],
            name='fk_schedules_doctor_id', ondelete='CASCADE',
        ),
        sa.UniqueConstraint(
            'doctor_id', 'work_date', 'period',
            name='uq_schedules_doctor_date_period',
        ),
    )
    op.create_index('ix_schedules_doctor_id', 'schedules', ['doctor_id'], unique=False)
    op.create_index(
        'idx_schedules_date_remain', 'schedules', ['work_date', 'remain_num'], unique=False
    )

    # 4) 预约（保留快照，排班删除后 schedule_id 置空）
    op.create_table(
        'appointments',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False, comment='预约ID'),
        sa.Column('user_id', sa.Integer(), nullable=False, comment='预约用户ID'),
        sa.Column('schedule_id', sa.Integer(), nullable=True, comment='排班ID(排班删除后置空)'),
        sa.Column('triage_id', sa.Integer(), nullable=True, comment='来源分诊记录ID(弱关联)'),
        sa.Column('doctor_name', sa.String(length=64), nullable=False, comment='医生姓名快照'),
        sa.Column('department_name', sa.String(length=64), nullable=False, comment='科室名称快照'),
        sa.Column('work_date', sa.Date(), nullable=False, comment='就诊日期快照'),
        sa.Column('period', sa.String(length=8), nullable=False, comment='时段快照'),
        sa.Column('fee', sa.Integer(), nullable=False, comment='挂号费快照(元)'),
        sa.Column('status', sa.String(length=16), nullable=False, comment='状态: booked|cancelled'),
        sa.Column('created_at', sa.DateTime(), nullable=True, comment='预约时间'),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_appointments')),
        sa.ForeignKeyConstraint(
            ['user_id'], ['users.id'],
            name='fk_appointments_user_id', ondelete='CASCADE',
        ),
        sa.ForeignKeyConstraint(
            ['schedule_id'], ['schedules.id'],
            name='fk_appointments_schedule_id', ondelete='SET NULL',
        ),
    )
    op.create_index('ix_appointments_user_id', 'appointments', ['user_id'], unique=False)
    op.create_index('ix_appointments_schedule_id', 'appointments', ['schedule_id'], unique=False)
    op.create_index(
        'idx_appointments_user_time', 'appointments', ['user_id', 'created_at'], unique=False
    )

    # 5) 分诊记录
    op.create_table(
        'triage_records',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False, comment='分诊记录ID'),
        sa.Column('user_id', sa.Integer(), nullable=False, comment='用户ID'),
        sa.Column('question', sa.Text(), nullable=False, comment='用户主诉'),
        sa.Column('age', sa.Integer(), nullable=True, comment='年龄'),
        sa.Column('sex', sa.String(length=8), nullable=True, comment='性别'),
        sa.Column('duration', sa.String(length=64), nullable=True, comment='病程'),
        sa.Column('department', sa.String(length=64), nullable=False, comment='推荐科室'),
        sa.Column('confidence', sa.Float(), nullable=False, comment='置信度 0~1'),
        sa.Column('urgency', sa.String(length=16), nullable=False, comment='紧急度'),
        sa.Column('reason', sa.String(length=500), nullable=True, comment='推荐理由'),
        sa.Column('symptoms', sa.Text(), nullable=True, comment='抽取的症状(JSON)'),
        sa.Column('candidates', sa.Text(), nullable=True, comment='候选科室(JSON)'),
        sa.Column('sources', sa.Text(), nullable=True, comment='检索来源(JSON)'),
        sa.Column('tool_calls', sa.Text(), nullable=True, comment='工具调用轨迹(JSON)'),
        sa.Column('trace', sa.Text(), nullable=True, comment='分诊步骤轨迹(JSON)'),
        sa.Column('status', sa.String(length=16), nullable=False, comment='状态: open|converted'),
        sa.Column('appointment_id', sa.Integer(), nullable=True, comment='转化后的预约ID(弱关联)'),
        sa.Column('created_at', sa.DateTime(), nullable=True, comment='创建时间'),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_triage_records')),
        sa.ForeignKeyConstraint(
            ['user_id'], ['users.id'],
            name='fk_triage_records_user_id', ondelete='CASCADE',
        ),
    )
    op.create_index('ix_triage_records_user_id', 'triage_records', ['user_id'], unique=False)
    op.create_index(
        'idx_triage_user_time', 'triage_records', ['user_id', 'created_at'], unique=False
    )

    # 6) AI 热配置
    op.create_table(
        'ai_settings',
        sa.Column('key', sa.String(length=64), nullable=False, comment='配置键'),
        sa.Column('value', sa.Text(), nullable=False, comment='配置值'),
        sa.Column('updated_at', sa.DateTime(), nullable=True, comment='最后更新时间'),
        sa.PrimaryKeyConstraint('key', name=op.f('pk_ai_settings')),
    )

    # 7) Agent 运行观测
    op.create_table(
        'agent_runs',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False, comment='运行ID'),
        sa.Column('user_id', sa.Integer(), nullable=True, comment='用户ID(机器身份可为空)'),
        sa.Column('kind', sa.String(length=16), nullable=False, comment='类型: chat|triage'),
        sa.Column('status', sa.String(length=16), nullable=False, comment='状态'),
        sa.Column('question', sa.Text(), nullable=True, comment='用户输入'),
        sa.Column('answer_chars', sa.Integer(), nullable=False, comment='回答字符数'),
        sa.Column('elapsed_ms', sa.Integer(), nullable=False, comment='耗时毫秒'),
        sa.Column('model', sa.String(length=64), nullable=True, comment='实际使用的模型'),
        sa.Column('sources_count', sa.Integer(), nullable=False, comment='引用条数'),
        sa.Column('trace', sa.Text(), nullable=True, comment='轨迹(JSON)'),
        sa.Column('error', sa.String(length=500), nullable=True, comment='错误摘要'),
        sa.Column('created_at', sa.DateTime(), nullable=True, comment='发生时间'),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_agent_runs')),
    )
    op.create_index('ix_agent_runs_user_id', 'agent_runs', ['user_id'], unique=False)
    op.create_index(
        'idx_agent_runs_kind_time', 'agent_runs', ['kind', 'created_at'], unique=False
    )


def downgrade() -> None:
    """Downgrade schema（按外键依赖逆序删表；不单独 drop_index 避免 MySQL 1553 错误）。"""
    op.drop_table('agent_runs')
    op.drop_table('ai_settings')
    op.drop_table('triage_records')
    op.drop_table('appointments')
    op.drop_table('schedules')
    op.drop_table('doctors')
    op.drop_table('departments')
