"""数据库模型：上传文档元数据、会话与消息

⚠️ 本文件是 schema 的**唯一声明**（`alembic revision --autogenerate` 以它为准）。
   改字段后请立刻生成迁移；反过来，手工在库里执行 DDL 也要同步写回这里，
   否则 autogenerate 会一直报漂移（本项目已踩过：真库里多出 content_hash 的
   唯一索引与 feedback 的复合索引，而 models 没写）。
"""
from datetime import datetime

from sqlalchemy import (
    CHAR,
    Boolean,
    Column,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import relationship

from .database import Base

class User(Base):
    """用户表（阶段五 / T57）。

    `role` 取 user|admin：admin 才能看反馈看板、上传/删除语料、触发入库、看展示大屏
    （语料是公共的，只有管理权限之分 —— 见实施计划 §1 决策 C）。
    """
    __tablename__ = "users"
    __table_args__ = (UniqueConstraint("username", name="uq_users_username"),)

    id = Column(Integer, primary_key=True, autoincrement=True, comment="用户ID")
    username = Column(String(64), nullable=False, comment="用户名")
    # bcrypt 产物恒为 60 字节，留余量到 255 以便日后换更长的哈希方案
    password_hash = Column(String(255), nullable=False, comment="bcrypt 口令哈希")
    role = Column(String(16), nullable=False, default="user", comment="角色: user|admin")
    created_at = Column(DateTime, default=datetime.now, comment="注册时间")


class UploadedDocument(Base):
    """上传文档元数据表（文件本身保留在磁盘 uploads/ 目录）"""
    __tablename__ = "uploaded_documents"
    # 内容哈希唯一：同一份文件重复上传直接挡在库层面（接口层给 409）。
    # 这里保留显式名而不是交给命名的约定：该索引名已被 README 的升级 SQL 引用，
    # 改名会让文档失效，收益不值。
    __table_args__ = (
        UniqueConstraint("content_hash", name="uq_uploads_content_hash"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True, comment="主键ID")
    filename = Column(String(255), nullable=False, comment="文件名")
    file_size = Column(Integer, nullable=False, comment="文件大小(字节)")
    file_type = Column(String(20), nullable=False, comment="文件扩展名")
    file_path = Column(String(500), nullable=False, comment="磁盘存储路径")
    uploaded_at = Column(DateTime, default=datetime.now, comment="上传时间")
    # CHAR 而非 VARCHAR：SHA-256 十六进制串定长 64，CHAR 更贴合且比较更快
    content_hash = Column(CHAR(64), nullable=True, comment="文件内容 SHA-256")

class Conversation(Base):
    """对话会话表"""
    __tablename__ = "conversations"

    id = Column(Integer, primary_key=True, autoincrement=True, comment="会话ID")
    # 归属（阶段五 / T57）：会话是**私有**的，语料是公共的。
    # ⚠️ 刻意**不**给 chat_messages / feedback 加冗余 user_id：消息归属由
    # conversation_id 传递即可，多一列就多一个不一致的机会（改了会话归属忘了改消息）。
    # 查询侧统一走 join → conversations.user_id。
    user_id = Column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
        comment="所属用户ID",
    )
    title = Column(String(200), nullable=False, default="新对话", comment="会话标题")
    history_summary = Column(JSON, nullable=True)
    history_summary_cursor = Column(Integer, nullable=False, default=0, server_default="0")
    created_at = Column(DateTime, default=datetime.now, comment="创建时间")
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now, comment="最后更新时间")

    # 删除会话时由 ORM 级联删除其所有消息，避免遗留孤儿数据；按 id 排序避免同秒乱序
    messages = relationship(
        "ChatMessage",
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="ChatMessage.id",
    )

class ChatMessage(Base):
    """对话消息表"""
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, autoincrement=True, comment="消息ID")
    conversation_id = Column(
        Integer,
        ForeignKey("conversations.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
        comment="所属会话ID",
    )
    role = Column(String(20), nullable=False, comment="角色: user/assistant")
    content = Column(Text, nullable=False, comment="消息内容")
    sources = Column(Text, nullable=True, comment="引用来源(JSON字符串)")
    meta = Column(JSON, nullable=True, comment="思考过程/用时/改写词/检索链路/节点耗时等展示元数据")
    # 阶段二：证据不足时后端 interrupt 追问，追问话术也作为一条助手消息落库。
    # 没有这个标记，前端刷新后只能把它当普通回答渲染，「🔎 请补充信息」徽章丢失。
    is_clarification = Column(
        Boolean,
        nullable=False,
        default=False,
        comment="本条是否为证据不足的追问话术（阶段二）",
    )
    created_at = Column(DateTime, default=datetime.now, comment="创建时间")

    conversation = relationship("Conversation", back_populates="messages")

class Feedback(Base):
    """回答反馈表：用户对助手回答的客观评价与纠错"""
    __tablename__ = "feedback"
    # 一条助手消息只允许一条反馈：重复点 👍/👎 在库层面直接挡掉，
    # 业务上重复提交更新同一条记录而非再插一行（见 api/feedback.py submit_feedback）。
    # 另有一条 (thumbs, created_at) 复合索引，服务反馈看板的"按评价 + 时间"统计，
    # 之前只存在于真库、没进 models —— 那正是 autogenerate 报"要删掉它"的原因。
    __table_args__ = (
        UniqueConstraint("message_id", name="uq_feedback_message_id"),
        Index("idx_feedback_thumbs_time", "thumbs", "created_at"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True, comment="主键ID")
    message_id = Column(
        Integer,
        ForeignKey("chat_messages.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
        comment="关联助手消息ID",
    )
    thumbs = Column(String(10), nullable=False, comment="评价: up/down")
    corrected_answer = Column(Text, nullable=True, comment="用户纠错文本(可选)")
    comment = Column(String(500), nullable=True, comment="补充说明")
    created_at = Column(DateTime, default=datetime.now, comment="提交时间")


# ============================================================================
# 就诊闭环（智能分诊 / 预约挂号）
# ============================================================================
# 这一组表把「问答」延伸到「就诊」：科室字典 → 医生 → 排班号源 → 预约，
# 分诊记录则保存每次推荐的可解释依据（规则命中、检索来源、LLM 原话）。
#
# ⚠️ 预约里**刻意存快照**（doctor_name / department_name / work_date / period / fee）：
# 排班是可变的（医生换诊室、调价、改时段），只留 schedule_id 的话历史预约会随
# 排班一起变 —— 用户看到的"我约了什么"必须是他下单那一刻的事实。
#
# ⚠️ appointments.triage_id 与 triage_records.appointment_id **不建外键**：
# 两张表互相引用会形成循环依赖，MySQL 建表顺序和 Alembic 降级都会变复杂。
# 它们只是弱关联，业务上允许分诊记录先于预约存在、预约被删后分诊记录仍保留。

class Department(Base):
    """科室字典。`name` 与语料 metadata.department 对齐，检索候选才能落到真实科室。"""
    __tablename__ = "departments"
    __table_args__ = (UniqueConstraint("name", name="uq_departments_name"),)

    id = Column(Integer, primary_key=True, autoincrement=True, comment="科室ID")
    name = Column(String(64), nullable=False, comment="科室名称")
    description = Column(String(255), nullable=True, comment="科室简介")
    created_at = Column(DateTime, default=datetime.now, comment="创建时间")

    doctors = relationship(
        "Doctor",
        back_populates="department",
        cascade="all, delete-orphan",
    )


class Doctor(Base):
    """医生。`fee` 用整数元，避免 Decimal 在 JSON 序列化上的额外处理。"""
    __tablename__ = "doctors"

    id = Column(Integer, primary_key=True, autoincrement=True, comment="医生ID")
    department_id = Column(
        Integer,
        ForeignKey("departments.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
        comment="所属科室ID",
    )
    name = Column(String(64), nullable=False, comment="医生姓名")
    title = Column(String(32), nullable=False, default="主治医师", comment="职称")
    specialty = Column(String(255), nullable=True, comment="擅长方向")
    introduction = Column(Text, nullable=True, comment="医生简介")
    fee = Column(Integer, nullable=False, default=20, comment="挂号费(元)")
    active = Column(Boolean, nullable=False, default=True, comment="是否在岗")
    created_at = Column(DateTime, default=datetime.now, comment="创建时间")

    department = relationship("Department", back_populates="doctors")
    schedules = relationship(
        "Schedule",
        back_populates="doctor",
        cascade="all, delete-orphan",
    )


class Schedule(Base):
    """排班号源。`version` 是乐观锁，预约时用它防止并发超卖。"""
    __tablename__ = "schedules"
    __table_args__ = (
        UniqueConstraint(
            "doctor_id", "work_date", "period",
            name="uq_schedules_doctor_date_period",
        ),
        Index("idx_schedules_date_remain", "work_date", "remain_num"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True, comment="排班ID")
    doctor_id = Column(
        Integer,
        ForeignKey("doctors.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
        comment="医生ID",
    )
    work_date = Column(Date, nullable=False, comment="出诊日期")
    period = Column(String(8), nullable=False, comment="时段: 上午|下午")
    total_num = Column(Integer, nullable=False, default=20, comment="总号源数")
    remain_num = Column(Integer, nullable=False, default=20, comment="剩余号源数")
    version = Column(Integer, nullable=False, default=0, comment="乐观锁版本号")
    created_at = Column(DateTime, default=datetime.now, comment="创建时间")

    doctor = relationship("Doctor", back_populates="schedules")


class Appointment(Base):
    """预约。状态只认 booked|cancelled；取消后不删除记录，保留就诊历史。"""
    __tablename__ = "appointments"
    __table_args__ = (
        Index("idx_appointments_user_time", "user_id", "created_at"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True, comment="预约ID")
    user_id = Column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
        comment="预约用户ID",
    )
    # 排班被删时置空，但快照字段仍完整 —— 历史预约不能因为排班消失而变成空白
    schedule_id = Column(
        Integer,
        ForeignKey("schedules.id", ondelete="SET NULL"),
        index=True,
        nullable=True,
        comment="排班ID(排班删除后置空)",
    )
    triage_id = Column(Integer, nullable=True, comment="来源分诊记录ID(弱关联)")
    doctor_name = Column(String(64), nullable=False, comment="医生姓名快照")
    department_name = Column(String(64), nullable=False, comment="科室名称快照")
    work_date = Column(Date, nullable=False, comment="就诊日期快照")
    period = Column(String(8), nullable=False, comment="时段快照")
    fee = Column(Integer, nullable=False, default=0, comment="挂号费快照(元)")
    status = Column(String(16), nullable=False, default="booked", comment="状态: booked|cancelled")
    created_at = Column(DateTime, default=datetime.now, comment="预约时间")


class TriageRecord(Base):
    """分诊记录：保存结构化结论与可解释轨迹，供复盘与统计。"""
    __tablename__ = "triage_records"
    __table_args__ = (
        Index("idx_triage_user_time", "user_id", "created_at"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True, comment="分诊记录ID")
    user_id = Column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
        comment="用户ID",
    )
    question = Column(Text, nullable=False, comment="用户主诉")
    age = Column(Integer, nullable=True, comment="年龄")
    sex = Column(String(8), nullable=True, comment="性别")
    duration = Column(String(64), nullable=True, comment="病程")
    department = Column(String(64), nullable=False, comment="推荐科室")
    confidence = Column(Float, nullable=False, default=0.0, comment="置信度 0~1")
    urgency = Column(String(16), nullable=False, default="routine", comment="紧急度: emergency|urgent|routine")
    reason = Column(String(500), nullable=True, comment="推荐理由")
    symptoms = Column(Text, nullable=True, comment="抽取的症状(JSON)")
    candidates = Column(Text, nullable=True, comment="候选科室(JSON)")
    sources = Column(Text, nullable=True, comment="检索来源(JSON)")
    tool_calls = Column(Text, nullable=True, comment="工具调用轨迹(JSON)")
    trace = Column(Text, nullable=True, comment="分诊步骤轨迹(JSON)")
    status = Column(String(16), nullable=False, default="open", comment="状态: open|converted")
    appointment_id = Column(Integer, nullable=True, comment="转化后的预约ID(弱关联)")
    created_at = Column(DateTime, default=datetime.now, comment="创建时间")


# ============================================================================
# 管理端：AI 热配置 + Agent 运行观测
# ============================================================================

class AiSetting(Base):
    """AI 配置键值表。空值不入库（= 未覆盖），读取侧回退 env/代码默认值。"""
    __tablename__ = "ai_settings"

    key = Column(String(64), primary_key=True, comment="配置键")
    value = Column(Text, nullable=False, default="", comment="配置值")
    updated_at = Column(
        DateTime, default=datetime.now, onupdate=datetime.now, comment="最后更新时间"
    )


class AgentRun(Base):
    """单次 Agent 运行记录（问答 / 分诊）。失败只丢一行观测，不影响业务。"""
    __tablename__ = "agent_runs"
    __table_args__ = (
        Index("idx_agent_runs_kind_time", "kind", "created_at"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True, comment="运行ID")
    user_id = Column(Integer, nullable=True, index=True, comment="用户ID(机器身份可为空)")
    kind = Column(String(16), nullable=False, comment="类型: chat|triage")
    status = Column(String(16), nullable=False, default="ok", comment="状态: ok|error|timeout|emergency")
    question = Column(Text, nullable=True, comment="用户输入")
    answer_chars = Column(Integer, nullable=False, default=0, comment="回答字符数")
    elapsed_ms = Column(Integer, nullable=False, default=0, comment="耗时毫秒")
    model = Column(String(64), nullable=True, comment="实际使用的模型")
    sources_count = Column(Integer, nullable=False, default=0, comment="引用条数")
    trace = Column(Text, nullable=True, comment="轨迹(JSON)")
    error = Column(String(500), nullable=True, comment="错误摘要")
    created_at = Column(DateTime, default=datetime.now, comment="发生时间")
