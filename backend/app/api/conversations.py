"""会话管理路由：创建、列表、详情、删除、更新标题

阶段五 / T57：会话是**私有**的，所有接口都按 `user_id` 过滤归属。
越权访问一律返回 **404 而不是 403** —— 403 等于承认"这个 id 存在但不是你的"，
把别人的会话 id 空间变成可枚举的信息源。
"""
from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.orm import Session
from pydantic import BaseModel, Field

from ..auth import get_current_user
from ..database import get_db
from ..models import Conversation, ChatMessage, Feedback, User

router = APIRouter(prefix="/api/conversations", tags=["会话管理"])

# ===== 请求模型 =====
class CreateConversationRequest(BaseModel):
    title: str | None = Field(default=None, max_length=200)

class UpdateConversationRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)

# ===== 工具函数 =====
def _get_owned_conversation(db: Session, conv_id: int, user: User) -> Conversation:
    """按 (id, user_id) 取会话；取不到就 404。

    这是本模块所有接口的**唯一入口**：把归属过滤收在一处，就不会出现
    "列表过滤了、详情忘了过滤"这种一半隔离。
    """
    conv = (
        db.query(Conversation)
        .filter(Conversation.id == conv_id, Conversation.user_id == user.id)
        .first()
    )
    if not conv:
        raise HTTPException(status_code=404, detail="会话不存在")
    return conv


def _message_to_dict(msg: ChatMessage, feedback: dict | None = None) -> dict:
    import json
    return {
        "id": msg.id,
        "conversation_id": msg.conversation_id,
        "role": msg.role,
        "content": msg.content,
        "sources": json.loads(msg.sources) if msg.sources else None,
        "meta": msg.meta if isinstance(msg.meta, dict) else None,
        # 追问话术标记：前端据此恢复「🔎 请补充信息」徽章（阶段二）
        "is_clarification": bool(msg.is_clarification),
        "created_at": msg.created_at.isoformat() if msg.created_at else None,
        # 本条是否已有反馈：{id, thumbs}，assistant 消息可能为 null
        "feedback": feedback,
    }

def _conversation_to_dict(conv: Conversation) -> dict:
    return {
        "id": conv.id,
        "title": conv.title,
        "created_at": conv.created_at.isoformat() if conv.created_at else None,
        "updated_at": conv.updated_at.isoformat() if conv.updated_at else None,
    }

# ===== 接口 =====
@router.get("", summary="获取会话列表")
def list_conversations(
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """获取**当前用户**的会话，按最后更新时间倒序排列"""
    convs = (
        db.query(Conversation)
        .filter(Conversation.user_id == user.id)
        .order_by(Conversation.updated_at.desc(), Conversation.id.desc())
        .all()
    )
    return {
        "conversations": [_conversation_to_dict(conv) for conv in convs],
    }

@router.post("", summary="创建新会话")
def create_conversation(
    req: CreateConversationRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """创建一个新的对话会话（归属当前用户）"""
    title = (req.title or "").strip()[:200] or "新对话"
    conv = Conversation(title=title, user_id=user.id)
    db.add(conv)
    db.commit()
    db.refresh(conv)
    return _conversation_to_dict(conv)

@router.get("/{conv_id}", summary="获取会话详情")
def get_conversation(
    conv_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """获取单个会话的基本信息（仅限本人）"""
    conv = _get_owned_conversation(db, conv_id, user)
    return _conversation_to_dict(conv)

@router.put("/{conv_id}", summary="更新会话标题")
def update_conversation(
    conv_id: int,
    req: UpdateConversationRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """更新会话标题（仅限本人）"""
    title = (req.title or "").strip()
    if not title:
        raise HTTPException(status_code=400, detail="会话标题不能为空")
    conv = _get_owned_conversation(db, conv_id, user)
    conv.title = title[:200]
    db.commit()
    db.refresh(conv)
    return _conversation_to_dict(conv)

@router.delete("/{conv_id}", summary="删除会话")
async def delete_conversation(
    conv_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """删除会话及其所有消息（消息由 relationship 的 cascade 级联删除）

    同时清理该会话在 LangGraph checkpointer 里的快照 —— 那是**独立于 MySQL** 的
    sqlite 存储，不清理会一直堆积（每轮都把 docs/context 全文写进去）。
    清理失败不影响删除本身（见 checkpointer.delete_thread）。
    """
    conv = _get_owned_conversation(db, conv_id, user)

    db.delete(conv)   # cascade="all, delete-orphan" 会一并删除关联消息
    db.commit()

    # 放在业务删除**之后**：即使这步失败，会话也已经真的删掉了，
    # 不会出现"点了删除却没反应"。若删会话后仍收到该 conversation_id 的提问，
    # main.py 会按 404 处理（会话不存在），不会拿着残留快照误判成 resume。
    from ..checkpointer import delete_thread
    await delete_thread(conv_id)

    return {"deleted": conv_id}

@router.get("/{conv_id}/messages", summary="获取会话消息列表")
def list_messages(
    conv_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """获取指定会话的所有消息，按自增 ID 正序排列（避免同秒 DATETIME 排序错乱）"""
    # 归属校验：越权（含 id 不存在）一律 404，不区分两种情形
    _get_owned_conversation(db, conv_id, user)

    messages = (
        db.query(ChatMessage)
        .filter(ChatMessage.conversation_id == conv_id)
        .order_by(ChatMessage.id.asc())
        .all()
    )

    msg_ids = [m.id for m in messages]
    feedback_by_msg = (
        {
            fb.message_id: {"id": fb.id, "thumbs": fb.thumbs}
            for fb in db.query(Feedback).filter(Feedback.message_id.in_(msg_ids)).all()
        }
        if msg_ids
        else {}
    )

    return {
        "messages": [_message_to_dict(m, feedback_by_msg.get(m.id)) for m in messages]
    }