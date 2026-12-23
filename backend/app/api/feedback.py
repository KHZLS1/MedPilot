from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..auth import get_current_user, require_admin
from ..database import get_db
from ..models import Conversation, Feedback, ChatMessage, User

router = APIRouter(prefix="/api/feedback", tags=["回答反馈"])

class FeedbackRequest(BaseModel):
    message_id: int
    thumbs: str               # "up" | "down"
    corrected_answer: str | None = Field(default=None, max_length=10000)
    comment: str | None = Field(default=None, max_length=500)

def _get_valid_thumbs(thumbs: str) -> str:
    if thumbs not in ("up", "down"):
        raise HTTPException(status_code=400, detail="thumbs 仅支持 up/down")
    return thumbs


def _get_owned_assistant_message(db: Session, message_id: int, user: User) -> ChatMessage:
    """按 (消息id, 归属本人, 是助手消息) 取消息；取不到就 404。

    阶段五 / T57：把「消息不存在」「不是助手消息」「不是你的消息」统一收敛成同一个
    404。原实现里"不是助手消息"返回 400 —— 那会泄露"这个 id 是存在的"，且对越权者
    而言不同的失败形态本身就是信息。对越权者，所有失败必须是同一种表现。
    """
    msg = (
        db.query(ChatMessage)
        .join(Conversation, ChatMessage.conversation_id == Conversation.id)
        .filter(
            ChatMessage.id == message_id,
            Conversation.user_id == user.id,
            ChatMessage.role == "assistant",
        )
        .first()
    )
    if not msg:
        raise HTTPException(status_code=404, detail="消息不存在")
    return msg


@router.post("")
def submit_feedback(
    req: FeedbackRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """提交/更新反馈。幂等：同一 message_id 只保留一条，重复提交视为更新。

    ⚠️ 归属校验不可省：否则任何人都能给你的回答点👎、甚至把纠正文本写进你的消息。
    """
    _get_valid_thumbs(req.thumbs)
    _get_owned_assistant_message(db, req.message_id, user)

    existing = (
        db.query(Feedback)
        .filter(Feedback.message_id == req.message_id)
        .first()
    )
    if existing:
        existing.thumbs = req.thumbs
        existing.corrected_answer = req.corrected_answer or None
        existing.comment = req.comment or None
        fb = existing
        db.commit()
    else:
        fb = Feedback(
            message_id=req.message_id,
            thumbs=req.thumbs,
            corrected_answer=req.corrected_answer or None,
            comment=req.comment or None,
        )
        db.add(fb)
        try:
            db.commit()
        except IntegrityError:
            # 并发双击竞态：回滚后转为更新既有记录，保持幂等
            db.rollback()
            fb = db.query(Feedback).filter(Feedback.message_id == req.message_id).first()
            if not fb:
                raise
            fb.thumbs = req.thumbs
            fb.corrected_answer = req.corrected_answer or None
            fb.comment = req.comment or None
            db.commit()
    db.refresh(fb)
    return {"ok": True, "feedback_id": fb.id, "thumbs": fb.thumbs}


@router.delete("/{message_id}")
def withdraw_feedback(
    message_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """撤回反馈：撤销对某条助手消息的评价。幂等，删除不存在的反馈也返回 ok。

    归属校验同样不可省 —— 否则可以**删掉别人回答上的反馈**（破坏其评测标注）。
    """
    _get_owned_assistant_message(db, message_id, user)
    fb = db.query(Feedback).filter(Feedback.message_id == message_id).first()
    if fb:
        db.delete(fb)
        db.commit()
    return {"ok": True, "message_id": message_id}


@router.get("/stats")
def feedback_stats(
    limit: int = 50,
    offset: int = 0,
    db: Session = Depends(get_db),
    _admin: User | None = Depends(require_admin),
):
    """反馈汇总 —— 「人工介入」这条闭环的入口。

    阶段五 / T57：**改成 admin-only**。它天然是运营看板而不是终端用户功能，返回体里
    带着 `question`（用户提问原文）与 `corrected_answer`，暴露给普通用户就是泄露
    他人提问（进度表 T57 备注里记的正是这一条）。转 admin 后也不必再按用户过滤 ——
    只有管理员能看。

    只写不读的反馈表等于没做反馈：这个接口把差评连同「用户当时问的是什么」
    一起列出来，`corrected_answer`（用户自己写的正确答案，价值最高的标注数据）
    单独计数，闭环才合上。

       用户点 👎 → 落库 → GET /api/feedback/stats → 人工看 → 改 Prompt / 补语料

    查询策略：统计用一次 GROUP BY 聚合、清单分页只取当前页，回答消息用一次 IN 查回，
    question 逐条反查。相比原先把全部反馈 .all() 拉进内存再逐条 3 次查询，随反馈量
    增长的只有「当前页」的构建，避免全表加载。
    """
    limit = max(1, min(limit, 200))
    offset = max(0, offset)

    counts = (
        db.query(Feedback.thumbs, func.count(Feedback.id))
        .group_by(Feedback.thumbs)
        .all()
    )
    by_thumbs = {t: c for t, c in counts}
    up = by_thumbs.get("up", 0)
    down_total = by_thumbs.get("down", 0)
    total = up + down_total
    with_correction = (
        db.query(func.count(Feedback.id))
        .filter(Feedback.corrected_answer.isnot(None))
        .scalar()
        or 0
    )

    down_rows = (
        db.query(Feedback)
        .filter(Feedback.thumbs == "down")
        .order_by(Feedback.created_at.desc(), Feedback.id.desc())  # 同秒稳定排序
        .offset(offset)
        .limit(limit + 1)  # 多取 1 条判断是否有下一页
        .all()
    )
    has_more = len(down_rows) > limit
    down_rows = down_rows[:limit]

    if not down_rows:
        return {
            "total": total, "up": up, "down": down_total,
            "down_rate": round(down_total / total, 4) if total else 0.0,
            "with_correction": with_correction,
            "down_items": [], "offset": offset, "has_more": has_more,
        }

    # 一次 IN 查回当前页涉及的回答消息
    msg_ids = [r.message_id for r in down_rows]
    msg_map = {
        m.id: m
        for m in db.query(ChatMessage).filter(ChatMessage.id.in_(msg_ids)).all()
    }

    # 批量查回相关会话的用户提问消息，在内存里按会话+id 反查紧邻提问，消除 N+1 SQL
    conv_ids = list({m.conversation_id for m in msg_map.values()})
    user_msgs_by_conv: dict[int, list[tuple[int, str]]] = {}
    if conv_ids:
        max_msg_id = max(msg_map)
        user_rows = (
            db.query(ChatMessage.conversation_id, ChatMessage.id, ChatMessage.content)
            .filter(
                ChatMessage.conversation_id.in_(conv_ids),
                ChatMessage.role == "user",
                ChatMessage.id < max_msg_id,
            )
            .order_by(ChatMessage.id.desc())
            .all()
        )
        for cid, uid, content in user_rows:
            user_msgs_by_conv.setdefault(cid, []).append((uid, content))

    items = []
    for r in down_rows:
        msg = msg_map.get(r.message_id)
        question = None
        if msg:
            for uid, content in user_msgs_by_conv.get(msg.conversation_id, ()):
                if uid < msg.id:
                    question = content
                    break
        items.append({
            "feedback_id": r.id,
            "message_id": r.message_id,
            "question": question,
            "answer_head": (msg.content[:120] if msg else None),
            # 完整回答供前端导出标注/微调集使用（避免仅导出 120 字截断片段）
            "answer_full": (msg.content if msg else None),
            "corrected_answer": r.corrected_answer,
            "comment": r.comment,
            "thumbs": r.thumbs,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        })

    return {
        "total": total, "up": up, "down": down_total,
        "down_rate": round(down_total / total, 4) if total else 0.0,
        "with_correction": with_correction,
        "down_items": items, "offset": offset, "has_more": has_more,
    }