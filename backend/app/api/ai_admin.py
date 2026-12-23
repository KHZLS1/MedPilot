"""AI 配置中心与 Agent 运行观测（管理员接口，阶段七）。

为什么测试接口也放这里：它需要**当前生效配置**（库覆盖 + env），只有进程内
的 `ai_config` 知道这个合并结果。前端不传参，避免"界面上填了但没保存"时
测的是另一份配置。
"""
import asyncio
import time
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ..ai_config import ALLOWED_KEYS, get_public, set_values, validate_values
from ..auth import require_admin
from ..config import settings
from ..database import get_db
from ..llm import get_aux_llm, get_llm
from ..models import User
from ..observability import list_runs, run_stats, triage_stats
from ..triage import ensure_upcoming_schedules, list_upcoming_schedule_summary

router = APIRouter(prefix="/api/admin", tags=["AI 管理"])


class AiConfigRequest(BaseModel):
    values: dict[str, str] = Field(default_factory=dict)


class AiTestRequest(BaseModel):
    target: Literal["main", "aux"] = "main"


@router.get("/ai-config", summary="读取 AI 配置")
async def read_ai_config():
    return await asyncio.to_thread(get_public)


@router.put("/ai-config", summary="保存 AI 配置")
async def update_ai_config(req: AiConfigRequest):
    unknown = [k for k in req.values if k not in ALLOWED_KEYS]
    if unknown:
        raise HTTPException(status_code=400, detail=f"不支持的配置项: {', '.join(unknown)}")
    try:
        validate_values(req.values)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    try:
        updated = await asyncio.to_thread(set_values, req.values)
    except Exception as e:
        print(f"[ai_admin][错误] 保存 AI 配置失败: {type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail="保存配置失败，请检查数据库连接") from e
    return {"updated": updated, **(await asyncio.to_thread(get_public))}


@router.post("/ai-config/test", summary="测试当前模型连通性")
async def test_ai_config(req: AiTestRequest | None = None):
    """用当前生效配置发一次极短请求。默认测试主模型，也支持传 target="aux" 测辅助模型。"""
    started = time.monotonic()
    target = req.target if req else "main"

    def _ping() -> dict:
        try:
            if target == "aux":
                llm = get_aux_llm(temperature=0)
            else:
                llm = get_llm(
                    temperature=0,
                    timeout=settings.llm_aux_timeout_sec,
                    max_retries=0,
                    max_tokens=32,
                    streaming=False,
                )
            resp = llm.invoke("请只回复两个字：正常")
            content = getattr(resp, "content", resp)
            if isinstance(content, list):
                content = "".join(
                    str(item.get("text", "")) if isinstance(item, dict) else str(item)
                    for item in content
                )
            return {
                "ok": True,
                "target": target,
                "model": getattr(llm, "model_name", ""),
                "reply": str(content)[:60],
                "elapsed_ms": int((time.monotonic() - started) * 1000),
            }
        except Exception as e:
            print(f"[ai_admin][警告] 模型连通性测试失败 ({target}): {type(e).__name__}: {e}")
            return {
                "ok": False,
                "target": target,
                "error": f"{type(e).__name__}（请检查模型名、接口地址与 API Key）",
                "elapsed_ms": int((time.monotonic() - started) * 1000),
            }

    # 同步 HTTP 调用放线程池：最长会等 llm_aux_timeout_sec（15s），不能卡住事件循环
    return await asyncio.to_thread(_ping)


@router.get("/runs", summary="最近 Agent 运行")
async def read_runs(limit: int = 50, kind: str | None = None):
    return {"runs": await asyncio.to_thread(list_runs, limit=limit, kind=kind)}


@router.get("/runs/stats", summary="Agent 运行统计")
async def read_run_stats(days: int = 7):
    return await asyncio.to_thread(run_stats, days=days)


@router.get("/triage/stats", summary="分诊统计")
async def read_triage_stats(days: int = 7):
    return await asyncio.to_thread(triage_stats, days=days)


class UpdateUserRoleRequest(BaseModel):
    role: Literal["user", "admin"]


@router.get("/users", summary="用户列表（管理员）")
def list_users(db: Session = Depends(get_db)):
    users = db.query(User).order_by(User.id.asc()).all()
    return {
        "users": [
            {
                "id": u.id,
                "username": u.username,
                "role": u.role,
                "created_at": u.created_at.isoformat() if u.created_at else None,
            }
            for u in users
        ]
    }


@router.put("/users/{user_id}/role", summary="调整用户角色（管理员）")
def update_user_role(
    user_id: int,
    req: UpdateUserRoleRequest,
    db: Session = Depends(get_db),
    admin: User | None = Depends(require_admin),
):
    target = db.query(User).filter(User.id == user_id).first()
    if not target:
        raise HTTPException(status_code=404, detail="用户不存在")
    if admin is not None and target.id == admin.id and req.role != "admin":
        raise HTTPException(status_code=400, detail="不能撤销自己的管理员权限")
    target.role = req.role
    db.commit()
    db.refresh(target)
    return {
        "id": target.id,
        "username": target.username,
        "role": target.role,
        "created_at": target.created_at.isoformat() if target.created_at else None,
    }


@router.get("/schedules", summary="查看未来排班总览（管理员）")
def read_admin_schedules(days: int = 7, db: Session = Depends(get_db)):
    return list_upcoming_schedule_summary(db, days=days)


@router.post("/schedules/replenish", summary="滚动补齐未来排班号源（管理员）")
def replenish_admin_schedules(days: int = 7, db: Session = Depends(get_db)):
    created = ensure_upcoming_schedules(db, days=days)
    summary = list_upcoming_schedule_summary(db, days=days)
    return {"created": created, **summary}
