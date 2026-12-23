"""智能分诊 / 预约挂号路由（阶段七）。

所有接口都按 `user_id` 过滤归属：预约与分诊记录都是**私有**的，越权一律
404（与 conversations 同一口径，不把 id 空间变成可枚举的信息源）。

分诊是同步阻塞链路（检索 + LLM），所以放进线程池并**新建独立 session**：
请求作用域的 `db` 不能跨线程共享。
"""
import asyncio

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import and_, func
from sqlalchemy.orm import Session

from ..ai_config import use_user_llm_context
from ..auth import get_current_user
from ..config import settings
from ..database import SessionLocal, get_db
from ..models import Department, Doctor, User
from ..rate_limit import enforce_llm_rate_limit
from ..triage import (
    BookingError,
    book_appointment,
    cancel_appointment,
    list_appointments,
    list_triage_history,
    run_triage,
)

router = APIRouter(prefix="/api", tags=["智能分诊"])


class TriageRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000, description="主诉")
    age: int | None = Field(default=None, ge=0, le=120)
    sex: str | None = Field(default=None, max_length=8)
    duration: str | None = Field(default=None, max_length=64)


class AppointmentRequest(BaseModel):
    schedule_id: int = Field(gt=0)
    triage_id: int | None = Field(default=None, gt=0)


def _require_triage_enabled() -> None:
    if not settings.triage_enabled:
        raise HTTPException(status_code=503, detail="智能分诊功能未开启")


@router.get("/triage/options", summary="分诊可选科室")
def triage_options(
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    """科室字典 + 每个科室的在岗医生数（单次 LEFT JOIN 聚合，避免 N+1）。"""
    rows = (
        db.query(
            Department.id,
            Department.name,
            Department.description,
            func.count(Doctor.id).label("doctor_count"),
        )
        .outerjoin(
            Doctor,
            and_(Doctor.department_id == Department.id, Doctor.active.is_(True)),
        )
        .group_by(Department.id, Department.name, Department.description)
        .order_by(Department.id.asc())
        .all()
    )
    return {
        "departments": [
            {
                "id": r.id,
                "name": r.name,
                "description": r.description or "",
                "doctor_count": int(r.doctor_count or 0),
            }
            for r in rows
        ]
    }


@router.post("/triage", summary="提交分诊")
async def create_triage(
    req: TriageRequest,
    user: User = Depends(get_current_user),
    _rl: None = Depends(enforce_llm_rate_limit),
):
    _require_triage_enabled()
    user_id = user.id

    def _run():
        # 独立 session：分诊在子线程里跑检索 + LLM，不能复用请求作用域的连接
        db = SessionLocal()
        try:
            with use_user_llm_context(user_id):
                return run_triage(
                    db, user_id, req.question,
                    age=req.age, sex=req.sex, duration=req.duration,
                )
        finally:
            db.close()

    return await asyncio.to_thread(_run)


@router.get("/triage/history", summary="我的分诊历史")
def triage_history(
    limit: int = 20,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    return {"records": list_triage_history(db, user.id, limit=limit)}


@router.post("/appointments", summary="预约挂号")
def create_appointment(
    req: AppointmentRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    _require_triage_enabled()
    try:
        return book_appointment(db, user.id, req.schedule_id, req.triage_id)
    except BookingError as e:
        raise HTTPException(status_code=409, detail=str(e))


@router.get("/appointments", summary="我的预约")
def my_appointments(
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    return {"appointments": list_appointments(db, user.id)}


@router.delete("/appointments/{appointment_id}", summary="取消预约")
def delete_appointment(
    appointment_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    try:
        return cancel_appointment(db, user.id, appointment_id)
    except LookupError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except BookingError as e:
        raise HTTPException(status_code=409, detail=str(e))
