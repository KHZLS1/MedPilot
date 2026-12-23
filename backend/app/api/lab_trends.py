"""体检与化验指标趋势路由（按登录用户严格隔离）。

接口（全部挂在 `Depends(get_current_user)` 下）：
  - GET    /api/labs/metrics              获取指标目录、趋势序列与历史记录
  - POST   /api/labs/metrics              手动录入或一键收录报告提取出的化验指标
  - DELETE /api/labs/metrics/{record_id}  删除单条指标记录
"""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from ..auth import get_current_user
from ..lab_trends import add_lab_record, delete_lab_record, list_lab_trends
from ..models import User

router = APIRouter(prefix="/api/labs", tags=["体检指标趋势"])


class LabMetricItem(BaseModel):
    key: str = Field(min_length=1, max_length=24)
    value: float


class AddLabMetricsRequest(BaseModel):
    recorded_at: str | None = Field(default=None, max_length=20)
    source_name: str = Field(default="手动录入", max_length=80)
    items: list[LabMetricItem] = Field(min_length=1, max_length=20)


@router.get("/metrics", summary="获取个人化验指标趋势与记录")
async def get_my_lab_trends(user: User = Depends(get_current_user)):
    return await asyncio.to_thread(list_lab_trends, user.id)


@router.post("/metrics", summary="保存化验指标记录（支持批量导入）")
async def save_my_lab_metrics(
    req: AddLabMetricsRequest,
    user: User = Depends(get_current_user),
):
    try:
        res = await asyncio.to_thread(
            add_lab_record,
            user.id,
            [it.model_dump() for it in req.items],
            recorded_at=req.recorded_at,
            source_name=req.source_name,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    trends = await asyncio.to_thread(list_lab_trends, user.id)
    return {**trends, "added": res["added"]}


@router.delete("/metrics/{record_id}", summary="删除单条化验指标记录")
async def remove_my_lab_metric(
    record_id: str,
    user: User = Depends(get_current_user),
):
    deleted = await asyncio.to_thread(delete_lab_record, user.id, record_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="记录不存在")
    return await asyncio.to_thread(list_lab_trends, user.id)
