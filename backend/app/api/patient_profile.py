"""患者个人健康档案接口（年龄、性别、身高体重、临床病史、过敏史、长期用药）。

权限：挂在 `Depends(get_current_user)` 下，严格按 `user.id` 读写本人档案，绝不跨账号访问。
"""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from ..auth import get_current_user
from ..models import User
from ..patient_profile import (
    clear_profile,
    get_profile,
    has_profile_data,
    save_profile,
)

router = APIRouter(prefix="/api/profile", tags=["患者健康档案"])


class PatientProfileRequest(BaseModel):
    age: int | None = Field(default=None, ge=0, le=120)
    sex: str = Field(default="", max_length=8)
    height_cm: float | None = Field(default=None, ge=30, le=250)
    weight_kg: float | None = Field(default=None, ge=1, le=300)
    chronic_conditions: list[str] = Field(default_factory=list, max_length=20)
    allergies: list[str] = Field(default_factory=list, max_length=20)
    medications: str = Field(default="", max_length=500)
    other_history: str = Field(default="", max_length=1000)


def _response_for(profile: dict) -> dict:
    return {
        **profile,
        "has_data": has_profile_data(profile),
    }


@router.get("", summary="获取当前用户健康档案")
async def read_patient_profile(user: User = Depends(get_current_user)):
    profile = await asyncio.to_thread(get_profile, user.id)
    return _response_for(profile)


@router.put("", summary="保存当前用户健康档案")
async def update_patient_profile(
    req: PatientProfileRequest,
    user: User = Depends(get_current_user),
):
    try:
        profile = await asyncio.to_thread(save_profile, user.id, req.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return _response_for(profile)


@router.delete("", summary="清空当前用户健康档案")
async def delete_patient_profile(user: User = Depends(get_current_user)):
    profile = await asyncio.to_thread(clear_profile, user.id)
    return _response_for(profile)
