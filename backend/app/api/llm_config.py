"""大模型多厂商配置路由（支持管理员全局默认 + 普通用户个人私有覆盖 + 跨厂商多模态绑定）。

权限：挂在 `Depends(get_current_user)` 下 ——
  - 管理员（role=admin）保存/切换/删除作用于全局默认配置（MySQL `ai_settings`）；
  - 普通用户保存/切换/删除仅作用于自己的私有覆盖（隔离在个人槽位，绝不影响其他账号），
    也可一键恢复沿用系统全局默认。
"""
from __future__ import annotations

import asyncio
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from ..ai_config import (
    activate_llm_provider,
    delete_llm_provider,
    get_llm_providers_public,
    reset_user_llm_overrides,
    resolve_test_credentials,
    save_llm_provider,
    set_multimodal_bindings,
)
from ..auth import get_current_user
from ..config import settings
from ..models import User

router = APIRouter(prefix="/api/llm", tags=["大模型配置"])


class SaveProviderRequest(BaseModel):
    name: str | None = Field(default=None, max_length=40, description="厂商名称（自定义厂商必填）")
    description: str | None = Field(default=None, max_length=120, description="备注说明")
    base_url: str = Field(min_length=1, max_length=500, description="OpenAI 兼容接口地址")
    model: str = Field(min_length=1, max_length=128, description="主模型名称")
    aux_model: str = Field(default="", max_length=128, description="辅助模型（留空同主模型）")
    vision_model: str = Field(default="", max_length=128, description="视觉识别模型（医疗图片/化验单解读，留空用厂商默认）")
    temperature: str = Field(default="0.3", max_length=16, description="采样温度 0~2")
    api_key: str | None = Field(default=None, max_length=512, description="API Key（留空保持已保存值）")
    clear_api_key: bool = Field(default=False, description="是否清空已保存的 API Key")
    activate: bool = Field(default=True, description="保存后是否立即设为默认启用")


class CreateCustomProviderRequest(SaveProviderRequest):
    id: str | None = Field(default=None, max_length=48, description="可选自定义 ID，留空自动生成")
    name: str = Field(min_length=1, max_length=40, description="自定义厂商名称")


class MultimodalBindingRequest(BaseModel):
    vision_provider: str = Field(default="", max_length=48, description="图片视觉识别绑定厂商 ID（留空=自动）")
    asr_provider: str = Field(default="", max_length=48, description="云端语音识别绑定厂商 ID（留空=自动）")


class TestLlmRequest(BaseModel):
    provider_id: str | None = Field(default=None, max_length=48)
    base_url: str | None = Field(default=None, max_length=500)
    model: str | None = Field(default=None, max_length=128)
    api_key: str | None = Field(default=None, max_length=512)


def _friendly_llm_error(exc: Exception) -> str:
    """将上游 SDK 异常转为可读、脱敏的排查提示。"""
    name = type(exc).__name__
    msg = str(exc)
    low = msg.lower()
    if "401" in msg or "authentication" in name.lower() or "token is invalid" in low or "invalid api key" in low:
        return "鉴权失败（401）：API Key 无效、已过期或余额不足"
    if "403" in msg or "permission" in low:
        return "权限不足（403）：当前账号无权调用该模型或接口受限"
    if "404" in msg or "not found" in low or "does not exist" in low:
        return "接口或模型不存在（404）：请核对 Base URL 路径与模型名称是否正确"
    if "429" in msg or "rate limit" in low or "quota" in low:
        return "请求受限（429）：触发限流或额度耗尽，请稍后再试"
    if "timeout" in name.lower() or "timed out" in low:
        return "连接超时：请检查网络连接、接口地址或本地代理设置"
    if "connect" in name.lower() or "connection" in low:
        return "无法连接到接口服务器：请检查 Base URL 是否正确或本地服务是否已启动"
    return f"调用失败（{name}）：请检查接口地址、模型名称与 API Key"


@router.get("/providers", summary="获取大模型厂商预设与当前配置")
async def list_llm_providers(user: User = Depends(get_current_user)):
    return await asyncio.to_thread(
        get_llm_providers_public,
        user_id=user.id,
        is_admin=(user.role == "admin"),
    )


@router.post("/providers", summary="新增自定义大模型厂商")
async def create_custom_provider(
    req: CreateCustomProviderRequest,
    user: User = Depends(get_current_user),
):
    pid = (req.id or "").strip().lower() or f"custom-{uuid.uuid4().hex[:8]}"
    try:
        return await asyncio.to_thread(
            save_llm_provider,
            pid,
            name=req.name,
            description=req.description,
            base_url=req.base_url,
            model=req.model,
            aux_model=req.aux_model,
            vision_model=req.vision_model,
            temperature=req.temperature,
            api_key=req.api_key,
            clear_api_key=req.clear_api_key,
            activate=req.activate,
            user_id=user.id,
            is_admin=(user.role == "admin"),
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        print(f"[llm_config][错误] 创建自定义厂商失败: {type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail="保存配置失败，请检查数据库连接") from e


@router.put("/providers/{provider_id}", summary="保存指定大模型厂商配置")
async def update_llm_provider(
    provider_id: str,
    req: SaveProviderRequest,
    user: User = Depends(get_current_user),
):
    try:
        return await asyncio.to_thread(
            save_llm_provider,
            provider_id,
            name=req.name,
            description=req.description,
            base_url=req.base_url,
            model=req.model,
            aux_model=req.aux_model,
            vision_model=req.vision_model,
            temperature=req.temperature,
            api_key=req.api_key,
            clear_api_key=req.clear_api_key,
            activate=req.activate,
            user_id=user.id,
            is_admin=(user.role == "admin"),
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        print(f"[llm_config][错误] 保存厂商配置失败 ({provider_id}): {type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail="保存配置失败，请检查数据库连接") from e


@router.post("/providers/{provider_id}/activate", summary="切换默认大模型厂商")
async def activate_provider(
    provider_id: str,
    user: User = Depends(get_current_user),
):
    try:
        return await asyncio.to_thread(
            activate_llm_provider,
            provider_id,
            user_id=user.id,
            is_admin=(user.role == "admin"),
        )
    except LookupError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        print(f"[llm_config][错误] 切换厂商失败 ({provider_id}): {type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail="切换配置失败，请检查数据库连接") from e


@router.delete("/providers/{provider_id}", summary="删除自定义厂商或重置预设覆盖")
async def remove_provider(
    provider_id: str,
    user: User = Depends(get_current_user),
):
    try:
        return await asyncio.to_thread(
            delete_llm_provider,
            provider_id,
            user_id=user.id,
            is_admin=(user.role == "admin"),
        )
    except LookupError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        print(f"[llm_config][错误] 删除厂商配置失败 ({provider_id}): {type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail="删除配置失败，请检查数据库连接") from e


@router.put("/multimodal", summary="设置跨厂商视觉识别/语音识别绑定")
async def update_multimodal_bindings(
    req: MultimodalBindingRequest,
    user: User = Depends(get_current_user),
):
    try:
        return await asyncio.to_thread(
            set_multimodal_bindings,
            vision_provider=req.vision_provider,
            asr_provider=req.asr_provider,
            user_id=user.id,
            is_admin=(user.role == "admin"),
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.delete("/personal", summary="清除个人模型覆盖并恢复系统全局默认")
async def reset_personal_llm(user: User = Depends(get_current_user)):
    return await asyncio.to_thread(reset_user_llm_overrides, user.id)


@router.post("/test", summary="测试大模型连通性（支持直接测试表单草稿）")
async def test_llm_connectivity(
    req: TestLlmRequest | None = None,
    user: User = Depends(get_current_user),
):
    started = time.monotonic()
    body = req or TestLlmRequest()
    try:
        base_url, model, api_key = await asyncio.to_thread(
            resolve_test_credentials,
            provider_id=body.provider_id,
            base_url=body.base_url,
            model=body.model,
            api_key=body.api_key,
            user_id=None if user.role == "admin" else user.id,
        )
    except ValueError as e:
        return {
            "ok": False,
            "model": body.model or "",
            "error": str(e),
            "elapsed_ms": int((time.monotonic() - started) * 1000),
        }

    def _ping() -> dict:
        try:
            client = ChatOpenAI(
                model=model,
                api_key=api_key,
                base_url=base_url,
                temperature=0,
                streaming=False,
                max_tokens=512,
                timeout=min(float(settings.llm_aux_timeout_sec or 15), 25.0),
                max_retries=0,
            )
            resp = client.invoke("请只回复两个字：正常")
            content = getattr(resp, "content", resp)
            if isinstance(content, list):
                content = "".join(
                    str(item.get("text", "")) if isinstance(item, dict) else str(item)
                    for item in content
                )
            return {
                "ok": True,
                "model": model,
                "reply": str(content).strip()[:60],
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
            }
        except Exception as e:
            print(f"[llm_config][警告] 模型连通性测试失败 ({model}): {type(e).__name__}: {e}")
            return {
                "ok": False,
                "model": model,
                "error": _friendly_llm_error(e),
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
            }

    t0 = time.perf_counter()
    return await asyncio.to_thread(_ping)
