"""AI 热配置（阶段七）：模型与 Prompt 存库，管理端可改，进程内 TTL 缓存。

为什么要存库而不是只改 .env
--------------------------
改 .env 要重启后端，演示时"改个 Prompt 看效果"根本来不及；而且 .env 里的
`LLM_API_KEY` 是明文文件，不适合让管理员在界面上频繁操作。存库后写一行就能
生效（缓存过期即重新读），也不用为了改提示词让整个服务断一下。

三条纪律
--------
1. **fail-open**：读库失败（库没起、表还没迁移）一律回退默认值，绝不因为
   配置中心坏了而让问答也坏掉。
2. **空值 = 未覆盖**：保存空串等于删除该键，读取时回退 env / 代码常量。
   这样"清空密钥"不会变成一个空 key 传给 LLM 直接报错。
3. **只认白名单键**：写入侧只接受 `DEFAULTS` 与 `PROMPT_KEYS`，避免管理端
   或被改的前端往表里塞任意键。
"""
from __future__ import annotations

import base64
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import re
import string
import threading
import time
from datetime import datetime
from typing import Callable
from urllib.parse import urlparse

from .config import settings
from .database import SessionLocal
from .models import AiSetting

# 非 Prompt 类默认值：全部取自 .env / config，库里没有覆盖时就用这些。
DEFAULTS: dict[str, str] = {
    "llm.model": settings.llm_model,
    "llm.base_url": settings.llm_base_url,
    "llm.api_key": settings.llm_api_key,
    "llm.temperature": "0.3",
    "llm.aux_model": settings.llm_aux_model,
    "llm.vision_model": "",
}

PROMPT_KEYS: tuple[str, ...] = (
    "prompt.medical",
    "prompt.chat",
    "prompt.insufficient",
    "prompt.triage",
)

PROMPT_REQUIRED_VARS: dict[str, frozenset[str]] = {
    "prompt.medical": frozenset({"context", "user_statement", "question"}),
    "prompt.chat": frozenset({"history", "question"}),
    "prompt.insufficient": frozenset({"situation", "history", "question"}),
    "prompt.triage": frozenset({"age", "sex", "duration", "question", "departments", "context"}),
}

ALLOWED_KEYS: frozenset[str] = frozenset(DEFAULTS) | frozenset(PROMPT_KEYS)

_ENC_PREFIX = "enc:v1:"
_SECRET_KEYS: frozenset[str] = frozenset({"llm.api_key"})

# 多厂商配置落库键（不进入旧版扁平 ALLOWED_KEYS，由专用多厂商接口读写，避免暴露原始 JSON）
_PROVIDERS_KEY = "llm.providers"
_ACTIVE_PROVIDER_KEY = "llm.active_provider"
_VISION_PROVIDER_KEY = "llm.vision_provider"
_ASR_PROVIDER_KEY = "llm.asr_provider"
_PROVIDER_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,47}$")

# 请求级用户 LLM 覆盖上下文：普通用户修改模型仅作用于本人，不影响全局默认与其他用户
_current_llm_user_id: ContextVar[str | None] = ContextVar("_current_llm_user_id", default=None)
_user_llm_cache: dict[str, tuple[float, dict]] = {}
_user_llm_lock = threading.Lock()


@contextmanager
def use_user_llm_context(user_id):
    """在当前异步/线程上下文中绑定用户 ID，使 `get_value` / 视觉 / 语音解析优先读取该用户的个人模型覆盖。"""
    uid = str(user_id).strip() if user_id is not None else ""
    if not uid:
        yield
        return
    token = _current_llm_user_id.set(uid)
    try:
        yield
    finally:
        _current_llm_user_id.reset(token)


def _load_user_llm_state(user_id) -> dict:
    """读取普通用户的私有 LLM 覆盖档案（含透明解密后的 api_key）；不存在时返回空字典。"""
    uid = str(user_id).strip() if user_id is not None else ""
    if not uid:
        return {}
    ttl = settings.ai_config_cache_ttl_sec
    now = time.monotonic()
    with _user_llm_lock:
        hit = _user_llm_cache.get(uid)
        if hit and ttl > 0 and (now - hit[0]) < ttl:
            return hit[1]

    state: dict = {}
    try:
        from .long_term_memory import _store_lock, get_store

        with _store_lock:
            item = get_store().get(("user_llm", uid), "state")
        if item and isinstance(item.value, dict):
            raw = dict(item.value)
            providers: dict[str, dict] = {}
            for pid, pdata in (raw.get("providers") or {}).items():
                if not isinstance(pdata, dict):
                    continue
                rec = dict(pdata)
                enc_k = str(rec.get("api_key") or "")
                rec["api_key"] = _decrypt_secret(enc_k) if enc_k else ""
                providers[pid] = rec
            active = dict(raw.get("active") or {})
            if active.get("llm.api_key"):
                active["llm.api_key"] = _decrypt_secret(str(active["llm.api_key"]))
            state = {
                "providers": providers,
                "active": active,
                "vision_provider": str(raw.get("vision_provider") or "").strip(),
                "asr_provider": str(raw.get("asr_provider") or "").strip(),
            }
    except Exception as e:
        print(f"[ai_config][警告] 读取个人模型配置失败，回退全局默认: {type(e).__name__}: {e}")
        state = {}

    with _user_llm_lock:
        _user_llm_cache[uid] = (now, state)
    return state


def _save_user_llm_state(user_id, state: dict) -> None:
    """加密保存普通用户的私有 LLM 覆盖档案。"""
    uid = str(user_id).strip()
    if not uid:
        raise ValueError("缺少有效用户身份")
    enc_providers: dict[str, dict] = {}
    for pid, pdata in (state.get("providers") or {}).items():
        rec = dict(pdata)
        plain = str(rec.get("api_key") or "").strip()
        rec["api_key"] = _encrypt_secret(plain) if plain else ""
        enc_providers[pid] = rec
    enc_active = dict(state.get("active") or {})
    if enc_active.get("llm.api_key"):
        enc_active["llm.api_key"] = _encrypt_secret(str(enc_active["llm.api_key"]))

    payload = {
        "providers": enc_providers,
        "active": enc_active,
        "vision_provider": str(state.get("vision_provider") or "").strip(),
        "asr_provider": str(state.get("asr_provider") or "").strip(),
    }
    from .long_term_memory import _store_lock, get_store

    with _store_lock:
        get_store().put(("user_llm", uid), "state", payload)
    with _user_llm_lock:
        _user_llm_cache.pop(uid, None)
    invalidate()


def reset_user_llm_overrides(user_id) -> dict:
    """清除普通用户的个人模型覆盖，恢复沿用系统全局默认模型。"""
    uid = str(user_id).strip()
    if uid:
        try:
            from .long_term_memory import _store_lock, get_store

            with _store_lock:
                get_store().delete(("user_llm", uid), "state")
        except Exception:
            pass
        with _user_llm_lock:
            _user_llm_cache.pop(uid, None)
        invalidate()
    return get_llm_providers_public(user_id=user_id, is_admin=False)

# 内置主流 OpenAI 兼容大模型厂商预设（前端可直接点选，也支持完全自定义）
LLM_PROVIDER_PRESETS: tuple[dict, ...] = (
    {
        "id": "siliconflow",
        "name": "硅基流动",
        "en_name": "SiliconFlow",
        "description": "国内直连，聚合 DeepSeek / Qwen / GLM 等开源大模型",
        "base_url": "https://api.siliconflow.cn/v1",
        "default_model": "deepseek-ai/DeepSeek-V3",
        "vision_model": "Qwen/Qwen3-VL-32B-Instruct",
        "asr_model": "FunAudioLLM/SenseVoiceSmall",
        "models": [
            "deepseek-ai/DeepSeek-V3",
            "deepseek-ai/DeepSeek-R1",
            "Qwen/Qwen2.5-72B-Instruct",
            "Qwen/Qwen3-32B",
            "THUDM/GLM-4-9B-Chat",
        ],
        "requires_api_key": True,
        "docs_url": "https://cloud.siliconflow.cn",
        "badge": "聚合平台",
    },
    {
        "id": "deepseek",
        "name": "DeepSeek 深度求索",
        "en_name": "DeepSeek",
        "description": "官方直连，中文医学理解与高性价比首选",
        "base_url": "https://api.deepseek.com/v1",
        "default_model": "deepseek-chat",
        "vision_model": "",
        "asr_model": "",
        "models": [
            "deepseek-chat",
            "deepseek-reasoner",
        ],
        "requires_api_key": True,
        "docs_url": "https://platform.deepseek.com",
        "badge": "官方直连",
    },
    {
        "id": "qwen",
        "name": "阿里通义千问",
        "en_name": "DashScope",
        "description": "阿里云百炼 OpenAI 兼容模式，稳定高速",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "default_model": "qwen-plus",
        "vision_model": "qwen-vl-max",
        "asr_model": "",
        "models": [
            "qwen-plus",
            "qwen-max",
            "qwen-turbo",
            "qwen-long",
        ],
        "requires_api_key": True,
        "docs_url": "https://bailian.console.aliyun.com",
        "badge": "阿里云",
    },
    {
        "id": "zhipu",
        "name": "智谱清言",
        "en_name": "BigModel GLM",
        "description": "国产 GLM 系列，提供高速免费档 glm-4-flash",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "default_model": "glm-4-plus",
        "vision_model": "glm-4v-plus",
        "asr_model": "",
        "models": [
            "glm-4-plus",
            "glm-4-air",
            "glm-4-flash",
            "glm-4.5",
        ],
        "requires_api_key": True,
        "docs_url": "https://open.bigmodel.cn",
        "badge": "国产主力",
    },
    {
        "id": "moonshot",
        "name": "月之暗面 Kimi",
        "en_name": "Moonshot",
        "description": "超长上下文能力出色，适合长病历多轮问诊",
        "base_url": "https://api.moonshot.cn/v1",
        "default_model": "moonshot-v1-32k",
        "vision_model": "moonshot-v1-8k-vision-preview",
        "asr_model": "",
        "models": [
            "moonshot-v1-32k",
            "moonshot-v1-8k",
            "kimi-k2-0711-preview",
        ],
        "requires_api_key": True,
        "docs_url": "https://platform.moonshot.cn",
        "badge": "长文本",
    },
    {
        "id": "volcengine",
        "name": "火山方舟（豆包）",
        "en_name": "Volcengine Ark",
        "description": "字节跳动火山引擎，也支持直接填写推理接入点 ID",
        "base_url": "https://ark.cn-beijing.volces.com/api/v3",
        "default_model": "doubao-1-5-pro-32k-250115",
        "vision_model": "doubao-1-5-vision-pro-32k-250115",
        "asr_model": "",
        "models": [
            "doubao-1-5-pro-32k-250115",
            "doubao-1-5-lite-32k-250115",
            "deepseek-v3-250324",
        ],
        "requires_api_key": True,
        "docs_url": "https://console.volcengine.com/ark",
        "badge": "字节火山",
    },
    {
        "id": "openai",
        "name": "OpenAI",
        "en_name": "OpenAI / Proxy",
        "description": "OpenAI 官方接口，接口地址也可改为兼容中转站",
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "vision_model": "gpt-4o-mini",
        "asr_model": "whisper-1",
        "models": [
            "gpt-4o-mini",
            "gpt-4o",
            "gpt-4.1-mini",
            "gpt-4.1",
        ],
        "requires_api_key": True,
        "docs_url": "https://platform.openai.com",
        "badge": "国际通用",
    },
    {
        "id": "ollama",
        "name": "本地模型（Ollama / vLLM）",
        "en_name": "Local OpenAI API",
        "description": "私有化本地部署，数据不出内网，API Key 可留空",
        "base_url": "http://127.0.0.1:11434/v1",
        "default_model": "qwen2.5:14b",
        "vision_model": "qwen2.5vl:7b",
        "asr_model": "",
        "models": [
            "qwen2.5:14b",
            "qwen2.5:7b",
            "deepseek-r1:14b",
            "llama3.1:8b",
        ],
        "requires_api_key": False,
        "docs_url": "https://ollama.com",
        "badge": "本地私有",
    },
)

PRESET_BY_ID: dict[str, dict] = {p["id"]: p for p in LLM_PROVIDER_PRESETS}

_cache: dict[str, str] | None = None
_cache_at: float = 0.0
_cache_version: int = 0
_lock = threading.Lock()
_invalidation_hooks: list[Callable[[], None]] = []


def register_invalidation_hook(fn: Callable[[], None]) -> None:
    """注册配置变更后的清理回调（例如清空 rag_chain 链缓存）。"""
    if fn not in _invalidation_hooks:
        _invalidation_hooks.append(fn)


def get_version() -> int:
    """返回配置缓存版本号（每次刷新/清空递增，便于下游做轻量缓存键）。"""
    _cached()
    return _cache_version


def get_llm_scope_key() -> str:
    """返回当前请求的模型隔离作用域键（供 rag_chain 缓存按用户隔离个人模型覆盖）。"""
    uid = _current_llm_user_id.get()
    if not uid:
        return "global"
    ustate = _load_user_llm_state(uid)
    if (ustate.get("active") or {}).get(_ACTIVE_PROVIDER_KEY):
        return f"u:{uid}"
    return "global"


def _fernet():
    """基于 AUTH_JWT_SECRET 派生的对称加密器（保护库中 API Key 不落明文）。"""
    secret = settings.auth_jwt_secret
    if not secret:
        return None
    try:
        from cryptography.fernet import Fernet

        key = base64.urlsafe_b64encode(hashlib.sha256(secret.encode("utf-8")).digest())
        return Fernet(key)
    except Exception:
        return None


def _encrypt_secret(value: str) -> str:
    if not value or value.startswith(_ENC_PREFIX):
        return value
    f = _fernet()
    if f is None:
        return value
    return _ENC_PREFIX + f.encrypt(value.encode("utf-8")).decode("ascii")


def _decrypt_secret(value: str) -> str:
    if not value or not value.startswith(_ENC_PREFIX):
        return value
    f = _fernet()
    if f is None:
        return ""
    try:
        return f.decrypt(value[len(_ENC_PREFIX):].encode("ascii")).decode("utf-8")
    except Exception as e:
        print(f"[ai_config][警告] 解密敏感配置失败，回退默认值: {type(e).__name__}: {e}")
        return ""


def _prompt_defaults() -> dict[str, str]:
    """Prompt 默认值（延迟导入，避免与 rag_chain / triage 形成导入环）。"""
    from . import rag_chain
    from .triage import TRIAGE_PROMPT

    return {
        "prompt.medical": rag_chain.MEDICAL_PROMPT,
        "prompt.chat": rag_chain.CHAT_PROMPT,
        "prompt.insufficient": rag_chain.INSUFFICIENT_PROMPT,
        "prompt.triage": TRIAGE_PROMPT,
    }


def _base_defaults() -> dict[str, str]:
    """纯默认配置（env + 代码常量，不含数据库覆盖项）。"""
    merged = dict(DEFAULTS)
    merged.update(_prompt_defaults())
    return merged


def _default_for(key: str) -> str:
    if key in DEFAULTS:
        return DEFAULTS[key]
    if key in PROMPT_KEYS:
        return _prompt_defaults().get(key, "")
    return ""


def validate_values(values: dict[str, str]) -> None:
    """校验待保存的配置项；非法时抛 ValueError。"""
    unknown = [k for k in values if k not in ALLOWED_KEYS]
    if unknown:
        raise ValueError(f"不支持的配置项: {', '.join(unknown)}")

    for key, raw in values.items():
        value = (raw or "").strip()
        if not value:
            # 空串表示删除覆盖、回退默认值
            continue

        if key == "llm.temperature":
            try:
                temp = float(value)
            except ValueError as e:
                raise ValueError("温度（llm.temperature）必须是 0~2 之间的数字") from e
            if not (0.0 <= temp <= 2.0):
                raise ValueError("温度（llm.temperature）必须在 0~2 之间")

        elif key == "llm.base_url":
            parsed = urlparse(value)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                raise ValueError("接口地址（llm.base_url）必须是合法的 http/https URL")

        elif key in PROMPT_REQUIRED_VARS:
            try:
                fields = {
                    fname
                    for _, fname, _, _ in string.Formatter().parse(value)
                    if fname is not None
                }
            except ValueError as e:
                raise ValueError(
                    f"{key} 模板花括号语法有误（字面量 {{ 或 }} 请双写为 {{{{ / }}}}）"
                ) from e
            required = PROMPT_REQUIRED_VARS[key]
            missing = sorted(required - fields)
            extra = sorted(fields - required)
            if missing:
                raise ValueError(
                    f"{key} 缺少必需占位符: {', '.join('{' + m + '}' for m in missing)}"
                )
            if extra:
                raise ValueError(
                    f"{key} 包含未知占位符: {', '.join('{' + x + '}' for x in extra)}"
                    "（若为 JSON 示例请将花括号双写为 {{ }}）"
                )


def _load_from_db() -> dict[str, str]:
    """读全表；任何异常都返回空字典（调用方据此回退默认值）。"""
    try:
        db = SessionLocal()
        try:
            rows = db.query(AiSetting).all()
            result: dict[str, str] = {}
            for r in rows:
                if not r.value:
                    continue
                val = _decrypt_secret(r.value) if r.key in _SECRET_KEYS else r.value
                if val:
                    result[r.key] = val
            return result
        finally:
            db.close()
    except Exception as e:
        print(f"[ai_config][警告] 读取配置失败，回退默认值: {type(e).__name__}: {e}")
        return {}


def _cached() -> dict[str, str]:
    global _cache, _cache_at, _cache_version
    ttl = settings.ai_config_cache_ttl_sec
    now = time.monotonic()
    with _lock:
        if _cache is not None and ttl > 0 and (now - _cache_at) < ttl:
            return _cache

    data = _load_from_db()
    with _lock:
        if _cache != data:
            _cache_version += 1
        _cache = data
        _cache_at = now
    return data


def invalidate() -> None:
    """清空进程内缓存并通知下游清链缓存（保存配置后调用，让下个请求立即看到新值）。"""
    global _cache, _cache_at, _cache_version
    with _lock:
        _cache = None
        _cache_at = 0.0
        _cache_version += 1
    with _user_llm_lock:
        _user_llm_cache.clear()
    for hook in list(_invalidation_hooks):
        try:
            hook()
        except Exception as e:
            print(f"[ai_config][警告] 清理下游缓存失败: {type(e).__name__}: {e}")


def get_value(key: str, default: str | None = None) -> str:
    """取单个配置：当前用户的个人覆盖（仅 llm.*）> 全局库覆盖 > 显式 default > 代码/env 默认值。"""
    if key.startswith("llm."):
        uid = _current_llm_user_id.get()
        if uid:
            u_active = (_load_user_llm_state(uid).get("active") or {})
            u_val = u_active.get(key)
            if u_val:
                return str(u_val)
    value = _cached().get(key)
    if value:
        return value
    if default is not None:
        return default
    return _default_for(key)


def get_all() -> dict[str, str]:
    """返回**生效值**（默认值 + 库覆盖），供内部读取。"""
    merged = _base_defaults()
    merged.update(_cached())
    return merged


def get_public() -> dict:
    """管理端展示用：`values` 只放库里的覆盖项，`defaults` 放纯默认值（env/代码常量）。

    ⚠️ `defaults` 绝不能混入库覆盖项 —— 前端用 `value === defaults[key]` 判断是否
    "恢复默认"；若把已覆盖值写进 `defaults`，二次保存会把所有未改动过的覆盖项清空。

    `llm.api_key` 不回传明文：只告诉前端"是否已配置"，避免管理员界面成为密钥泄露点。
    """
    stored = _cached()
    base = _base_defaults()
    api_key_set = bool(stored.get("llm.api_key") or settings.llm_api_key)

    values: dict[str, str] = {}
    defaults: dict[str, str] = {}
    for key in ALLOWED_KEYS:
        if key == "llm.api_key":
            continue
        values[key] = stored.get(key, "")
        defaults[key] = base.get(key, "")
    return {"values": values, "defaults": defaults, "api_key_set": api_key_set}


def set_values(values: dict[str, str]) -> int:
    """批量写入。空串/None = 删除该键（回退默认值）。返回实际变动条数。"""
    validate_values(values)
    changed = 0
    db = SessionLocal()
    try:
        for key, raw in values.items():
            if key not in ALLOWED_KEYS:
                continue
            value = (raw or "").strip()
            row = db.query(AiSetting).filter(AiSetting.key == key).first()
            if not value:
                if row:
                    db.delete(row)
                    changed += 1
                continue
            to_store = _encrypt_secret(value) if key in _SECRET_KEYS else value
            if row:
                current_plain = _decrypt_secret(row.value) if key in _SECRET_KEYS else row.value
                if current_plain != value or (key in _SECRET_KEYS and not row.value.startswith(_ENC_PREFIX)):
                    row.value = to_store
                    changed += 1
            else:
                db.add(AiSetting(key=key, value=to_store))
                changed += 1
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
    invalidate()
    return changed


def delete_keys(keys: list[str]) -> int:
    """删除若干覆盖项（管理端"恢复默认"用）。"""
    db = SessionLocal()
    try:
        deleted = (
            db.query(AiSetting)
            .filter(AiSetting.key.in_([k for k in keys if k in ALLOWED_KEYS]))
            .delete(synchronize_session=False)
        )
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
    invalidate()
    return int(deleted or 0)


# ============================================================================
# 多厂商大模型配置管理（预设厂商 + 客户自定义 + 上次使用持久化）
# ============================================================================

def _mask_api_key(plain: str) -> str:
    """将 API Key 脱敏展示，绝不向前端回传明文。"""
    s = (plain or "").strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "••••"
    return f"{s[:3]}••••{s[-4:]}"


def _norm_url(url: str) -> str:
    return (url or "").strip().rstrip("/").lower()


def _load_saved_providers() -> dict[str, dict]:
    """从 ai_settings 读取所有已保存的厂商档案（含透明解密后的 api_key）。"""
    raw = _cached().get(_PROVIDERS_KEY, "")
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except Exception:
        return {}
    if not isinstance(parsed, dict):
        return {}
    out: dict[str, dict] = {}
    for pid, item in parsed.items():
        if not isinstance(pid, str) or not isinstance(item, dict):
            continue
        rec = dict(item)
        rec["id"] = pid
        enc_key = str(rec.get("api_key") or "")
        rec["api_key"] = _decrypt_secret(enc_key) if enc_key else ""
        out[pid] = rec
    return out


def _serialize_providers(providers: dict[str, dict]) -> str:
    """序列化厂商档案：写入前将每个厂商的 api_key 单独加密。"""
    payload: dict[str, dict] = {}
    for pid, item in providers.items():
        rec = dict(item)
        plain_key = str(rec.get("api_key") or "").strip()
        rec["api_key"] = _encrypt_secret(plain_key) if plain_key else ""
        payload[pid] = rec
    return json.dumps(payload, ensure_ascii=False)


def _upsert_raw(db, key: str, value: str) -> None:
    """在同一事务内 upsert 或删除 ai_settings 原始键值。"""
    row = db.query(AiSetting).filter(AiSetting.key == key).first()
    if not value:
        if row:
            db.delete(row)
        return
    if row:
        row.value = value
    else:
        db.add(AiSetting(key=key, value=value))


def _sync_active_llm_keys(db, profile: dict) -> None:
    """将当前启用厂商的参数同步到扁平 llm.* 键，供 get_llm/get_aux_llm 与重启后自动恢复。"""
    base_url = str(profile.get("base_url") or "").strip()
    model = str(profile.get("model") or "").strip()
    aux_model = str(profile.get("aux_model") or "").strip()
    vision_model = str(profile.get("vision_model") or "").strip()
    temperature = str(profile.get("temperature") or "0.3").strip()
    api_key = str(profile.get("api_key") or "").strip()
    preset = PRESET_BY_ID.get(str(profile.get("id") or ""))
    # 本地模型（如 Ollama）或免密自定义接入点未填密钥时写入占位值，
    # 既避免 ChatOpenAI 报缺 key，也防止回退把 .env 里的其它厂商密钥发到第三方 URL
    if not api_key and (
        (preset and not preset.get("requires_api_key", True))
        or profile.get("is_custom")
    ):
        api_key = "ollama" if (preset and preset.get("id") == "ollama") else "no-key"

    _upsert_raw(db, _ACTIVE_PROVIDER_KEY, str(profile.get("id") or "").strip())
    _upsert_raw(db, "llm.base_url", base_url)
    _upsert_raw(db, "llm.model", model)
    _upsert_raw(db, "llm.aux_model", aux_model)
    _upsert_raw(db, "llm.vision_model", vision_model)
    _upsert_raw(db, "llm.temperature", temperature)
    _upsert_raw(db, "llm.api_key", _encrypt_secret(api_key) if api_key else "")


def _detect_active_provider(stored: dict[str, str], saved: dict[str, dict]) -> str:
    """推导当前激活厂商 ID：优先库内显式记录，其次按当前 base_url 匹配内置预设。"""
    explicit = (stored.get(_ACTIVE_PROVIDER_KEY) or "").strip()
    if explicit and (explicit in PRESET_BY_ID or explicit in saved):
        return explicit

    eff_url = _norm_url(stored.get("llm.base_url") or settings.llm_base_url)
    for preset in LLM_PROVIDER_PRESETS:
        if _norm_url(preset["base_url"]) == eff_url:
            return preset["id"]
    for pid, rec in saved.items():
        if _norm_url(rec.get("base_url", "")) == eff_url:
            return pid
    return "siliconflow"


def _provider_display_name(pid: str, saved: dict[str, dict]) -> str:
    if pid in saved and saved[pid].get("name"):
        return str(saved[pid]["name"])
    if pid in PRESET_BY_ID:
        return str(PRESET_BY_ID[pid]["name"])
    return "自定义模型"


def _effective_llm_context(user_id=None) -> tuple[dict[str, str], dict[str, dict], str, str, bool]:
    """合并全局配置与指定用户（或当前 ContextVar）的个人覆盖，返回
    `(stored_merged, saved_providers_merged, vision_binding, asr_binding, has_personal)`。
    """
    uid = str(user_id).strip() if user_id is not None else (_current_llm_user_id.get() or "")
    global_stored = dict(_cached())
    global_saved = _load_saved_providers()
    vision_binding = (global_stored.get(_VISION_PROVIDER_KEY) or "").strip()
    asr_binding = (global_stored.get(_ASR_PROVIDER_KEY) or "").strip()

    if not uid:
        return global_stored, global_saved, vision_binding, asr_binding, False

    ustate = _load_user_llm_state(uid)
    if not ustate:
        return global_stored, global_saved, vision_binding, asr_binding, False

    merged_stored = dict(global_stored)
    u_active = ustate.get("active") or {}
    if u_active.get(_ACTIVE_PROVIDER_KEY):
        for k in (_ACTIVE_PROVIDER_KEY, "llm.base_url", "llm.model", "llm.aux_model", "llm.vision_model", "llm.temperature", "llm.api_key"):
            if k in u_active:
                merged_stored[k] = str(u_active[k] or "")

    merged_saved = dict(global_saved)
    for pid, prec in (ustate.get("providers") or {}).items():
        merged_saved[pid] = dict(prec)

    if ustate.get("vision_provider"):
        vision_binding = str(ustate["vision_provider"])
    if ustate.get("asr_provider"):
        asr_binding = str(ustate["asr_provider"])

    has_personal = bool(
        u_active.get(_ACTIVE_PROVIDER_KEY)
        or (ustate.get("providers") or {})
        or ustate.get("vision_provider")
        or ustate.get("asr_provider")
    )
    return merged_stored, merged_saved, vision_binding, asr_binding, has_personal


def get_llm_providers_public(user_id=None, is_admin: bool = True) -> dict:
    """返回前端展示用的多厂商视图（不含任何明文 API Key）。

    管理员管理全局默认配置；普通用户可配置私有覆盖而不影响其他账号。
    """
    target_uid = None if is_admin else user_id
    stored, saved, vision_binding, asr_binding, has_personal = _effective_llm_context(target_uid)
    user_only_saved = (_load_user_llm_state(target_uid).get("providers") or {}) if target_uid else {}
    active_id = _detect_active_provider(stored, saved)

    eff_base_url = stored.get("llm.base_url") or settings.llm_base_url
    eff_model = stored.get("llm.model") or settings.llm_model
    eff_aux_model = stored.get("llm.aux_model") or settings.llm_aux_model
    eff_temp = stored.get("llm.temperature") or DEFAULTS["llm.temperature"]
    eff_api_key = stored.get("llm.api_key") or settings.llm_api_key or ""
    vlm_detail = resolve_vision_detail(user_id=target_uid)
    asr_detail = resolve_asr_detail(user_id=target_uid)

    presets_out: list[dict] = []
    for preset in LLM_PROVIDER_PRESETS:
        pid = preset["id"]
        rec = saved.get(pid) or {}
        is_env_match = _norm_url(preset["base_url"]) == _norm_url(settings.llm_base_url)
        effective_key = rec.get("api_key") or (settings.llm_api_key if is_env_match else "")
        has_saved = bool(rec)
        presets_out.append({
            **preset,
            "is_custom": False,
            "is_active": pid == active_id,
            "configured": bool(has_saved or (is_env_match and settings.llm_api_key)),
            "saved_base_url": rec.get("base_url") or preset["base_url"],
            "saved_model": (
                rec.get("model")
                or (eff_model if pid == active_id else preset["default_model"])
            ),
            "saved_aux_model": rec.get("aux_model") or (eff_aux_model if pid == active_id else ""),
            "saved_vision_model": rec.get("vision_model") or "",
            "saved_temperature": rec.get("temperature") or (eff_temp if pid == active_id else "0.3"),
            "api_key_set": bool(effective_key),
            "api_key_masked": _mask_api_key(effective_key),
            "api_key_source": (
                "personal"
                if (target_uid and (user_only_saved.get(pid) or {}).get("api_key"))
                else ("saved" if rec.get("api_key") else ("env" if (is_env_match and settings.llm_api_key) else "none"))
            ),
            "updated_at": rec.get("updated_at"),
        })

    custom_out: list[dict] = []
    for pid, rec in saved.items():
        if pid in PRESET_BY_ID:
            continue
        key = str(rec.get("api_key") or "")
        custom_out.append({
            "id": pid,
            "name": str(rec.get("name") or pid),
            "en_name": "Custom OpenAI API",
            "description": str(rec.get("description") or "自定义 OpenAI 兼容接口"),
            "base_url": str(rec.get("base_url") or ""),
            "default_model": str(rec.get("model") or ""),
            "vision_model": str(rec.get("vision_model") or ""),
            "asr_model": "",
            "models": [str(rec["model"])] if rec.get("model") else [],
            "requires_api_key": False,
            "docs_url": "",
            "badge": "个人自定义" if (target_uid and pid in user_only_saved) else "自定义",
            "is_custom": True,
            "is_active": pid == active_id,
            "configured": True,
            "saved_base_url": str(rec.get("base_url") or ""),
            "saved_model": str(rec.get("model") or ""),
            "saved_aux_model": str(rec.get("aux_model") or ""),
            "saved_vision_model": str(rec.get("vision_model") or ""),
            "saved_temperature": str(rec.get("temperature") or "0.3"),
            "api_key_set": bool(key),
            "api_key_masked": _mask_api_key(key),
            "api_key_source": "personal" if (target_uid and pid in user_only_saved and key) else ("saved" if key else "none"),
            "updated_at": rec.get("updated_at"),
        })

    return {
        "scope": "global" if is_admin else "personal",
        "has_personal_override": has_personal,
        "active_provider": active_id,
        "active": {
            "provider_id": active_id,
            "provider_name": _provider_display_name(active_id, saved),
            "base_url": eff_base_url,
            "model": eff_model,
            "aux_model": eff_aux_model,
            "vision_model": vlm_detail["model"],
            "vision_supported": vlm_detail["supported"],
            "vision_provider_id": vlm_detail["provider_id"],
            "vision_provider_name": vlm_detail["provider_name"],
            "vision_provider_binding": vision_binding,
            "asr_model": asr_detail["model"],
            "asr_supported": asr_detail["supported"],
            "asr_provider_id": asr_detail["provider_id"],
            "asr_provider_name": asr_detail["provider_name"],
            "asr_provider_binding": asr_binding,
            "temperature": eff_temp,
            "api_key_set": bool(eff_api_key),
            "api_key_masked": _mask_api_key(eff_api_key),
        },
        "presets": presets_out,
        "custom_providers": custom_out,
    }


def _profile_to_active_dict(profile: dict) -> dict:
    api_key = str(profile.get("api_key") or "").strip()
    preset = PRESET_BY_ID.get(str(profile.get("id") or ""))
    if not api_key and (
        (preset and not preset.get("requires_api_key", True))
        or profile.get("is_custom")
    ):
        api_key = "ollama" if (preset and preset.get("id") == "ollama") else "no-key"
    return {
        _ACTIVE_PROVIDER_KEY: str(profile.get("id") or "").strip(),
        "llm.base_url": str(profile.get("base_url") or "").strip(),
        "llm.model": str(profile.get("model") or "").strip(),
        "llm.aux_model": str(profile.get("aux_model") or "").strip(),
        "llm.vision_model": str(profile.get("vision_model") or "").strip(),
        "llm.temperature": str(profile.get("temperature") or "0.3").strip(),
        "llm.api_key": api_key,
    }


def save_llm_provider(
    provider_id: str,
    *,
    name: str | None = None,
    description: str | None = None,
    base_url: str,
    model: str,
    aux_model: str = "",
    vision_model: str = "",
    temperature: str = "0.3",
    api_key: str | None = None,
    clear_api_key: bool = False,
    activate: bool = True,
    user_id=None,
    is_admin: bool = True,
) -> dict:
    """保存预设或自定义大模型厂商配置；管理员写全局默认，普通用户写个人私有覆盖。"""
    pid = (provider_id or "").strip().lower()
    if not pid or not _PROVIDER_ID_RE.match(pid):
        raise ValueError("厂商标识仅支持 2~48 位小写字母、数字、下划线或短横线")

    base_url = (base_url or "").strip()
    model = (model or "").strip()
    aux_model = (aux_model or "").strip()
    vision_model = (vision_model or "").strip()
    temperature = (temperature or "0.3").strip()
    if not base_url:
        raise ValueError("接口地址（Base URL）不能为空")
    if not model:
        raise ValueError("主模型名称不能为空")

    validate_values({
        "llm.base_url": base_url,
        "llm.model": model,
        "llm.aux_model": aux_model,
        "llm.vision_model": vision_model,
        "llm.temperature": temperature,
    })

    personal_mode = (not is_admin) and (user_id is not None)
    if personal_mode:
        ustate = _load_user_llm_state(user_id)
        saved = dict(ustate.get("providers") or {})
        global_fallback = _load_saved_providers().get(pid) or {}
    else:
        ustate = {}
        saved = _load_saved_providers()
        global_fallback = {}

    existing = saved.get(pid) or global_fallback
    preset = PRESET_BY_ID.get(pid)
    is_custom = preset is None

    resolved_name = (name or "").strip() or (
        preset["name"] if preset else str(existing.get("name") or "")
    )
    if not resolved_name:
        raise ValueError("自定义厂商名称不能为空")
    if len(resolved_name) > 40:
        raise ValueError("厂商名称不能超过 40 个字符")

    if clear_api_key:
        final_key = ""
    elif api_key is not None and api_key.strip():
        final_key = api_key.strip()
    else:
        final_key = str(existing.get("api_key") or "")
        # 若用户首次保存内置厂商且未重新粘贴密钥，而该厂商恰好与 .env 一致，则沿用 .env
        if not final_key and preset and _norm_url(preset["base_url"]) == _norm_url(settings.llm_base_url):
            final_key = settings.llm_api_key or ""

    profile = {
        "id": pid,
        "name": resolved_name,
        "description": (description if description is not None else existing.get("description") or "").strip()[:120],
        "base_url": base_url,
        "model": model,
        "aux_model": aux_model,
        "vision_model": vision_model,
        "temperature": temperature,
        "api_key": final_key,
        "is_custom": is_custom,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    saved[pid] = profile

    if personal_mode:
        next_state = {
            "providers": saved,
            "active": _profile_to_active_dict(profile) if activate else dict(ustate.get("active") or {}),
            "vision_provider": ustate.get("vision_provider") or "",
            "asr_provider": ustate.get("asr_provider") or "",
        }
        _save_user_llm_state(user_id, next_state)
        return get_llm_providers_public(user_id=user_id, is_admin=False)

    db = SessionLocal()
    try:
        _upsert_raw(db, _PROVIDERS_KEY, _serialize_providers(saved))
        if activate:
            _sync_active_llm_keys(db, profile)
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

    invalidate()
    return get_llm_providers_public()


def activate_llm_provider(provider_id: str, *, user_id=None, is_admin: bool = True) -> dict:
    """将指定厂商切换为当前默认模型（管理员切全局默认，普通用户切个人默认）。"""
    pid = (provider_id or "").strip().lower()
    personal_mode = (not is_admin) and (user_id is not None)
    _, saved, _, _, _ = _effective_llm_context(user_id if personal_mode else None)
    preset = PRESET_BY_ID.get(pid)
    rec = saved.get(pid)

    if rec is None and preset is None:
        raise LookupError(f"未找到大模型厂商配置: {pid}")

    if rec is not None:
        profile = dict(rec)
    else:
        is_env_match = _norm_url(preset["base_url"]) == _norm_url(settings.llm_base_url)
        profile = {
            "id": pid,
            "name": preset["name"],
            "base_url": preset["base_url"],
            "model": settings.llm_model if is_env_match else preset["default_model"],
            "aux_model": settings.llm_aux_model if is_env_match else "",
            "vision_model": "",
            "temperature": "0.3",
            "api_key": settings.llm_api_key if is_env_match else "",
            "is_custom": False,
        }

    if preset and preset.get("requires_api_key", True) and not profile.get("api_key"):
        raise ValueError(f"请先为「{preset['name']}」填写并保存 API Key 后再切换启用")

    if personal_mode:
        ustate = _load_user_llm_state(user_id)
        next_state = {
            "providers": dict(ustate.get("providers") or {}),
            "active": _profile_to_active_dict(profile),
            "vision_provider": ustate.get("vision_provider") or "",
            "asr_provider": ustate.get("asr_provider") or "",
        }
        _save_user_llm_state(user_id, next_state)
        return get_llm_providers_public(user_id=user_id, is_admin=False)

    db = SessionLocal()
    try:
        _sync_active_llm_keys(db, profile)
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

    invalidate()
    return get_llm_providers_public()


def delete_llm_provider(provider_id: str, *, user_id=None, is_admin: bool = True) -> dict:
    """删除自定义厂商，或重置内置厂商的已保存覆盖项。"""
    pid = (provider_id or "").strip().lower()
    personal_mode = (not is_admin) and (user_id is not None)

    if personal_mode:
        ustate = _load_user_llm_state(user_id)
        u_providers = dict(ustate.get("providers") or {})
        u_active = dict(ustate.get("active") or {})
        u_providers.pop(pid, None)
        if u_active.get(_ACTIVE_PROVIDER_KEY) == pid:
            u_active = {}
        _save_user_llm_state(
            user_id,
            {
                "providers": u_providers,
                "active": u_active,
                "vision_provider": "" if ustate.get("vision_provider") == pid else (ustate.get("vision_provider") or ""),
                "asr_provider": "" if ustate.get("asr_provider") == pid else (ustate.get("asr_provider") or ""),
            },
        )
        return get_llm_providers_public(user_id=user_id, is_admin=False)

    saved = _load_saved_providers()
    if pid not in saved:
        if pid in PRESET_BY_ID:
            return get_llm_providers_public()
        raise LookupError(f"未找到大模型厂商配置: {pid}")

    stored = _cached()
    was_active = _detect_active_provider(stored, saved) == pid
    saved.pop(pid, None)

    db = SessionLocal()
    try:
        _upsert_raw(db, _PROVIDERS_KEY, _serialize_providers(saved) if saved else "")
        if was_active:
            # 清理当前激活覆盖项，回退到其它已配置厂商或 .env 默认
            fallback = next((v for v in saved.values() if v.get("api_key")), None)
            if fallback:
                _sync_active_llm_keys(db, fallback)
            else:
                for key in (_ACTIVE_PROVIDER_KEY, "llm.base_url", "llm.model", "llm.aux_model", "llm.vision_model", "llm.temperature", "llm.api_key"):
                    _upsert_raw(db, key, "")
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

    invalidate()
    return get_llm_providers_public()


def set_multimodal_bindings(
    *,
    vision_provider: str = "",
    asr_provider: str = "",
    user_id=None,
    is_admin: bool = True,
) -> dict:
    """设置独立绑定的视觉识别/语音识别厂商（留空 = 自动优先当前厂商并跨厂商兜底）。"""
    vp = (vision_provider or "").strip().lower()
    ap = (asr_provider or "").strip().lower()
    personal_mode = (not is_admin) and (user_id is not None)
    _, saved, _, _, _ = _effective_llm_context(user_id if personal_mode else None)

    for label, candidate in (("视觉识别厂商", vp), ("语音识别厂商", ap)):
        if candidate and candidate not in PRESET_BY_ID and candidate not in saved:
            raise ValueError(f"未知的{label}: {candidate}")

    if personal_mode:
        ustate = _load_user_llm_state(user_id)
        _save_user_llm_state(
            user_id,
            {
                "providers": dict(ustate.get("providers") or {}),
                "active": dict(ustate.get("active") or {}),
                "vision_provider": vp,
                "asr_provider": ap,
            },
        )
        return get_llm_providers_public(user_id=user_id, is_admin=False)

    db = SessionLocal()
    try:
        _upsert_raw(db, _VISION_PROVIDER_KEY, vp)
        _upsert_raw(db, _ASR_PROVIDER_KEY, ap)
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
    invalidate()
    return get_llm_providers_public()


def resolve_test_credentials(
    *,
    provider_id: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    user_id=None,
) -> tuple[str, str, str]:
    """解析连通性测试所需的 (base_url, model, api_key)：表单草稿 > 指定厂商已保存 > 当前生效配置。"""
    stored, saved, _, _, _ = _effective_llm_context(user_id)
    pid = (provider_id or "").strip().lower()
    rec = saved.get(pid) or {}
    preset = PRESET_BY_ID.get(pid)

    eff_base_url = (
        (base_url or "").strip()
        or str(rec.get("base_url") or "")
        or (preset["base_url"] if preset else "")
        or stored.get("llm.base_url")
        or settings.llm_base_url
    )
    eff_model = (
        (model or "").strip()
        or str(rec.get("model") or "")
        or (preset["default_model"] if preset else "")
        or stored.get("llm.model")
        or settings.llm_model
    )
    eff_api_key = (api_key or "").strip() or str(rec.get("api_key") or "")
    if not eff_api_key:
        if preset and not preset.get("requires_api_key", True):
            eff_api_key = "ollama"
        elif not pid or _norm_url(eff_base_url) == _norm_url(stored.get("llm.base_url") or settings.llm_base_url):
            eff_api_key = stored.get("llm.api_key") or settings.llm_api_key or ""

    if not eff_base_url:
        raise ValueError("请先填写接口地址（Base URL）")
    validate_values({"llm.base_url": eff_base_url})
    if not eff_model:
        raise ValueError("请先填写模型名称")
    if not eff_api_key:
        raise ValueError("请先填写 API Key 再测试连通性")
    return eff_base_url, eff_model, eff_api_key


_VISION_MODEL_HINTS = ("vl", "vision", "gpt-4o", "gpt-4.1", "glm-4v", "gemini", "claude-3")


def _provider_vision_triple(
    pid: str,
    stored: dict[str, str],
    saved: dict[str, dict],
    is_active: bool,
) -> tuple[str, str, str]:
    rec = saved.get(pid) or {}
    preset = PRESET_BY_ID.get(pid)
    is_env_match = bool(preset and _norm_url(preset["base_url"]) == _norm_url(settings.llm_base_url))

    base_url = (
        (stored.get("llm.base_url") if is_active else "")
        or str(rec.get("base_url") or "")
        or (preset["base_url"] if preset else "")
        or (settings.llm_base_url if is_active else "")
    ).strip()
    api_key = (
        (stored.get("llm.api_key") if is_active else "")
        or str(rec.get("api_key") or "")
        or (settings.llm_api_key if (is_active or is_env_match) else "")
    ).strip()
    if not api_key and preset and not preset.get("requires_api_key", True):
        api_key = "ollama"

    eff_model = (
        (stored.get("llm.model") if is_active else "")
        or str(rec.get("model") or "")
        or (settings.llm_model if is_active else "")
    ).strip()
    vision_model = (
        str(rec.get("vision_model") or "").strip()
        or ((stored.get("llm.vision_model") or "").strip() if is_active else "")
        or (str(preset.get("vision_model") or "").strip() if preset else "")
    )
    if not vision_model and eff_model:
        low = eff_model.lower()
        if any(hint in low for hint in _VISION_MODEL_HINTS):
            vision_model = eff_model

    if base_url and vision_model and api_key:
        return base_url, vision_model, api_key
    return "", "", ""


def resolve_vision_detail(user_id=None) -> dict:
    """解析多模态视觉配置（支持跨厂商独立绑定与自动复用已配置厂商）。"""
    stored, saved, vision_binding, _, _ = _effective_llm_context(user_id)
    active_id = _detect_active_provider(stored, saved)

    order: list[str] = []
    if vision_binding:
        order.append(vision_binding)
    if active_id not in order:
        order.append(active_id)
    for pid in saved:
        if pid not in order:
            order.append(pid)
    for preset in LLM_PROVIDER_PRESETS:
        if preset["id"] not in order:
            order.append(preset["id"])

    for pid in order:
        b, m, k = _provider_vision_triple(pid, stored, saved, is_active=(pid == active_id))
        if b and m and k:
            return {
                "supported": True,
                "provider_id": pid,
                "provider_name": _provider_display_name(pid, saved),
                "base_url": b,
                "model": m,
                "api_key": k,
            }
    return {
        "supported": False,
        "provider_id": "",
        "provider_name": "",
        "base_url": "",
        "model": "",
        "api_key": "",
    }


def resolve_vision_config(user_id=None) -> tuple[str, str, str]:
    d = resolve_vision_detail(user_id=user_id)
    return d["base_url"], d["model"], d["api_key"]


def _provider_asr_triple(
    pid: str,
    stored: dict[str, str],
    saved: dict[str, dict],
    is_active: bool,
) -> tuple[str, str, str]:
    rec = saved.get(pid) or {}
    preset = PRESET_BY_ID.get(pid)
    if not preset:
        return "", "", ""
    asr_model = str(preset.get("asr_model") or "").strip()
    if not asr_model:
        return "", "", ""
    is_env_match = _norm_url(preset["base_url"]) == _norm_url(settings.llm_base_url)
    base_url = (
        (stored.get("llm.base_url") if is_active else "")
        or str(rec.get("base_url") or "")
        or preset["base_url"]
    ).strip()
    api_key = (
        (stored.get("llm.api_key") if is_active else "")
        or str(rec.get("api_key") or "")
        or (settings.llm_api_key if (is_active or is_env_match) else "")
    ).strip()
    if base_url and asr_model and api_key:
        return base_url, asr_model, api_key
    return "", "", ""


def resolve_asr_detail(user_id=None) -> dict:
    """解析语音转文字（ASR）配置（支持跨厂商独立绑定与自动复用已配置厂商）。"""
    stored, saved, _, asr_binding, _ = _effective_llm_context(user_id)
    active_id = _detect_active_provider(stored, saved)

    order: list[str] = []
    if asr_binding:
        order.append(asr_binding)
    if active_id not in order:
        order.append(active_id)
    for pid in saved:
        if pid not in order:
            order.append(pid)
    for preset in LLM_PROVIDER_PRESETS:
        if preset["id"] not in order:
            order.append(preset["id"])

    for pid in order:
        b, m, k = _provider_asr_triple(pid, stored, saved, is_active=(pid == active_id))
        if b and m and k:
            return {
                "supported": True,
                "provider_id": pid,
                "provider_name": _provider_display_name(pid, saved),
                "base_url": b,
                "model": m,
                "api_key": k,
            }
    return {
        "supported": False,
        "provider_id": "",
        "provider_name": "",
        "base_url": "",
        "model": "",
        "api_key": "",
    }


def resolve_asr_config(user_id=None) -> tuple[str, str, str]:
    d = resolve_asr_detail(user_id=user_id)
    return d["base_url"], d["model"], d["api_key"]
