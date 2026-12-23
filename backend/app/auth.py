"""用户鉴权（阶段五 / T57）：bcrypt 口令哈希 + JWT access token + FastAPI 依赖。

选型理由（详见 `实施计划_阶段五_用户鉴权与数据隔离.md` §1）
----------------------------------------------------------
**JWT Bearer 而非 cookie**：本项目 `/api/chat` 是 `POST + fetch + ReadableStream`，
不是 `EventSource`（后者只能发 GET、不能自定义 header，那才是"被迫用 cookie"的唯一
原因）。既然能带 `Authorization` header，就不需要 cookie ⇒ 不需要 CSRF 防护、
不需要 SameSite/Secure 配置、不需要 Redis 之类的 session store。
⚠️ 绝不要把 token 放进 query string（`?token=xxx`）：会进 access log、浏览器历史、
`Referer`。本项目没有必须用 EventSource 的场景，不必付这个代价。

**直接用 bcrypt 而不是 passlib**：`passlib==1.7.4` 与 `bcrypt>=4.1` 不兼容 ——
passlib 的 bcrypt backend 会去读 `bcrypt.__about__.__version__`，而 4.x 删掉了
`__about__`，轻则日志刷 `(trapped) error reading bcrypt version`，重则直接判定
backend 不可用。本项目依赖表本来就薄，没必要为一个 3 行的哈希封装引 passlib。

**fail-closed**：`auth_jwt_secret` 没有可用默认值，留空时 `assert_auth_configured()`
直接抛错让服务起不来（见 config.py 的说明）。挂载也走路由器层
（`include_router(dependencies=[...])`），新接口默认受保护 —— 详见 main.py。
"""
from __future__ import annotations

import secrets
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt
from fastapi import Depends, Header, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from .config import settings
from .database import get_db
from .models import User

# bcrypt 只取前 72 字节，超长口令会被**静默截断**（两个不同的超长口令可能互相通过）。
# 所以注册接口必须显式挡在 72 字节，而不是依赖 bcrypt 自己截。
BCRYPT_MAX_BYTES = 72

# 用户名规则：3-32 位字母/数字/下划线。刻意不用中文名 —— 用户名要进 JWT 与日志，
# 限制在 ASCII 内可以少一类编码问题（中文昵称属于展示层需求，不属本阶段）。
USERNAME_PATTERN = r"^[A-Za-z0-9_]{3,32}$"

# auto_error=False：缺 header 时返回 None 而不是直接 403，由下面统一给出带
# WWW-Authenticate 的 401（也顺带让 /docs 的 Authorize 按钮认得这个 scheme）。
_bearer = HTTPBearer(auto_error=False)


# --------------------------------------------------------------------------
# 口令
# --------------------------------------------------------------------------

def hash_password(password: str) -> str:
    """口令 → bcrypt 哈希（字符串形态，便于直接入库）。"""
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    """校验口令。哈希串畸形（例如占位账号的 `!locked!`）一律判失败，不抛异常。

    占位账号正是靠这个分支登不进去：`!locked!` 不是合法 bcrypt 串，
    `checkpw` 会抛 ValueError，这里吞掉并返回 False。
    """
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except (ValueError, TypeError):
        return False


def password_byte_length(password: str) -> int:
    """口令的 UTF-8 字节数（注册接口用它做 72 字节上限判断）。"""
    return len(password.encode("utf-8"))


# --------------------------------------------------------------------------
# Token
# --------------------------------------------------------------------------

def create_access_token(user_id: int, role: str = "user") -> str:
    """签发 access token。`sub` 用字符串（JWT 规范要求 sub 是 StringOrURI）。

    `exp` 用 timezone-aware 的 UTC 时间再取时间戳：naive datetime 在 PyJWT 里会被
    当本地时间解释，跨时区部署会出现"刚签发就过期"或"过期了还能用"。
    """
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(user_id),
        "role": role,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=settings.auth_token_expire_minutes)).timestamp()),
    }
    return jwt.encode(payload, settings.auth_jwt_secret, algorithm="HS256")


def decode_token(token: str) -> dict:
    """解 token，失败一律抛 401。

    ⚠️ `algorithms=["HS256"]` 必须**显式指定**：不指定会接受 `alg: none` 的历史攻击
    （攻击者把算法改成 none、去掉签名，未指定算法的实现会照单全收）。
    """
    try:
        return jwt.decode(token, settings.auth_jwt_secret, algorithms=["HS256"])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="登录已过期，请重新登录",
                            headers={"WWW-Authenticate": "Bearer"})
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail="无效的登录凭证",
                            headers={"WWW-Authenticate": "Bearer"})


# --------------------------------------------------------------------------
# 启动断言
# --------------------------------------------------------------------------

def assert_auth_configured() -> None:
    """启动期校验鉴权配置。任何不满足都让服务**起不来**，而不是降级放行。

    为什么是 RuntimeError 而不是打个警告：警告会被日志淹没，而"没有密钥的鉴权"
    等于没有鉴权 —— 任何人都能自己签一个 token 冒充管理员。宁可服务起不来。
    """
    if not settings.auth_jwt_secret:
        raise RuntimeError(
            "未配置 AUTH_JWT_SECRET（backend/.env）。用户鉴权是 fail-closed 的："
            "留空会让任何人都能伪造 token，因此这里直接拒绝启动。\n"
            '生成命令：python -c "import secrets; print(secrets.token_urlsafe(48))"'
        )
    if len(settings.auth_jwt_secret) < 16:
        raise RuntimeError(
            "AUTH_JWT_SECRET 太短（<16 字符），HS256 的密钥空间不足。"
            '请重新生成：python -c "import secrets; print(secrets.token_urlsafe(48))"'
        )


# --------------------------------------------------------------------------
# 依赖
# --------------------------------------------------------------------------

def _load_user(db: Session, token: str) -> User:
    """token → User；查不到（已删号）同样按 401 处理，不泄露"这个 id 存不存在"。"""
    payload = decode_token(token)
    try:
        user_id = int(payload.get("sub") or "")
    except (TypeError, ValueError):
        raise HTTPException(status_code=401, detail="无效的登录凭证",
                            headers={"WWW-Authenticate": "Bearer"})
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=401, detail="登录已失效，请重新登录",
                            headers={"WWW-Authenticate": "Bearer"})
    return user


def _admin_token_ok(provided: str | None) -> bool:
    """静态管理令牌校验。

    ⚠️ 必须用 `secrets.compare_digest`（防时序侧信道），不要写 `==`。
    两边都先 encode：compare_digest 对含非 ASCII 的 str 会抛 TypeError。
    """
    expected = settings.auth_admin_token
    if not expected or not provided:
        return False
    return secrets.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    db: Session = Depends(get_db),
) -> User:
    """路由级守卫：必须带合法 JWT。返回当前用户（供接口做归属过滤）。

    它挂在**路由器**上（`include_router(dependencies=[Depends(get_current_user)])`），
    而不是逐个接口加装饰器 —— 后者是 fail-open：以后新增接口忘了加就裸奔，
    而且没有任何东西会报错。
    """
    if credentials is None or not credentials.credentials:
        raise HTTPException(status_code=401, detail="未登录",
                            headers={"WWW-Authenticate": "Bearer"})
    return _load_user(db, credentials.credentials)


async def require_admin(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
    db: Session = Depends(get_db),
) -> User | None:
    """管理类接口守卫：**admin JWT 或静态 admin token 二选一**。

    两种凭证对应两类调用方：
      · admin JWT —— 人在浏览器里登录后点上传/删除/看板（返回 User，可追责）；
      · 静态 token —— 无人值守大屏、运维脚本（返回 None，无用户身份）。

    返回 `None` 表示"以机器身份通过"，调用方不要把返回值当 User 用。
    """
    if _admin_token_ok(x_admin_token):
        return None
    if credentials is None or not credentials.credentials:
        raise HTTPException(status_code=401, detail="未登录",
                            headers={"WWW-Authenticate": "Bearer"})
    user = _load_user(db, credentials.credentials)
    if user.role != "admin":
        # 403 而非 404：这里判的是"有没有管理权限"，与"某个 id 存不存在"无关，
        # 不存在 id 空间枚举的问题（对比 conversations 的归属校验刻意用 404）。
        raise HTTPException(status_code=403, detail="需要管理员权限")
    return user
