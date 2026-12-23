"""鉴权接口：注册 / 登录 / 当前用户（阶段五 / T57）。

本路由**不在受保护路由器之列**（见 main.py 的 PROTECTED_ROUTERS）——
登录与注册本身不可能要求先登录，它们走显式白名单。
"""
from __future__ import annotations

import re
import threading
import time

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..auth import (
    BCRYPT_MAX_BYTES,
    USERNAME_PATTERN,
    create_access_token,
    get_current_user,
    hash_password,
    password_byte_length,
    verify_password,
)
from ..config import settings
from ..database import get_db
from ..models import User

router = APIRouter(prefix="/api/auth", tags=["用户鉴权"])

_USERNAME_RE = re.compile(USERNAME_PATTERN)

# 登录失败限流：同一用户名 5 次/分钟（进程内计数）。
# 为什么是进程内而不是 Redis：本项目是单进程 demo（见实施计划 §5"明确不做"），
# 引入外部存储的运维成本大于它挡住的风险。多 worker 部署时计数会各自为政，
# 届时换 Redis —— 这一点写在 README 的已知限制里。
_LOGIN_WINDOW_SEC = 60.0
_LOGIN_MAX_ATTEMPTS = 5
_LOGIN_MAX_TRACKED_KEYS = 10_000
_MIN_PASSWORD_CHARS = 6
_login_attempts: dict[str, list[float]] = {}
_login_lock = threading.Lock()


def _prune_login_attempts_locked(now: float) -> None:
    """清理过期条目并限制字典上限，防止随机用户名探测导致内存无限增长。"""
    expired = [
        k for k, ts in _login_attempts.items()
        if not any(now - t < _LOGIN_WINDOW_SEC for t in ts)
    ]
    for k in expired:
        _login_attempts.pop(k, None)
    while len(_login_attempts) >= _LOGIN_MAX_TRACKED_KEYS:
        _login_attempts.pop(next(iter(_login_attempts)), None)


def _is_rate_limited(username: str) -> bool:
    now = time.monotonic()
    with _login_lock:
        hits = [t for t in _login_attempts.get(username, []) if now - t < _LOGIN_WINDOW_SEC]
        if hits:
            _login_attempts[username] = hits
        else:
            _login_attempts.pop(username, None)
        return len(hits) >= _LOGIN_MAX_ATTEMPTS


def _record_login_failure(username: str) -> None:
    now = time.monotonic()
    with _login_lock:
        if len(_login_attempts) >= _LOGIN_MAX_TRACKED_KEYS and username not in _login_attempts:
            _prune_login_attempts_locked(now)
        hits = [t for t in _login_attempts.get(username, []) if now - t < _LOGIN_WINDOW_SEC]
        hits.append(now)
        _login_attempts[username] = hits


def reset_login_attempts(username: str | None = None) -> None:
    """清限流计数（登录成功后调用；测试与运维也可用）。"""
    with _login_lock:
        if username is None:
            _login_attempts.clear()
        else:
            _login_attempts.pop(username, None)


# ===== 请求 / 响应模型 =====

class RegisterRequest(BaseModel):
    username: str
    password: str


class LoginRequest(BaseModel):
    username: str
    password: str


class UserOut(BaseModel):
    """对外用户视图。**刻意不含 password_hash** —— 靠响应模型挡，而不是
    `return user`（后者一改模型就会顺手把哈希带出去）。"""
    id: int
    username: str
    role: str


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int          # 秒
    user: UserOut


# ===== 接口 =====

@router.post("/register", response_model=UserOut, status_code=201, summary="注册")
def register(req: RegisterRequest, db: Session = Depends(get_db)):
    """注册普通用户（role=user）。

    明文口令**只在函数栈上存在**：这里直接哈希后入库，不写日志、不落任何存储。
    管理员账号不走这个接口（否则任何人都能给自己发管理员）—— 用
    `python scripts/create_user.py --role admin` 建。
    """
    username = (req.username or "").strip()
    if not _USERNAME_RE.match(username):
        raise HTTPException(status_code=400, detail="用户名需为 3-32 位字母、数字或下划线")

    if not req.password or len(req.password) < _MIN_PASSWORD_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"密码长度至少为 {_MIN_PASSWORD_CHARS} 位",
        )
    # bcrypt 静默截断到 72 字节，必须在这里挡住（否则两个不同的超长口令可能互相通过）
    if password_byte_length(req.password) > BCRYPT_MAX_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"密码过长：UTF-8 编码后不得超过 {BCRYPT_MAX_BYTES} 字节（约 24 个汉字）",
        )

    if db.query(User).filter(User.username == username).first():
        raise HTTPException(status_code=409, detail="用户名已被占用")

    user = User(username=username, password_hash=hash_password(req.password), role="user")
    db.add(user)
    try:
        db.commit()
    except IntegrityError as e:
        db.rollback()
        raise HTTPException(status_code=409, detail="用户名已被占用") from e
    db.refresh(user)
    return UserOut(id=user.id, username=user.username, role=user.role)


@router.post("/login", response_model=TokenOut, summary="登录")
def login(req: LoginRequest, db: Session = Depends(get_db)):
    """登录换 access token。

    失败一律返回同一句「用户名或密码错误」，**不区分**"用户不存在"与"密码错误" ——
    区分开等于给攻击者一个免费的账号枚举接口。
    """
    username = (req.username or "").strip()

    if _is_rate_limited(username):
        raise HTTPException(status_code=429, detail="尝试过于频繁，请 1 分钟后再试")

    user = db.query(User).filter(User.username == username).first()
    if not user or not verify_password(req.password, user.password_hash):
        _record_login_failure(username)
        raise HTTPException(status_code=401, detail="用户名或密码错误")

    reset_login_attempts(username)
    return TokenOut(
        access_token=create_access_token(user.id, user.role),
        expires_in=settings.auth_token_expire_minutes * 60,
        user=UserOut(id=user.id, username=user.username, role=user.role),
    )


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str


@router.get("/me", response_model=UserOut, summary="当前登录用户")
def me(user: User = Depends(get_current_user)):
    """前端启动时用它校验 localStorage 里的 token 还有效没。"""
    return UserOut(id=user.id, username=user.username, role=user.role)


@router.post("/change-password", summary="修改当前账号密码")
def change_password(
    req: ChangePasswordRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    if not verify_password(req.current_password, user.password_hash):
        raise HTTPException(status_code=400, detail="当前密码不正确")
    if not req.new_password or len(req.new_password) < _MIN_PASSWORD_CHARS:
        raise HTTPException(status_code=400, detail=f"新密码长度至少为 {_MIN_PASSWORD_CHARS} 位")
    if password_byte_length(req.new_password) > BCRYPT_MAX_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"新密码过长：UTF-8 编码后不得超过 {BCRYPT_MAX_BYTES} 字节",
        )
    if req.new_password == req.current_password:
        raise HTTPException(status_code=400, detail="新密码不能与当前密码相同")

    db_user = db.query(User).filter(User.id == user.id).first()
    if not db_user:
        raise HTTPException(status_code=404, detail="用户不存在")
    db_user.password_hash = hash_password(req.new_password)
    db.commit()
    return {"ok": True, "message": "密码修改成功"}
