"""给「需全栈」的回归脚本签一个临时 token（阶段五 / T57）。

为什么需要它
------------
鉴权落地后，`/api/chat`、`/api/conversations`、`/api/feedback` 全部要求 Bearer
JWT，`/api/feedback/stats` 与 `/api/uploads` 还要求 admin。回归脚本得自己拿到
凭证，否则一跑就是满屏 401 —— 而 401 和「token 过期」长得一模一样，最容易
被误判成「后端坏了」。

为什么不走 `POST /api/auth/register`
-----------------------------------
注册接口刻意只发 `role=user`（否则谁都能给自己发管理员）。而
`test_backend_api.py` 要打 admin-only 的 feedback/stats 与 uploads，所以这里
直接建一条临时用户 —— 与 `scripts/create_user.py` 同一套 `hash_password`，
只是不走 HTTP。

⚠️ 需要真库（MySQL），且必须与后端连**同一个库**（都读 `backend/.env`）。
用 `--base` 指向别的后端时凭证就对不上了。

用完调 `drop_user()` 删掉临时用户（其会话/消息由外键 `ondelete=CASCADE` 连带清理）。
"""
from __future__ import annotations

import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.auth import create_access_token, hash_password  # noqa: E402
from app.database import SessionLocal  # noqa: E402
from app.models import User  # noqa: E402

# 临时账号口令固定即可：它只为签发 token 存在，登不登录都无所谓，
# 且脚本结束就删号。用户名走 `^[A-Za-z0-9_]{3,32}$`（见 auth.USERNAME_PATTERN）。
_PASSWORD = "pw123456"


def mint_token(role: str = "admin", prefix: str = "rt") -> tuple[str, str]:
    """建一个临时用户并签发 access token。返回 `(token, username)`。"""
    username = f"{prefix}{uuid.uuid4().hex[:10]}"
    db = SessionLocal()
    try:
        user = User(username=username, password_hash=hash_password(_PASSWORD), role=role)
        db.add(user)
        db.commit()
        db.refresh(user)
        return create_access_token(user.id, user.role), username
    finally:
        db.close()


def drop_user(username: str) -> None:
    """清理临时用户。失败只告警不抛 —— 别让收尾把整个脚本的退出码带偏。"""
    db = SessionLocal()
    try:
        db.query(User).filter(User.username == username).delete()
        db.commit()
    except Exception as e:  # noqa: BLE001
        print(f"  [WARN] 清理临时用户 {username} 失败: {e}")
    finally:
        db.close()


def auth_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}
