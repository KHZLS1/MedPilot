"""创建用户 / 管理员（阶段五 / T57）

为什么需要它
------------
注册接口（`POST /api/auth/register`）刻意**只发 role=user** —— 否则任何人都能给自己
发管理员，等于没有权限体系。管理员必须由运维在服务器上显式创建，就是本脚本。

用法（在 backend 目录）
-----------------------
  python scripts/create_user.py --username admin --role admin      # 交互式输入密码
  python scripts/create_user.py --username alice                   # 默认 role=user
  python scripts/create_user.py --username bob --password 'xxx'    # 非交互（脚本化）
  python scripts/create_user.py --username bob --role admin --promote   # 改已有用户角色
"""
import argparse
import getpass
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.auth import (  # noqa: E402
    BCRYPT_MAX_BYTES,
    USERNAME_PATTERN,
    hash_password,
    password_byte_length,
)
from app.database import SessionLocal  # noqa: E402
from app.models import User  # noqa: E402

VALID_ROLES = ("user", "admin")


def _read_password(args: argparse.Namespace) -> str:
    if args.password:
        return args.password
    if not sys.stdin.isatty():
        print("[ERROR] 非交互环境必须用 --password 指定密码")
        sys.exit(2)
    pw = getpass.getpass("密码: ")
    confirm = getpass.getpass("再输一次: ")
    if pw != confirm:
        print("[ERROR] 两次输入不一致")
        sys.exit(2)
    return pw


def main() -> int:
    parser = argparse.ArgumentParser(description="创建用户或管理员")
    parser.add_argument("--username", required=True, help="3-32 位字母/数字/下划线")
    parser.add_argument("--password", default=None, help="不传则交互式输入（推荐）")
    parser.add_argument("--role", default="user", choices=VALID_ROLES)
    parser.add_argument("--promote", action="store_true",
                        help="用户已存在时只改其 role（不改密码）")
    args = parser.parse_args()

    username = args.username.strip()
    if not re.match(USERNAME_PATTERN, username):
        print("[ERROR] 用户名需为 3-32 位字母、数字或下划线")
        return 2

    db = SessionLocal()
    try:
        existing = db.query(User).filter(User.username == username).first()

        if existing:
            if not args.promote:
                print(f"[ERROR] 用户已存在: {username}（要改角色请加 --promote）")
                return 1
            existing.role = args.role
            db.commit()
            print(f"[OK] 已更新 {username} 的角色为 {existing.role}")
            return 0

        password = _read_password(args)
        if not password:
            print("[ERROR] 密码不能为空")
            return 2
        if password_byte_length(password) > BCRYPT_MAX_BYTES:
            print(f"[ERROR] 密码 UTF-8 超过 {BCRYPT_MAX_BYTES} 字节（约 24 个汉字）")
            return 2

        user = User(username=username, password_hash=hash_password(password), role=args.role)
        db.add(user)
        db.commit()
        db.refresh(user)
        print(f"[OK] 已创建用户 id={user.id} username={user.username} role={user.role}")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main())
