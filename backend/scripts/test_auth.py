"""自测：用户鉴权与数据隔离（阶段五 / T57）

沿用项目「硬断言进退出码」的纪律：任何一条不过，进程退出码非 0。

⚠️ **需要真库（MySQL），因此不进 CI 的 offline-tests job** —— 它会真的注册用户、
建会话、点赞，和 test_clarify_e2e / test_backend_api 同属「需全栈」那一类。
不需要 Milvus / LLM（用 httpx.ASGITransport 直连 ASGI，不跑 lifespan）。

九条断言（对应实施计划 §3 的表格）
  1. 白名单之外每条路由都挂了鉴权依赖   —— **防未来**，最重要的一条
  2. 无凭证访问每个受保护路由 → 401
  3. A 的 token 访问 B 的 conversation_id → 404（不是 403）
  4. A 的 token 给 B 的 message_id 点赞 / 撤回 → 404
  5. 同一密码两次哈希不同，且都能校验通过
  6. 过期 / 篡改签名 / alg:none 的 token → 401
  7. 登录失败不区分「用户不存在」与「密码错」
  8. 密码 73 字节 → 400（bcrypt 的 72 字节边界）
  9. 响应体不含 password_hash

外加两条管理权限断言：普通用户打管理接口 → 403。

依赖真库（MySQL）：会创建临时用户 `t<run>a/b/c` 并在结束时清理。
**不会**触发 lifespan（用 httpx.ASGITransport 直连 ASGI，不跑 Milvus/语料预热）。

⚠️ 必须用 `httpx.AsyncClient` 而不是同步 `httpx.Client`：httpx>=0.28 的
`ASGITransport` 只实现了 `handle_async_request`，同步 client 会直接抛
`AttributeError: 'ASGITransport' object has no attribute 'handle_request'`。
所以整个脚本跑在 `asyncio.run(main())` 里。

跑法：cd backend && python scripts/test_auth.py
"""
import asyncio
import re
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx          # noqa: E402
import jwt            # noqa: E402
from fastapi.routing import APIRoute  # noqa: E402

from app.auth import (  # noqa: E402
    create_access_token,
    get_current_user,
    hash_password,
    require_admin,
    verify_password,
)
from app.config import settings  # noqa: E402
from app.database import SessionLocal  # noqa: E402
from app.main import app  # noqa: E402
from app.models import ChatMessage, Conversation, Feedback, User  # noqa: E402

_fails: list[str] = []


def check(name: str, cond, detail: str = "") -> None:
    ok = bool(cond)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"   {detail}" if detail and not ok else ""))
    if not ok:
        _fails.append(name)


# ===== 白名单：这些接口**应当**公开（探活 + 登录入口 + 文档）=====
WHITELIST = {
    "/api/health",          # 探活必须公开
    "/api/auth/register",   # 注册本身不可能要求先登录
    "/api/auth/login",
    "/docs",
    "/docs/oauth2-redirect",
    "/openapi.json",
    "/redoc",
}

_GUARD_FUNCS = {get_current_user, require_admin}


def _has_guard(route: APIRoute) -> bool:
    """路由的依赖链上是否挂了 get_current_user 或 require_admin。"""
    stack, seen = [route.dependant], set()
    while stack:
        dep = stack.pop()
        if id(dep) in seen:
            continue
        seen.add(id(dep))
        if dep.call in _GUARD_FUNCS:
            return True
        stack.extend(dep.dependencies)
    return False


def _protected_routes() -> list[APIRoute]:
    out = []
    for r in app.routes:
        if not isinstance(r, APIRoute):
            continue
        if r.path in WHITELIST:
            continue
        out.append(r)
    return out


def _concrete(path: str) -> str:
    """把 {param} 换成 1（鉴权在依赖阶段就拦下，路径参数具体值不影响结果）。"""
    return re.sub(r"\{[^}]+\}", "1", path)


def _h(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


RUN = uuid.uuid4().hex[:8]
UA, UB, UC = f"t{RUN}a", f"t{RUN}b", f"t{RUN}c"
PASSWORD = "pw123456"


async def run(client: httpx.AsyncClient) -> None:
    # ------------------------------------------------------------ 1. 路由覆盖
    print("== 1. 白名单之外每条路由都挂了鉴权依赖 ==")
    routes = _protected_routes()
    missing = [f"{','.join(sorted(r.methods))} {r.path}" for r in routes if not _has_guard(r)]
    check(f"受保护路由共 {len(routes)} 条，全部带守卫", not missing, f"漏挂: {missing}")
    # 用 getattr 而不是 isinstance(APIRoute)：/docs 与 /openapi.json 是 FastAPI
    # 自动挂的 Starlette 原生 Route，不是 APIRoute，按类型筛会把它们误判成"不存在"。
    _all_paths = {getattr(r, "path", None) for r in app.routes}
    check("白名单接口确实存在（防白名单写错名字）",
          WHITELIST <= _all_paths, f"白名单里这些路径不存在: {WHITELIST - _all_paths}")

    # ------------------------------------------------------------ 2. 无凭证 → 401
    print("== 2. 无凭证访问每个受保护路由 → 401 ==")
    bad = []
    for r in routes:
        for method in sorted(r.methods - {"HEAD", "OPTIONS"}):
            kw = {"json": {}} if method in ("POST", "PUT", "PATCH") else {}
            try:
                resp = await client.request(method, _concrete(r.path), **kw)
            except Exception as e:                       # noqa: BLE001
                bad.append(f"{method} {r.path} 抛异常 {type(e).__name__}")
                continue
            if resp.status_code != 401:
                bad.append(f"{method} {r.path} → {resp.status_code}")
    check("全部返回 401", not bad, f"异常项: {bad}")

    # ------------------------------------------------------------ 5. 口令哈希
    print("== 5. bcrypt 哈希 ==")
    h1, h2 = hash_password("同一个密码"), hash_password("同一个密码")
    check("两次哈希不同（随机盐）", h1 != h2)
    check("两个哈希都能校验通过", verify_password("同一个密码", h1) and verify_password("同一个密码", h2))
    check("错误密码不通过", not verify_password("别的密码", h1))
    check("占位账号 '!locked!' 不是合法 bcrypt 串 ⇒ 永远登不进去",
          not verify_password("!locked!", "!locked!"))

    # ------------------------------------------------------------ 6. token 边界
    print("== 6. 过期 / 篡改 / alg:none 的 token → 401 ==")
    secret = settings.auth_jwt_secret
    expired = jwt.encode({"sub": "1", "exp": int(time.time()) - 10}, secret, algorithm="HS256")
    check("过期 token → 401",
          (await client.get("/api/auth/me", headers=_h(expired))).status_code == 401)

    good = create_access_token(1, "user")
    tampered = good[:-4] + ("bbbb" if not good.endswith("bbbb") else "cccc")
    check("篡改签名 → 401",
          (await client.get("/api/auth/me", headers=_h(tampered))).status_code == 401)

    try:
        none_token = jwt.encode({"sub": "1"}, key="", algorithm="none")
    except Exception:                                    # 新版 PyJWT 可能直接拒绝签发
        none_token = "eyJhbGciOiJub25lIiwidHlwIjoiSldUIn0.eyJzdWIiOiIxIn0."
    check("alg:none → 401",
          (await client.get("/api/auth/me", headers=_h(none_token))).status_code == 401)

    check("无 Authorization 头 → 401", (await client.get("/api/auth/me")).status_code == 401)
    check("坏格式 Authorization 头 → 401",
          (await client.get("/api/auth/me", headers={"Authorization": "Token abc"})).status_code == 401)

    # ------------------------------------------------------------ 8. 密码长度边界
    print("== 8. 密码 72 字节边界 ==")
    check("73 字节 → 400",
          (await client.post("/api/auth/register",
                             json={"username": UC, "password": "a" * 73})).status_code == 400)
    r72 = await client.post("/api/auth/register", json={"username": UC, "password": "a" * 72})
    check("72 字节 → 201", r72.status_code == 201, f"got {r72.status_code} {r72.text[:120]}")

    # ------------------------------------------------------------ 9. 序列化
    print("== 9. 响应体不含 password_hash ==")
    RA = await client.post("/api/auth/register", json={"username": UA, "password": PASSWORD})
    RB = await client.post("/api/auth/register", json={"username": UB, "password": PASSWORD})
    check("注册 A → 201", RA.status_code == 201, f"{RA.status_code} {RA.text[:120]}")
    check("注册 B → 201", RB.status_code == 201, f"{RB.status_code} {RB.text[:120]}")
    if RA.status_code == 201:
        body = RA.json()
        check("注册响应字段恰为 {id, username, role}",
              set(body) == {"id", "username", "role"}, str(body))
        check("注册响应不含 password_hash", "password_hash" not in RA.text)

    LA = await client.post("/api/auth/login", json={"username": UA, "password": PASSWORD})
    LB = await client.post("/api/auth/login", json={"username": UB, "password": PASSWORD})
    check("登录 A → 200", LA.status_code == 200, f"{LA.status_code} {LA.text[:120]}")
    token_a = LA.json().get("access_token", "")
    token_b = LB.json().get("access_token", "")
    check("登录响应不含 password_hash", "password_hash" not in LA.text)
    check("登录响应带 user 且不含 password_hash",
          "user" in LA.json() and "password_hash" not in str(LA.json()["user"]))

    ME = await client.get("/api/auth/me", headers=_h(token_a))
    check("GET /api/auth/me 返回自己",
          ME.status_code == 200 and ME.json().get("username") == UA, f"{ME.status_code} {ME.text[:120]}")
    check("/me 响应不含 password_hash", "password_hash" not in ME.text)

    # ------------------------------------------------------------ 7. 登录失败口径
    print("== 7. 登录失败不区分「用户不存在」与「密码错」==")
    r_nouser = await client.post("/api/auth/login", json={"username": UA + "nope", "password": PASSWORD})
    r_badpw = await client.post("/api/auth/login", json={"username": UA, "password": "definitely-wrong"})
    check("不存在的用户 → 401", r_nouser.status_code == 401, str(r_nouser.status_code))
    check("密码错误 → 401", r_badpw.status_code == 401, str(r_badpw.status_code))
    check("两种失败的响应体完全一致", r_nouser.json() == r_badpw.json(),
          f"{r_nouser.json()} vs {r_badpw.json()}")

    # ------------------------------------------------------------ 3. 会话隔离
    print("== 3. A 访问 B 的会话 → 404 ==")
    conv_b = await client.post("/api/conversations", json={"title": "B 的会话"}, headers=_h(token_b))
    check("B 能建会话", conv_b.status_code == 200, f"{conv_b.status_code} {conv_b.text[:120]}")
    conv_b_id = conv_b.json().get("id")

    check("A 读 B 的会话消息 → 404",
          (await client.get(f"/api/conversations/{conv_b_id}/messages", headers=_h(token_a))).status_code == 404)
    check("A 读 B 的会话详情 → 404",
          (await client.get(f"/api/conversations/{conv_b_id}", headers=_h(token_a))).status_code == 404)
    check("A 改 B 的会话标题 → 404",
          (await client.put(f"/api/conversations/{conv_b_id}", json={"title": "x"},
                            headers=_h(token_a))).status_code == 404)
    check("A 删 B 的会话 → 404",
          (await client.delete(f"/api/conversations/{conv_b_id}", headers=_h(token_a))).status_code == 404)
    check("A 用 B 的 conversation_id 提问 → 404",
          (await client.post("/api/chat", json={"question": "x", "conversation_id": conv_b_id},
                             headers=_h(token_a))).status_code == 404)

    list_a = (await client.get("/api/conversations", headers=_h(token_a))).json()["conversations"]
    list_b = (await client.get("/api/conversations", headers=_h(token_b))).json()["conversations"]
    check("A 的列表里看不到 B 的会话", all(c["id"] != conv_b_id for c in list_a))
    check("B 的列表里能看到自己的会话", any(c["id"] == conv_b_id for c in list_b))

    # ------------------------------------------------------------ 4. 反馈隔离
    print("== 4. A 给 B 的回答点赞 / 撤回 → 404 ==")
    _db = SessionLocal()
    try:
        _msg = ChatMessage(conversation_id=conv_b_id, role="assistant", content="B 的回答")
        _db.add(_msg)
        _db.commit()
        _db.refresh(_msg)
        msg_b_id = _msg.id
    finally:
        _db.close()

    check("A 给 B 的回答点赞 → 404",
          (await client.post("/api/feedback", json={"message_id": msg_b_id, "thumbs": "down"},
                             headers=_h(token_a))).status_code == 404)
    check("A 撤回 B 的反馈 → 404",
          (await client.delete(f"/api/feedback/{msg_b_id}", headers=_h(token_a))).status_code == 404)
    check("B 给自己的回答点赞 → 200",
          (await client.post("/api/feedback", json={"message_id": msg_b_id, "thumbs": "down"},
                             headers=_h(token_b))).status_code == 200)
    check("A 给不存在的消息点赞 → 404",
          (await client.post("/api/feedback", json={"message_id": 99999999, "thumbs": "up"},
                             headers=_h(token_a))).status_code == 404)

    # ------------------------------------------------------------ 管理权限
    print("== 附加：普通用户打管理接口 → 403 ==")
    check("GET /api/uploads → 403",
          (await client.get("/api/uploads", headers=_h(token_a))).status_code == 403)
    check("GET /api/feedback/stats → 403",
          (await client.get("/api/feedback/stats", headers=_h(token_a))).status_code == 403)
    check("POST /api/ingest → 403",
          (await client.post("/api/ingest", json={"limit_per_file": 1},
                             headers=_h(token_a))).status_code == 403)
    if settings.auth_admin_token:
        check("错误静态 admin token → 401",
              (await client.get("/api/uploads", headers={"X-Admin-Token": "wrong"})).status_code == 401)

    # ------------------------------------------------------------ 清理
    print("== 清理临时数据 ==")
    _db = SessionLocal()
    try:
        users = _db.query(User).filter(User.username.in_([UA, UB, UC])).all()
        for u in users:
            conv_ids = [c.id for c in _db.query(Conversation).filter(Conversation.user_id == u.id).all()]
            if conv_ids:
                _db.query(Feedback).filter(
                    Feedback.message_id.in_(
                        _db.query(ChatMessage.id).filter(ChatMessage.conversation_id.in_(conv_ids))
                    )
                ).delete(synchronize_session=False)
                _db.query(ChatMessage).filter(ChatMessage.conversation_id.in_(conv_ids)).delete(
                    synchronize_session=False)
                _db.query(Conversation).filter(Conversation.id.in_(conv_ids)).delete(
                    synchronize_session=False)
            _db.delete(u)
        _db.commit()
        left = _db.query(User).filter(User.username.in_([UA, UB, UC])).count()
        check("临时用户已清理", left == 0, f"残留 {left}")
    finally:
        _db.close()


async def main() -> int:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await run(client)

    print()
    if _fails:
        print(f"❌ {len(_fails)} 项未通过：{_fails}")
        return 1
    print("全绿：路由守卫 / 401 / 会话隔离 / 反馈隔离 / 哈希 / JWT / 登录口径 / 长度边界 / 序列化 均通过。")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
