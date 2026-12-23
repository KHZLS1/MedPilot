"""FastAPI 主程序

提供接口:
  GET  /api/health              健康检查
  POST /api/ingest              触发数据入库 (返回任务概览)
  POST /api/chat                流式问答 (SSE)
"""
import asyncio
import json
import socket
import time
from contextlib import asynccontextmanager, suppress
from datetime import datetime

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import inspect as sa_inspect
from sse_starlette.sse import EventSourceResponse
from urllib.parse import urlsplit, urlunsplit

from app.database import Base, engine, get_db, SessionLocal
from sqlalchemy.orm import Session
from .ai_config import get_value, use_user_llm_context
from .config import settings
from .observability import record_run
from .rag_chain import stream_answer
from .rate_limit import enforce_llm_rate_limit
from .history_context import prepare_history
from .query_rewriter import generate_title
from .safety import build_emergency_answer, scan_emergency
from .vectorstore import add_documents
from .api.documents import router as documents_router
from .api.conversations import router as conversations_router
from .api.feedback import router as feedback_router
from .api.stats import router as stats_router
from .api.auth import router as auth_router
from .api.triage import router as triage_router
from .api.ai_admin import router as ai_admin_router
from .api.llm_config import router as llm_config_router
from .api.patient_profile import router as patient_profile_router
from .api.multimodal import router as multimodal_router, select_relevant_attachment_chunks
from .api.lab_trends import router as lab_trends_router
from .api.tools import router as tools_router
from .auth import assert_auth_configured, get_current_user, require_admin
from .models import User


# 鉴权配置缺失（AUTH_JWT_SECRET 为空/过短）时**直接让服务起不来**。
# 放在 import 期而不是 lifespan：配置错误要在进程启动的最早一刻暴露，
# 而不是等第一个请求进来才发现 —— 那时服务已经在对外提供无鉴权接口了。
assert_auth_configured()


# ---- 流空闲超时的兜底文案（见 config.sse_idle_timeout_sec）----
# 与 graph.DEGRADED_LLM_ANSWER 同款口径：先说清发生了什么，再指向急诊。
# 分两条是因为"一个 token 都没到"与"吐了一半卡住"对用户是两种不同处境。
IDLE_TIMEOUT_NO_CONTENT = (
    "抱歉，本次回答没有成功生成（服务端响应超时）。请稍后重试；"
    "若情况紧急，请立即拨打 120 或前往急诊。"
)
IDLE_TIMEOUT_PARTIAL = (
    "\n\n⚠️ 服务端响应超时，已停止等待。以上内容可能不完整，建议重试；"
    "若情况紧急，请立即拨打 120 或前往急诊。"
)


async def _watchdog_iter(stream, idle: float):
    """按**空闲**超时逐条产出 `(payload, timed_out)`。

    抽成独立函数只为一个理由：**可离线测试**。`chat()` 里那个生成器绑着数据库
    与图，没法单测；而这段逻辑恰恰最容易写错 —— 写成"整轮计时"就会把慢但在吐字
    的流一起杀掉（前端就是这么错了 120s 那一版）。
    所以这里刻意让 idle 在**每取到一条之后重新计时**。

    `timed_out=True` 是收尾标记，payload 为 None：调用方据此补一段确定性文案。
    `idle <= 0` 表示不设超时（保留原行为）。
    """
    stream_iter = stream.__aiter__()
    while True:
        try:
            if idle and idle > 0:
                payload = await asyncio.wait_for(stream_iter.__anext__(), idle)
            else:
                payload = await stream_iter.__anext__()
        except StopAsyncIteration:
            return
        except TimeoutError:
            # 别让底层生成器悬着（wait_for 已经把这次 __anext__ 取消了）。
            with suppress(Exception):
                await stream.aclose()
            yield None, True
            return
        yield payload, False


def _mask_db_url(url: str) -> str:
    """脱敏数据库连接串中的密码，避免明文写入启动日志。"""
    if not url:
        return ""
    try:
        parts = urlsplit(url)
        if parts.password:
            user = parts.username or ""
            host = parts.hostname or ""
            port = f":{parts.port}" if parts.port else ""
            netloc = f"{user}:***@{host}{port}"
            return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
    except Exception:
        pass
    return url


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Alembic 为唯一 schema 真源：若已接入迁移（存在 alembic_version 表）不再调 create_all，
    # 避免绕过迁移历史；仅对完全空白的本地演示库做兜底建表并提示使用 alembic。
    try:
        tables = set(await asyncio.to_thread(lambda: sa_inspect(engine).get_table_names()))
        if not tables:
            await asyncio.to_thread(lambda: Base.metadata.create_all(bind=engine))
            print("[启动][提示] 检测到空库，已自动建表；生产环境建议改用 `python -m alembic upgrade head`")
        elif "alembic_version" not in tables:
            await asyncio.to_thread(lambda: Base.metadata.create_all(bind=engine))
            print("[启动][提示] 未检测到 alembic_version，建议执行 `python -m alembic stamp head` 纳入迁移管理")
    except Exception as e:
        print(f"[启动][警告] 数据库就绪检查失败: {type(e).__name__}: {e}")
    print(f"[启动] 数据库已就绪: {_mask_db_url(settings.database_url)}")

    """应用启动/关闭钩子"""
    print(f"[启动] 数据目录: {settings.data_dir_resolved}")
    print(f"[启动] Milvus: {settings.milvus_uri}, collection={settings.milvus_collection}")

    # 检索层就绪检查：载入 collection（BM25 索引由 Milvus 服务端维护，无需客户端预热）
    print("[启动] 正在载入 Milvus collection ...")
    try:
        from .vectorstore import get_milvus_client
        client = get_milvus_client()
        stats = client.get_collection_stats(settings.milvus_collection)
        rows = int(stats.get("row_count", 0)) if stats else 0
        print(f"[启动] Milvus 就绪: {settings.milvus_collection}, 共 {rows:,} 条")
    except Exception as e:
        print(f"[启动][警告] Milvus 不可用，问答会失败: {type(e).__name__}: {e}")

    # 启动时滚动补齐未来 7 天分诊排班（幂等，避免演示号源 7 天后全部过期）
    def _warm_schedules():
        from .triage import ensure_upcoming_schedules

        db = SessionLocal()
        try:
            added = ensure_upcoming_schedules(db, days=7)
            if added:
                print(f"[启动] 已自动滚动补齐未来 7 天分诊排班：{added} 个号源时段")
        except Exception as e:
            print(f"[启动][警告] 自动补齐排班失败（已忽略）: {type(e).__name__}: {e}")
        finally:
            db.close()

    await asyncio.to_thread(_warm_schedules)

    # 展示大屏的语料统计要扫 232 个 JSON（约 500MB，几十秒）。放后台线程预热，
    # 不阻塞启动；等有人打开大屏时缓存早就好了。
    from .stats import warm_corpus_cache

    asyncio.create_task(asyncio.to_thread(warm_corpus_cache))

    yield
    print("[关闭] 服务退出")


app = FastAPI(
    title="医疗 RAG 问答系统",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS - 允许前端 Vite 开发服务器
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_url, "http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===== 路由挂载：fail-closed（阶段五 / T57）=====
# 为什么用 `include_router(dependencies=[...])` 而不是逐个接口加装饰器：后者是
# fail-open —— 以后新增一个接口忘了加，它就裸奔，而且**没有任何东西会报错**。
# 在路由器层拦截，新接口默认受保护。`scripts/test_auth.py` 的第 1 条断言会遍历
# app.routes 把这件事机器化（防未来：半年后新加的接口不会忘记鉴权）。
#
# 两类守卫（见 app/auth.py）：
#   · get_current_user —— 面向终端用户（会话、反馈）。返回 User，接口据此做归属过滤。
#   · require_admin    —— 面向管理/机器（语料上传、入库、反馈看板、展示大屏）。
#                         接受 admin JWT 或静态 admin token（无人值守设备/运维脚本用）。
app.include_router(auth_router)                     # 白名单：注册/登录本身不能要求先登录
app.include_router(conversations_router, dependencies=[Depends(get_current_user)])
app.include_router(feedback_router, dependencies=[Depends(get_current_user)])
# 就诊闭环（阶段七）：分诊/预约是患者私有数据，按用户鉴权
app.include_router(triage_router, dependencies=[Depends(get_current_user)])
# 大模型多厂商配置：已登录用户可选择内置厂商或自定义配置并持久化
app.include_router(llm_config_router, dependencies=[Depends(get_current_user)])
# 患者结构化健康档案（年龄/性别/身高体重/临床病史）：按登录用户严格隔离
app.include_router(patient_profile_router, dependencies=[Depends(get_current_user)])
# 对话多模态（医疗报告解析、检查图片视觉识别、语音转文字）：已登录用户可用
app.include_router(multimodal_router, dependencies=[Depends(get_current_user)])
# 体检/化验指标趋势追踪：按登录用户严格隔离
app.include_router(lab_trends_router, dependencies=[Depends(get_current_user)])
# 确定性临床计算器（BMI / eGFR / 儿童退烧药剂量 / 血压分级 / 糖化换算）：已登录用户可用
app.include_router(tools_router, dependencies=[Depends(get_current_user)])
# AI 管理（Prompt 热配置）与运行观测：只认管理员
app.include_router(ai_admin_router, dependencies=[Depends(require_admin)])
app.include_router(documents_router, dependencies=[Depends(require_admin)])
app.include_router(stats_router, dependencies=[Depends(require_admin)])

# ===== 请求/响应 模型 =====
class ChatAttachment(BaseModel):
    filename: str = Field(min_length=1, max_length=200)
    kind: str = Field(default="document", max_length=20)
    extracted_text: str = Field(min_length=1, max_length=40000)


class ChatRequest(BaseModel):
    question: str = Field(default="", max_length=4000)
    conversation_id: int | None = None
    attachments: list[ChatAttachment] = Field(default_factory=list, max_length=5)

class IngestRequest(BaseModel):
    limit_per_file: int | None = Field(default=500, ge=1)   # 默认每个科室入库 500 条 (Demo 模式)


def _probe_milvus_health() -> tuple[bool, int | None, str | None]:
    """真实探测 Milvus 连通性与集合状态（先做 1.5s TCP 速探，避免 Milvus 离线时卡住请求）。"""
    uri = (settings.milvus_uri or "").strip()
    collection = settings.milvus_collection
    try:
        parsed = urlsplit(uri if "://" in uri else f"http://{uri}")
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 19530
        with socket.create_connection((host, port), timeout=1.5):
            pass
    except OSError:
        return False, None, f"Milvus 向量库未启动或无法连接（{uri}）"

    try:
        from .vectorstore import get_milvus_client, reset_milvus_client

        try:
            client = get_milvus_client()
            if not client.has_collection(collection):
                return False, 0, f"Milvus 已连接，但集合 {collection} 不存在，请先执行入库"
            stats = client.get_collection_stats(collection) or {}
            rows = int(stats.get("row_count", 0) or 0)
            return True, rows, None
        except Exception:
            reset_milvus_client()
            client = get_milvus_client()
            if not client.has_collection(collection):
                return False, 0, f"Milvus 已连接，但集合 {collection} 不存在，请先执行入库"
            stats = client.get_collection_stats(collection) or {}
            rows = int(stats.get("row_count", 0) or 0)
            return True, rows, None
    except Exception as e:
        return False, None, f"Milvus 连接异常（{type(e).__name__}）"


# ===== 健康检查 =====
@app.get("/api/health")
async def health():
    milvus_ok, milvus_rows, milvus_error = await asyncio.to_thread(_probe_milvus_health)
    return {
        "status": "ok" if milvus_ok else "degraded",
        "backend_ok": True,
        "milvus_ok": milvus_ok,
        "milvus_rows": milvus_rows,
        "milvus_error": milvus_error,
        "milvus_uri": settings.milvus_uri,
        "collection": settings.milvus_collection,
        "data_dir": str(settings.data_dir_resolved),
    }


# ===== 数据入库 =====
@app.post("/api/ingest")
async def ingest(req: IngestRequest, _admin: User | None = Depends(require_admin)):
    """同步入库（小批量可用，大批量请用 scripts/ingest.py 后台跑）

    管理员接口：全量重入库会影响所有人的检索结果，因此只认 admin JWT / 静态 admin token。
    """
    from .data_loader import load_medical_documents

    try:
        # 读取 CSV + 向量化都是同步阻塞调用，放进线程池避免卡住事件循环
        docs = await asyncio.to_thread(
            load_medical_documents, limit_per_file=req.limit_per_file
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    if not docs:
        raise HTTPException(status_code=400, detail="未加载到任何文档，请检查数据目录")

    await asyncio.to_thread(add_documents, docs)

    # 按科室统计
    from collections import Counter
    dept_count = Counter(d.metadata.get("department", "未知") for d in docs)

    return {
        "ingested": len(docs),
        "by_department": dict(dept_count),
        "collection": settings.milvus_collection,
    }


# ===== 流式入库 (SSE) =====
class IngestStreamRequest(BaseModel):
    limit_per_file: int | None = 500
    use_cleaned: bool = True

@app.post("/api/ingest-stream")
async def ingest_stream(req: IngestStreamRequest, _admin: User | None = Depends(require_admin)):
    """SSE 流式入库，实时推送入库进度（管理员接口，理由同 /api/ingest）

    返回 SSE 事件流:
      {"type": "start", "total": N}
      {"type": "progress", "done": X, "total": N, "progress": P, "department": "..."}
      {"type": "done", "total": N, "by_department": {...}}
      {"type": "error", "data": "..."}
    """
    import json as json_mod
    from .data_loader import iter_cleaned_documents, iter_medical_documents
    from collections import Counter

    async def event_generator():
        try:
            if req.use_cleaned:
                doc_iter = iter_cleaned_documents(limit_per_file=req.limit_per_file)
            else:
                doc_iter = iter_medical_documents(limit_per_file=req.limit_per_file)

            # 解析全部 CSV/JSON 属同步 IO，放线程池执行
            all_docs = await asyncio.to_thread(list, doc_iter)
            total = len(all_docs)

            if total == 0:
                yield {
                    "event": "message",
                    "data": json_mod.dumps(
                        {"type": "error", "data": "未加载到任何文档"}, ensure_ascii=False
                    ),
                }
                return

            yield {
                "event": "message",
                "data": json_mod.dumps(
                    {"type": "start", "total": total}, ensure_ascii=False
                ),
            }

            batch_size = 500
            done = 0
            dept_count = Counter()

            for i in range(0, total, batch_size):
                batch = all_docs[i:i + batch_size]
                current_dept = batch[0].metadata.get("department", "未知") if batch else ""

                await asyncio.to_thread(add_documents, batch)

                for d in batch:
                    dept_count[d.metadata.get("department", "未知")] += 1

                done += len(batch)
                progress = round(done / total * 100, 1)

                yield {
                    "event": "message",
                    "data": json_mod.dumps(
                        {
                            "type": "progress",
                            "done": done,
                            "total": total,
                            "progress": progress,
                            "department": current_dept,
                        },
                        ensure_ascii=False,
                    ),
                }

            yield {
                "event": "message",
                "data": json_mod.dumps(
                    {
                        "type": "done",
                        "total": total,
                        "by_department": dict(dept_count),
                    },
                    ensure_ascii=False,
                ),
            }

        except Exception as e:
            print(f"[ingest-stream][错误] {type(e).__name__}: {e}")
            yield {
                "event": "error",
                "data": json_mod.dumps(
                    {"type": "error", "data": "入库过程中发生异常，请检查服务端日志"},
                    ensure_ascii=False,
                ),
            }

    return EventSourceResponse(
        event_generator(),
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


# ===== 助手消息落库（供 SSE 结束时调用）=====
def _persist_assistant_message(
    conversation_id: int,
    answer: str,
    sources,
    is_clarification: bool = False,
    meta: dict | None = None,
) -> tuple[int, "datetime"] | None:
    """用独立会话保存助手回答，返回 (新消息 id, 落库时间)；没落库则 None。

    为什么要返回 id
    ---------------
    前端要提交反馈只能按 `message_id`（见 `POST /api/feedback`），而流式回答的
    id 是**这一刻**才生成的。原先这里把 id 丢掉，前端于是永远拿不到它，
    `Chat.tsx` 里 `m.messageId && m.messageId > 0` 那道门恒假 ——
    结果是**刚生成的回答根本没有 👍/👎 按钮**，只能刷新页面重新加载会话
    才点得到。反馈闭环在最后一步断了：接口、落库、看板都齐了，用户却点不到。
    所以把这个 id 一路传回 SSE（见 event_generator 里的 `message_id` 事件）。

    为什么要返回 created_at
    ----------------------
    前端要显示"系统回复时间"。流式结束时是客户端自己取 `new Date()`、还是用
    这里落库的 `created_at`，单看一次刷新区别不出来 —— 但两者并不相等：客户端
    时钟可能与服务端有偏差，而且客户端取的是"流结束那一刻"，服务端记的是
    "INSERT 那一刻"。一旦用了客户端时间，**同一个回答的时间会在刷新前后跳变**
    （刷新后从 `GET /messages` 读的是库里的值）。所以统一以库为准，一路带回前端。

    为什么不能复用请求作用域的 db: 客户端中途断开时, generator 被取消,
    FastAPI 的 get_db 依赖会在 finally 里把该会话 close 掉, 此时再操作会抛
    "Session is closed"; 且取消期间 await 可能被二次打断。因此这里单开一个
    SessionLocal, 并保持同步调用(单条 INSERT 仅毫秒级, 不构成事件循环瓶颈)。
    """
    # 一个字都没生成(例如 LLM 报错或断开得极早)就不落库, 免得前端多出一条空气泡
    if not answer:
        print(f"[chat][警告] 回答为空, 跳过落库 (conversation_id={conversation_id})")
        return None

    from .models import Conversation, ChatMessage

    db = SessionLocal()
    try:
        msg = ChatMessage(
            conversation_id=conversation_id,
            role="assistant",
            content=answer,
            sources=json.dumps(sources, ensure_ascii=False) if sources else None,
            meta=meta or None,
            is_clarification=is_clarification,
        )
        db.add(msg)
        conv = db.query(Conversation).filter(Conversation.id == conversation_id).first()
        if conv:
            conv.updated_at = datetime.now()
        db.commit()
        # commit 会让实例属性过期，取值会触发一次 SELECT；必须在 session 关闭前取。
        # created_at 也一并返回：前端要显示"系统回复时间"，用服务端这一刻的值才能
        # 保证「刚生成」与「刷新后从库里读」显示的是同一个时间（客户端本地时钟
        # 与服务端可能有时差，那会让同一个回答的时间在刷新前后跳变）。
        return msg.id, msg.created_at
    except Exception as e:
        db.rollback()
        print(f"[chat][警告] 保存助手消息失败: {type(e).__name__}: {e}")
        return None
    finally:
        db.close()


def _message_id_event(msg_id: int, created_at, elapsed_ms: int | None = None) -> dict:
    """打包 SSE 的 `message_id` 事件（含落库时间与本轮准确耗时）。"""
    import json as json_mod

    payload: dict = {
        "id": msg_id,
        "created_at": created_at.isoformat() if created_at else None,
    }
    if elapsed_ms is not None:
        payload["elapsed_ms"] = max(0, int(elapsed_ms))
    return {
        "event": "message",
        "data": json_mod.dumps({"type": "message_id", "data": payload}, ensure_ascii=False),
    }


def _instant_title(question: str) -> str:
    """新会话瞬时标题（避免在 SSE 开始前同步等 LLM 5~10 秒起标题）。"""
    clean = " ".join((question or "").split())
    return (clean[:18] + "…") if len(clean) > 18 else (clean or "新对话")


async def _refresh_conversation_title(conversation_id: int, user_id: int, question: str) -> None:
    """后台异步用 LLM 优化新会话标题，不阻塞首字流式输出。"""
    try:
        better = await asyncio.to_thread(generate_title, question)
        better = (better or "").strip()[:100]
        if not better:
            return
        from .models import Conversation

        def _update():
            db = SessionLocal()
            try:
                (
                    db.query(Conversation)
                    .filter(Conversation.id == conversation_id, Conversation.user_id == user_id)
                    .update({Conversation.title: better}, synchronize_session=False)
                )
                db.commit()
            finally:
                db.close()

        await asyncio.to_thread(_update)
    except Exception as e:
        print(f"[chat][提示] 后台更新会话标题失败（已忽略）: {type(e).__name__}: {e}")


# ===== 流式问答 (SSE) =====
@app.post("/api/chat")
async def chat(
    req: ChatRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
    _rl: None = Depends(enforce_llm_rate_limit),
):
    """流式问答接口（支持多轮上下文）

    返回 SSE 事件流，每条事件 data 为 JSON:
      {"type": "token", "data": "..."}      答案增量文本
      {"type": "sources", "data": [...]}    引用来源 (最后一条)
      {"type": "conversation_id", "data": N} 会话ID (第一条消息)
      {"type": "message_id", "data": {"id": N, "created_at": "..."}}
                                            本条助手消息落库后的 id 与落库时间 (最后一条)
                                            —— 前端拿 id 提交 👍/👎，拿 created_at 显示
                                            "系统回复时间"；缺了就只能刷新页面才点得到
                                            /才看得到时间
    """
    from .models import Conversation, ChatMessage
    import json as json_mod

    started_at = time.monotonic()
    raw_question = (req.question or "").strip()
    attachments = list(req.attachments or [])
    if not raw_question and not attachments:
        raise HTTPException(status_code=400, detail="问题不能为空")

    question = raw_question or "请结合我上传的医疗报告/检查图片内容，解读关键指标、异常项并给出就医与日常建议"
    attachment_blocks: list[str] = []
    attachment_tags: list[str] = []
    for att in attachments:
        tag_label = "图片" if att.kind == "image" else "报告"
        attachment_tags.append(f"[已上传{tag_label}：{att.filename}]")
        per_budget = max(2000, 7200 // max(1, len(attachments)))
        selected_text = select_relevant_attachment_chunks(
            att.extracted_text.strip(),
            question,
            max_chars=per_budget,
        )
        attachment_blocks.append(f"### {tag_label}：{att.filename}\n{selected_text}")
    attachment_context = "\n\n".join(attachment_blocks)[:8000]
    display_question = f"{' '.join(attachment_tags)}\n{raw_question}".strip() if attachment_tags else question

    # ===== 急症安全网（阶段七）=====
    # ⚠️ 必须排在"建会话 / 生成标题"之前：紧急情况下不该再花一次 LLM 调用去起标题，
    # 更不该让用户等检索链路。命中即走确定性回答，完全不进 LangGraph。
    emergency_hit = scan_emergency(question) if settings.emergency_gate_enabled else None
    emergency_answer = build_emergency_answer(emergency_hit) if emergency_hit else None

    # 1. 处理会话：有ID则用已有，无ID则新建
    # ⚠️ 归属校验是**整条链路的关键点**：历史读取（下面第 2 步）、用户消息落库、
    # thread_config(conversation_id) 全都在它之后 ⇒ 这一处挡住，整条链路就都安全。
    # 漏了它，别人可以"续写"你的会话，甚至读到你的 interrupt 快照并替你回答。
    # 用 404 而非 403：403 等于承认"这个 id 存在但不是你的"，把会话 id 空间变成
    # 可枚举的信息源；404 什么都不泄露。
    conversation = None
    is_new_conversation = False

    if req.conversation_id:
        conversation = db.query(Conversation).filter(
            Conversation.id == req.conversation_id,
            Conversation.user_id == user.id,
        ).first()
        if not conversation:
            raise HTTPException(status_code=404, detail="会话不存在")

    if not conversation:
        # 新会话先用瞬时标题落库，确保 SSE <50ms 立即建立，不再因同步起标题卡顿 5~10 秒；
        # 非急症会话在后台异步用 LLM 精修标题。
        if emergency_answer:
            title = "急症咨询"
        elif not raw_question and attachments:
            title = f"报告解读 · {attachments[0].filename}"[:28]
        else:
            title = _instant_title(question)
        conversation = Conversation(title=title, user_id=user.id)
        db.add(conversation)
        db.flush()  # 获取 ID
        is_new_conversation = True

    # 2. 读取历史消息（用于上下文改写）
    history_msgs = (
        db.query(ChatMessage)
        .filter(ChatMessage.conversation_id == conversation.id)
        .order_by(ChatMessage.id.asc())
        .all()
    )
    history = [
        {"id": m.id, "role": m.role, "content": m.content}
        for m in history_msgs
    ]
    if history and settings.history_token_budget_enabled and emergency_answer is None:
        cursor = conversation.history_summary_cursor or 0
        history, summary, latest = prepare_history(
            history, question, conversation.history_summary or [], cursor,
            recent_budget=settings.history_recent_tokens,
            archive_budget=settings.history_archive_tokens if settings.history_summary_enabled else 0,
        )
        if settings.history_summary_enabled and latest > cursor:
            # 同一会话并发时，较早的请求不能覆盖更新的摘要。
            db.query(Conversation).filter(
                Conversation.id == conversation.id,
                Conversation.user_id == user.id,
                Conversation.history_summary_cursor < latest,
            ).update({
                Conversation.history_summary: summary,
                Conversation.history_summary_cursor: latest,
            }, synchronize_session=False)

    # 3. 保存用户消息
    user_msg = ChatMessage(
        conversation_id=conversation.id,
        role="user",
        content=display_question,
    )
    db.add(user_msg)
    db.commit()  # 立即提交，确保会话和用户消息持久化（不依赖 SSE 流完成）

    # commit 后 conversation 对象过期，记录 ID 供后续使用
    conversation_id = conversation.id

    # ⚠️ detached 实例坑（阶段五）：get_current_user 用的是**请求作用域**的 db session，
    # 而下面的 event_generator 在 session 关闭之后才迭代。所以**不要**在生成器里访问
    # `user.id` —— 那时 user 已与 session 解绑，会抛 DetachedInstanceError。
    # 需要在流里用到当前用户时，必须在这里先取出标量（int），生成器内只用它。
    # （与上一句"commit 后对象过期"同理，机制不同：那边是 expire，这边是 detach，
    # 后果都是拿不到属性。）
    # 长期记忆按用户分桶（T57）正是这种用法：先取 user_id，再传进 stream_answer。
    user_id = user.id

    # 读取用户结构化健康档案（年龄/性别/身高体重/临床病史），注入问答链路
    from .patient_profile import format_profile_for_prompt, get_profile

    patient_profile_text = format_profile_for_prompt(await asyncio.to_thread(get_profile, user_id))

    # 4. 流式生成回答（阶段二：有挂起的澄清中断 → 本条消息作为 resume 值恢复图）
    # 急症分支不建图、不建流：下面 event_generator 会直接产出确定性文本。
    from .graph import get_graph, thread_config, astream_resume

    config = thread_config(conversation_id)
    resuming = False
    stream = None
    if emergency_answer is None:
        if settings.graph_checkpointer_enabled:
            # 暂停中的图 next 非空（只有 interrupt 会造成这种状态）。
            # ⚠️ 必须走 aget_state：AsyncSqliteSaver 的同步方法在事件循环线程
            # 调用会抛 InvalidStateError，而本端点整体跑在事件循环上。
            snapshot = await (await get_graph()).aget_state(config)
            resuming = bool(snapshot and snapshot.next)

        if resuming:
            # resume 路径的 user_id 来自 checkpoint 里的 state（首轮写入后持久化），
            # 不需要重传 —— 同一 thread 只可能属于同一个用户。
            resume_reply = (
                f"{question}\n\n[补充上传资料]\n{attachment_context[:1500]}"
                if attachment_context
                else question
            )
            stream = astream_resume(resume_reply, history, config)
        else:
            stream = stream_answer(
                question,
                history,
                config=config,
                user_id=user_id,
                patient_profile=patient_profile_text,
                attachment_context=attachment_context,
            )

    # 5. 收集完整回答、sources 与展示元数据（思考过程/用时/检索链路/耗时等，持久化到 chat_messages.meta）
    full_answer = ""
    sources_data = None
    reasoning_acc = ""
    rewrite_val = ""
    trace_acc: list[dict] = []
    timings_acc: list[dict] = []

    def _build_meta(elapsed_ms: int | None = None, emergency_info: dict | None = None) -> dict | None:
        m: dict = {}
        if reasoning_acc.strip():
            m["reasoning"] = reasoning_acc.strip()[:12000]
        if rewrite_val:
            m["rewrite"] = rewrite_val
        if trace_acc:
            m["trace"] = trace_acc
        if timings_acc:
            m["timings"] = timings_acc
        if elapsed_ms is not None:
            m["elapsed_ms"] = max(0, int(elapsed_ms))
        if emergency_info:
            m["emergency"] = emergency_info
        return m or None

    async def event_generator():
        nonlocal full_answer, sources_data, reasoning_acc, rewrite_val, trace_acc, timings_acc

        # 落库是否已在正常路径完成 —— 正常路径要先落库、再用 message_id 推事件，
        # 所以不能把落库一律塞在 finally 里（finally 里 yield 在被取消时会炸）。
        # finally 只兜「异常 / 客户端断开」这两条没走到落库的路。
        saved = False

        # 新会话先推送会话ID，并在后台异步精修会话标题
        if is_new_conversation:
            yield {
                "event": "message",
                "data": json_mod.dumps(
                    {"type": "conversation_id", "data": conversation_id},
                    ensure_ascii=False,
                ),
            }
            if emergency_answer is None:
                asyncio.create_task(_refresh_conversation_title(conversation_id, user_id, question))

        # ===== 急症分支（阶段七）=====
        # 确定性文本，不迭代图的流；先推显式 emergency 事件让前端精准展示急救卡，
        # 再分段推送 token，末尾补推 elapsed、sources=[] 与 message_id 正常收口。
        if emergency_answer is not None:
            em_info = {
                "category": emergency_hit.category,
                "matched": emergency_hit.matched,
            }
            yield {
                "event": "message",
                "data": json_mod.dumps({"type": "emergency", "data": em_info}, ensure_ascii=False),
            }
            for i in range(0, len(emergency_answer), 18):
                yield {
                    "event": "message",
                    "data": json_mod.dumps(
                        {"type": "token", "data": emergency_answer[i:i + 18]},
                        ensure_ascii=False,
                    ),
                }
                await asyncio.sleep(0.012)
            elapsed_ms = int((time.monotonic() - started_at) * 1000)
            yield {
                "event": "message",
                "data": json_mod.dumps({"type": "elapsed", "data": elapsed_ms}, ensure_ascii=False),
            }
            yield {
                "event": "message",
                "data": json_mod.dumps({"type": "sources", "data": []}, ensure_ascii=False),
            }
            full_answer = emergency_answer
            saved_msg = await asyncio.to_thread(
                _persist_assistant_message,
                conversation_id,
                full_answer,
                [],
                False,
                _build_meta(elapsed_ms=elapsed_ms, emergency_info=em_info),
            )
            if saved_msg:
                yield _message_id_event(*saved_msg, elapsed_ms=elapsed_ms)
            await asyncio.to_thread(
                record_run,
                kind="chat",
                status="emergency",
                user_id=user_id,
                question=question,
                answer=full_answer,
                elapsed_ms=elapsed_ms,
                model="rules",
                sources_count=0,
                trace=[{"step": "safety", "category": emergency_hit.category,
                        "matched": emergency_hit.matched}],
            )
            return

        # 立即推送初始思考阶段，让前端 <50ms 呈现实时思考状态而非空白等待
        yield {
            "event": "message",
            "data": json_mod.dumps(
                {"type": "stage", "data": "正在理解问题并准备检索…"},
                ensure_ascii=False,
            ),
        }

        run_status = "ok"
        run_error: str | None = None

        with use_user_llm_context(user_id):
            try:
                # 流空闲看门狗（理由见 config.sse_idle_timeout_sec 与 _watchdog_iter）：
                idle = settings.sse_idle_timeout_sec
                async for payload, timed_out in _watchdog_iter(stream, idle):
                    if timed_out:
                        run_status = "timeout"
                        print(f"[chat] 流空闲超过 {idle:.0f}s，主动收尾")
                        full_answer = (
                            full_answer + IDLE_TIMEOUT_PARTIAL
                            if full_answer else IDLE_TIMEOUT_NO_CONTENT
                        )
                        yield {
                            "event": "message",
                            "data": json_mod.dumps(
                                {"type": "correction",
                                 "data": {"answer": full_answer,
                                          "invalid_citations": [],
                                          "verdict": "stream_idle_timeout"}},
                                ensure_ascii=False,
                            ),
                        }
                        yield {
                            "event": "message",
                            "data": json_mod.dumps({"type": "sources", "data": []}, ensure_ascii=False),
                        }
                        break

                    # 解析 payload 收集完整回答、思考过程、检索链路与 sources
                    clarify_text = None
                    try:
                        evt = json_mod.loads(payload)
                        etype = evt.get("type")
                        if etype == "token":
                            full_answer += evt["data"]
                        elif etype == "reasoning" and isinstance(evt.get("data"), str):
                            reasoning_acc += evt["data"]
                        elif etype == "rewrite" and isinstance(evt.get("data"), str):
                            rewrite_val = evt["data"]
                        elif etype == "trace" and isinstance(evt.get("data"), list):
                            trace_acc = evt["data"]
                        elif etype == "timings" and isinstance(evt.get("data"), list):
                            timings_acc = evt["data"]
                        elif etype == "correction":
                            full_answer = (evt.get("data") or {}).get("answer") or full_answer
                        elif etype == "sources":
                            sources_data = evt["data"]
                        elif etype == "clarification_request":
                            clarify_text = (evt.get("data") or {}).get("message", "")
                    except Exception:
                        pass

                    yield {"event": "message", "data": payload}

                    if clarify_text is not None:
                        full_answer = clarify_text
                        elapsed_ms = int((time.monotonic() - started_at) * 1000)
                        yield {
                            "event": "message",
                            "data": json_mod.dumps({"type": "elapsed", "data": elapsed_ms}, ensure_ascii=False),
                        }
                        saved_msg = await asyncio.to_thread(
                            _persist_assistant_message,
                            conversation_id,
                            clarify_text,
                            [],
                            True,
                            _build_meta(elapsed_ms=elapsed_ms),
                        )
                        saved = True
                        if saved_msg:
                            yield _message_id_event(*saved_msg, elapsed_ms=elapsed_ms)

                # 正常收尾：推本轮准确耗时并落库拿到 message_id 再推前端。
                if not saved:
                    elapsed_ms = int((time.monotonic() - started_at) * 1000)
                    yield {
                        "event": "message",
                        "data": json_mod.dumps({"type": "elapsed", "data": elapsed_ms}, ensure_ascii=False),
                    }
                    saved_msg = await asyncio.to_thread(
                        _persist_assistant_message,
                        conversation_id,
                        full_answer,
                        sources_data,
                        False,
                        _build_meta(elapsed_ms=elapsed_ms),
                    )
                    saved = True
                    if saved_msg:
                        yield _message_id_event(*saved_msg, elapsed_ms=elapsed_ms)

            except asyncio.CancelledError:
                run_status = "error"
                run_error = "client_disconnected"
                print("[chat] 客户端断开连接，保存已生成的部分回答")
                raise
            except Exception as e:
                run_status = "error"
                run_error = f"{type(e).__name__}: {e}"
                print(f"[chat][错误] 流式问答异常: {run_error}")
                yield {
                    "event": "error",
                    "data": json_mod.dumps(
                        {"type": "error", "data": "服务暂时异常，请稍后重试"}, ensure_ascii=False
                    ),
                }
            finally:
                final_elapsed_ms = int((time.monotonic() - started_at) * 1000)
                if not saved:
                    _persist_assistant_message(
                        conversation_id,
                        full_answer,
                        sources_data,
                        False,
                        _build_meta(elapsed_ms=final_elapsed_ms),
                    )
                record_run(
                    kind="chat",
                    status=run_status,
                    user_id=user_id,
                    question=question,
                    answer=full_answer,
                    elapsed_ms=final_elapsed_ms,
                    model=get_value("llm.model", settings.llm_model),
                    sources_count=len(sources_data or []),
                    error=run_error,
                )

    return EventSourceResponse(
        event_generator(),
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


# 入口
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.backend_host,
        port=settings.backend_port,
        reload=True,
    )
