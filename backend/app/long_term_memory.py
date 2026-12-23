"""跨会话长期记忆（T62-⑦）—— LangGraph BaseStore

与 focus_entity 的分工（**别把这两件事混起来**）
    `focus_entity` 是 **thread 内**的：靠 checkpointer 保留，换会话就没了，
    它记住的是"这一轮在聊哪个病"。
    本模块是 **跨会话**的：记住"这个用户身上长期成立的事"—— 慢病史、过敏史、长期用药。
    两者的**生命周期不同**，塞进同一个字段必然互相污染，所以刻意分成两套存储。

为什么用 langgraph 的 SqliteStore，而不是再写一张 MySQL 表
    ① 它是官方的 `BaseStore` 实现，接口稳定，与 checkpointer 同源（都是 sqlite）；
    ② 记忆是"图的上下文"，不是业务实体 —— 放进业务库会让"删会话"与"删记忆"的
       语义纠缠（会话删了，病史该不该删？答案是不该，所以它本就不该挂在会话上）；
    ③ 零新依赖，不用为了一个 KV 引入 Postgres。

⚠️ 为什么用**同步** `SqliteStore` 而不是 `AsyncSqliteStore`
    本项目所有图节点都是 sync（`def`），而 AsyncSqliteStore 只有 async 接口，
    sync 节点里没法 await。记忆读写是几条极小的 sqlite 语句（KB 级），
    在事件循环线程里同步执行的开销可以忽略；换成 async 就得把整条节点链改 async，
    那是另一个量级的改动（还会撞上 ⑧ 那条"节点级超时只支持 async"的坑）。
    **这是有意的取舍，不是漏考虑。**

⚠️ 建连接必须 `sqlite3.connect(path, isolation_level=None)`
    默认的隐式事务会让 store 内部 `BEGIN` 报
    `sqlite3.OperationalError: cannot start a transaction within a transaction`
    （实测：不传 isolation_level 时 `put()` 直接炸）。autocommit 模式才是它的预期用法。

只收三类事实
    慢病史 / 过敏史 / 长期用药。刻意**不收**"这次哪里疼"这类当轮信息 ——
    那是 focus_entity 的活。收进来会让记忆变成"什么都往里塞"，噪音盖过信号。

按用户分 namespace（T57 已落地）
    namespace 为 `("user", str(user_id))`，每个账号一个桶 —— 记忆里装的是
    "这个人有什么慢病史、对什么过敏"，跨账号可见就是**病史泄露**，比会话串号更严重。

    ⚠️ **拿不到 user_id 时一律不读也不写**（不是退回公共桶）。曾用过
    `("user", "default")`，但那是个共享桶：一旦某个调用路径漏传 user_id，
    所有人的记忆会静默汇到一起。宁可这个功能静默失效，也不要串号。

    ⚠️ 存量数据：`("user","default")` 下的旧条目不会出现在任何用户视角里。
    `long_term_memory_enabled` 默认 False（config.py），实际影响≈0，故不做搬迁。

    user_id 从哪来：`GraphState.user_id`，由 main.py 在组装初始 state 时写入
    （见 graph.py 的 `astream_answer`）。节点签名是 `(state)` 拿不到
    `config["configurable"]`，所以走 state 而不是给 13 个节点加 `config` 参数。
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
from pathlib import Path

from langgraph.store.sqlite import SqliteStore

from .config import settings
from .llm import get_aux_llm

# 记忆只认这三类；kind 的取值与中文标签
KIND_LABELS: dict[str, str] = {
    "history": "慢病史",
    "allergy": "过敏史",
    "medication": "长期用药",
}

_store: SqliteStore | None = None
_conn: sqlite3.Connection | None = None
_store_lock = threading.RLock()

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def get_store() -> SqliteStore:
    """SqliteStore 单例（同步、线程安全）。首次调用建库、建表。

    ⚠️ `isolation_level=None` 不能省，理由见模块 docstring。
    ⚠️ `check_same_thread=False` + `_store_lock` 不能省：LangGraph `astream()`
       在线程池中调度同步节点（node_recall / node_remember），默认同线程约束会在
       跨工作线程访问时直接抛 sqlite3.ProgrammingError。
    """
    global _store, _conn
    with _store_lock:
        if _store is not None:
            return _store
        db_path = Path(__file__).resolve().parent.parent / settings.long_term_memory_db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        _conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        _store = SqliteStore(_conn)
        _store.setup()
        return _store


# --------------------------------------------------------------------------
# 读写
# --------------------------------------------------------------------------

def _make_key(kind: str, text: str) -> str:
    """同 kind + 同文本 ⇒ 同 key ⇒ put 幂等（天然去重，不用先查后写）。"""
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    return f"{kind}:{digest}"


def _ns(user_id) -> tuple[str, ...] | None:
    """user_id → store namespace。**拿不到就返回 None**（调用方据此跳过）。

    不退回公共桶是有意的：共享桶会让"漏传 user_id"退化成"所有人记忆混在一起"，
    而那是静默的 —— 只有等某个用户看到别人的病史才会发现。返回 None 让它在
    源头就停住，症状是"记忆没生效"，比串号容易发现得多。
    """
    if user_id is None or str(user_id).strip() == "":
        return None
    return ("user", str(user_id))


def remember(user_id, kind: str, text: str) -> str | None:
    """写入一条记忆。无 user_id、kind 非法或文本为空则跳过（返回 None）。"""
    ns = _ns(user_id)
    if ns is None:
        return None
    kind = (kind or "").strip().lower()
    text = (text or "").strip()
    if kind not in KIND_LABELS or not text:
        return None
    text = text[:120]
    with _store_lock:
        get_store().put(ns, _make_key(kind, text), {"kind": kind, "text": text})
    return text


def recall_items(user_id) -> list[dict]:
    """读出该用户的全部记忆，按 kind 排序（顺序稳定，便于断言与展示）。"""
    ns = _ns(user_id)
    if ns is None:
        return []
    with _store_lock:
        items = get_store().search(ns, limit=100)
    out = [{"kind": (it.value or {}).get("kind", ""),
            "text": (it.value or {}).get("text", "")} for it in items]
    return sorted([i for i in out if i["kind"] in KIND_LABELS and i["text"]],
                  key=lambda i: (list(KIND_LABELS).index(i["kind"]), i["text"]))


def recall_text(user_id) -> str:
    """把记忆拼成一段可注入 prompt 的文本；没有记忆就返回空串。"""
    return recall(user_id)[1]


def recall(user_id) -> tuple[list[dict], str]:
    """一次读全：(条目列表, 注入用文本)。分开返回是为了让 trace 能报出条数。"""
    items = recall_items(user_id)
    if not items:
        return [], ""
    lines = [f"- {KIND_LABELS[i['kind']]}：{i['text']}" for i in items]
    return items, "【用户长期病史（跨会话记忆）】\n" + "\n".join(lines)


def clear(user_id) -> None:
    """清空该用户的全部记忆（测试与"忘记我"类需求用）。"""
    ns = _ns(user_id)
    if ns is None:
        return
    with _store_lock:
        store = get_store()
        for it in store.search(ns, limit=1000):
            store.delete(ns, it.key)


# --------------------------------------------------------------------------
# 抽取（唯一一次 LLM 调用；解析失败一律当"这轮没有可记的"）
# --------------------------------------------------------------------------

_EXTRACT_PROMPT = """从下面这一轮医患对话中，提取**长期成立、且对以后问诊有影响**的事实。

只提取这三类，其他一律不要：
  1. history     慢病史（长期存在的疾病，如"高血压 10 年""2 型糖尿病"）
  2. allergy     过敏史（如"对青霉素过敏"）
  3. medication  长期用药（如"长期服用华法林"）

**不要**提取：这次的症状、这次问的疾病、医生的建议、用户没说过的推断。
宁可不提，也不要把当轮信息写成长期事实。

【输出】只输出一个 JSON 数组，不要解释、不要代码块。元素格式：
  {{"kind": "history|allergy|medication", "text": "一句话事实"}}
没有任何可记的就输出 []

示例：
  用户：我妈有高血压，我最近头晕
  => [{{"kind": "history", "text": "家族史：母亲有高血压"}}]
  （"我最近头晕"是当轮症状，不收）

用户问题：{question}
助手回答：{answer}
"""


def _extract_memories_core(
    question: str,
    answer: str,
    *,
    raise_on_llm_error: bool = False,
) -> list[dict]:
    prompt = _EXTRACT_PROMPT.format(question=question, answer=(answer or "")[:1500])
    try:
        raw = str(
            get_aux_llm(temperature=0, timeout=settings.llm_memory_timeout_sec)
            .invoke(prompt)
            .content
        )
    except Exception as e:
        if raise_on_llm_error:
            raise
        print(f"[长期记忆] 抽取失败，跳过本轮记忆: {type(e).__name__}: {e}")
        return []
    try:
        text = _FENCE_RE.sub("", raw).strip()
        start, end = text.find("["), text.rfind("]")
        if start < 0 or end <= start:
            return []
        arr = json.loads(text[start:end + 1])
        if not isinstance(arr, list):
            return []
        out = []
        for item in arr:
            if not isinstance(item, dict):
                continue
            kind = str(item.get("kind", "")).strip().lower()
            fact = str(item.get("text", "")).strip()
            if kind in KIND_LABELS and fact:
                out.append({"kind": kind, "text": fact[:120]})
        return out
    except Exception as e:
        print(f"[长期记忆] 解析失败，跳过本轮记忆: {type(e).__name__}: {e}")
        return []


def extract_memories(question: str, answer: str) -> list[dict]:
    """调一次 LLM 抽取长期事实。**任何失败都返回 []**（记忆层绝不成为故障点）。

    超时用 `llm_memory_timeout_sec`（5s）而不是通用的 15s：本函数在
    `ground_check → remember → END` 上，而 `_astream_run` 是**整图跑完**才推
    sources 与 message_id —— 用户已经看到完整回答，却还要等它跑完才拿到
    👍/👎 按钮。记忆晚一轮写进去没人会察觉，晚 15s 让按钮不出现则很刺眼。
    """
    return _extract_memories_core(question, answer, raise_on_llm_error=False)


def _learn_from_turn_core(
    user_id,
    question: str,
    answer: str,
    *,
    raise_on_llm_error: bool = False,
) -> list[dict]:
    if _ns(user_id) is None:
        return []
    facts = _extract_memories_core(question, answer, raise_on_llm_error=raise_on_llm_error)
    if not facts:
        return []
    with _store_lock:
        before = {(i["kind"], i["text"]) for i in recall_items(user_id)}
        written = []
        for f in facts:
            remember(user_id, f["kind"], f["text"])
            if (f["kind"], f["text"]) not in before:
                written.append(f)
        return written


def learn_from_turn(user_id, question: str, answer: str) -> list[dict]:
    """抽一轮 → 写进该用户的桶，返回**新写入**的条目（已存在的被 key 去重掉）。

    无 user_id 时直接返回 []，**连 LLM 抽取都不做** —— 抽出来也没地方放，
    白花一次调用。
    """
    return _learn_from_turn_core(user_id, question, answer, raise_on_llm_error=False)


_DEFAULT_RECALL = recall
_DEFAULT_LEARN_FROM_TURN = learn_from_turn
