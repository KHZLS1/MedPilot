"""Agent 运行观测（阶段七）：把每次问答/分诊的运行结果落一行，供管理端看板。

为什么独立成模块而不是塞进 main.py
--------------------------------
1. **fail-open 要写在一处**：观测是"锦上添花"，任何异常（表没迁移、库断开）
   都必须被吞掉，绝不能让它把一次正常回答变成 500。集中在这里只需审一遍。
2. **问答与分诊都要用**：triage.py 与 main.py 各写一份 try/except 迟早漂移。
3. 统计口径（成功率、平均耗时、转化率）也需要一个唯一事实来源。

所有时间都用 `datetime.now()`（与 models 的默认值同一时钟），避免 UTC/本地混用
导致看板上的"今天"少算或多算 8 小时。
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta

from sqlalchemy import case, func

from .config import settings
from .database import SessionLocal
from .models import AgentRun, TriageRecord


def estimate_tokens(text: str) -> int:
    """粗略估算 token 数：中文约 2 字/token，英文约 4 字符/token，取较大者。

    只用于观测（成本/上下文压力趋势），不参与任何业务判断，所以不值得引入
    真正 tokenizer 的依赖与开销。
    """
    raw = text or ""
    if not raw:
        return 0
    chinese = sum(1 for ch in raw if "\u4e00" <= ch <= "\u9fff")
    other = len(raw) - chinese
    return max(chinese // 2 + 1 if chinese else 0, other // 4 + 1 if other else 0)


def _dump(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        return None


def record_run(
    *,
    kind: str,
    status: str = "ok",
    user_id: int | None = None,
    question: str = "",
    answer: str = "",
    elapsed_ms: int = 0,
    model: str | None = None,
    sources_count: int = 0,
    trace=None,
    error: str | None = None,
) -> None:
    """写入一次运行记录。任何异常都只打印，不影响调用方。"""
    if not settings.agent_run_logging_enabled:
        return
    try:
        db = SessionLocal()
        try:
            db.add(
                AgentRun(
                    user_id=user_id,
                    kind=kind,
                    status=status,
                    question=(question or "")[:2000],
                    answer_chars=len(answer or ""),
                    elapsed_ms=max(0, int(elapsed_ms)),
                    model=(model or "")[:64] or None,
                    sources_count=max(0, int(sources_count or 0)),
                    trace=_dump(trace),
                    error=(error or "")[:500] or None,
                )
            )
            db.commit()
        finally:
            db.close()
    except Exception as e:
        print(f"[observability][警告] 写入运行记录失败: {type(e).__name__}: {e}")


def list_runs(limit: int = 50, kind: str | None = None) -> list[dict]:
    """最近运行列表（按时间倒序）。库异常时返回空列表。"""
    db = SessionLocal()
    try:
        query = db.query(AgentRun)
        if kind:
            query = query.filter(AgentRun.kind == kind)
        rows = (
            query.order_by(AgentRun.created_at.desc(), AgentRun.id.desc())
            .limit(max(1, min(limit, 200)))
            .all()
        )
        return [
            {
                "id": r.id,
                "user_id": r.user_id,
                "kind": r.kind,
                "status": r.status,
                "question": (r.question or "")[:120],
                "answer_chars": r.answer_chars,
                "elapsed_ms": r.elapsed_ms,
                "model": r.model,
                "sources_count": r.sources_count,
                "error": r.error,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]
    except Exception as e:
        print(f"[observability][警告] 读取运行记录失败: {type(e).__name__}: {e}")
        return []
    finally:
        db.close()


def _since(days: int) -> datetime:
    return datetime.now() - timedelta(days=max(1, days))


def run_stats(days: int = 7) -> dict:
    """问答/分诊运行统计（SQL 侧聚合，不把全表大文本列拉进内存）。

    成功率口径：`ok` 与 `emergency`（急症安全网正常拦截）均属于成功处理；
    平均耗时仅统计 `ok`（避免 0ms 规则拦截把 LLM 延迟均值拉偏）。
    """
    since = _since(days)
    db = SessionLocal()
    try:
        kind_rows = (
            db.query(AgentRun.kind, func.count(AgentRun.id))
            .filter(AgentRun.created_at >= since)
            .group_by(AgentRun.kind)
            .all()
        )
        status_rows = (
            db.query(AgentRun.status, func.count(AgentRun.id))
            .filter(AgentRun.created_at >= since)
            .group_by(AgentRun.status)
            .all()
        )
        avg_elapsed_val = (
            db.query(func.avg(AgentRun.elapsed_ms))
            .filter(AgentRun.created_at >= since, AgentRun.status == "ok")
            .scalar()
        )
    except Exception as e:
        print(f"[observability][警告] 运行统计失败: {type(e).__name__}: {e}")
        return {
            "total": 0, "ok": 0, "success_rate": 0.0, "avg_elapsed_ms": 0,
            "by_kind": {}, "by_status": {},
        }
    finally:
        db.close()

    by_kind = {k: int(c) for k, c in kind_rows}
    by_status = {s: int(c) for s, c in status_rows}
    total = sum(by_status.values())
    ok_count = by_status.get("ok", 0)
    success_count = ok_count + by_status.get("emergency", 0)
    avg_elapsed = round(float(avg_elapsed_val)) if avg_elapsed_val is not None else 0
    return {
        "total": total,
        "ok": success_count,
        "success_rate": round(success_count / total, 3) if total else 0.0,
        "avg_elapsed_ms": avg_elapsed,
        "by_kind": by_kind,
        "by_status": by_status,
    }


def triage_stats(days: int = 7, top_n: int = 5) -> dict:
    """分诊统计：总量、急症拦截、转化率与热门科室（SQL 侧聚合）。"""
    since = _since(days)
    db = SessionLocal()
    try:
        agg = (
            db.query(
                func.count(TriageRecord.id),
                func.coalesce(
                    func.sum(case((TriageRecord.urgency == "emergency", 1), else_=0)), 0
                ),
                func.coalesce(
                    func.sum(case((TriageRecord.status == "converted", 1), else_=0)), 0
                ),
                func.avg(TriageRecord.confidence),
            )
            .filter(TriageRecord.created_at >= since)
            .one()
        )
        top_rows = (
            db.query(TriageRecord.department, func.count(TriageRecord.id).label("cnt"))
            .filter(
                TriageRecord.created_at >= since,
                TriageRecord.department.isnot(None),
                TriageRecord.department != "",
            )
            .group_by(TriageRecord.department)
            .order_by(func.count(TriageRecord.id).desc())
            .limit(max(1, top_n))
            .all()
        )
    except Exception as e:
        print(f"[observability][警告] 分诊统计失败: {type(e).__name__}: {e}")
        return {
            "total": 0, "emergency": 0, "converted": 0,
            "conversion_rate": 0.0, "avg_confidence": 0.0, "top_departments": [],
        }
    finally:
        db.close()

    total = int(agg[0] or 0)
    emergency = int(agg[1] or 0)
    converted = int(agg[2] or 0)
    avg_conf = round(float(agg[3]), 3) if agg[3] is not None else 0.0
    return {
        "total": total,
        "emergency": emergency,
        "converted": converted,
        "conversion_rate": round(converted / total, 3) if total else 0.0,
        "avg_confidence": avg_conf,
        "top_departments": [{"name": name, "count": int(cnt)} for name, cnt in top_rows],
    }
