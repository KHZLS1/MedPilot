"""单轮问答分环节测速（阶段六 Step 0）

为什么需要它
    P1/P2/P3 的收益必须有数字支撑，否则"优化了多少"全是猜的。本脚本直连
    `app.graph.astream_answer`（**不走 HTTP**，避开前端与网络噪声），复用后端
    Step 0 新增的 `timings` 事件，产出：

      · 每节点 p50 / p95 / max 墙钟
      · 单轮总墙钟 p50 / p95 / max
      · 每轮 LLM 调用次数（按当前开关组合实测）
      · 各节点的**理论最坏墙钟**（timeout × 客户端重试 × 节点重试）

    结果落盘 `data/eval/turn_bench/<timestamp>.json`，供阶段间逐位对比。

⚠️ 全栈脚本：需要真 Milvus + LLM Key（与 test_lifespan.py 同级），**不进 CI**。
   与 `scripts/benchmark.py`（入库测速）是两回事，别改那个。

跑法
    cd backend
    python scripts/benchmark_turn.py                 # 默认：10 题单轮 + 3 组多轮，跑两遍对照
    python scripts/benchmark_turn.py --limit 5       # 只跑前 5 题单轮
    python scripts/benchmark_turn.py --no-multi      # 跳过 3 组多轮
    python scripts/benchmark_turn.py --single-pass   # 只跑"缓存开启"那一遍
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

BACKEND_DIR = Path(__file__).resolve().parents[1]
EVAL_DIR = BACKEND_DIR / "data" / "eval"
TESTSET_PATH = EVAL_DIR / "eval_testset.json"
OUT_DIR = EVAL_DIR / "turn_bench"

# 3 组多轮：用于量"带历史"的那条路（改写走 _context_rewrite，路径与单轮不同）。
# 刻意选真会走医学路径的问题，避免全落在 chat 节点上测不到检索链路。
MULTI_TURN: list[list[str]] = [
    [
        "我最近老是头晕，浑身没劲，是怎么回事？",
        "那我需要去医院做什么检查？",
        "平时生活上要注意什么？",
    ],
    [
        "孩子这两天一直咳嗽，晚上更厉害。",
        "需要吃止咳药吗？",
        "什么情况下必须马上去医院？",
    ],
    [
        "体检报告说我血压偏高，145/95。",
        "这种情况要吃药吗？",
        "饮食上应该怎么控制？",
    ],
]

# 记忆写入按用户分桶（T57）：给一个 bench 专用 user_id，别用 None
# —— None 会让 recall / remember 静默跳过，remember 的耗时就测不到了（P4 要这个数）。
BENCH_USER_ID = "bench-user"

# 会话 id 从一个大偏移起步，避免与真实会话（以及彼此）撞 thread
_CONV_BASE = 9_700_000


def _pct(values: list[float], q: float) -> float:
    """最近秩百分位。样本只有十几条，插值法会给出并不存在的"平均值"，不如秩法诚实。"""
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))
    return s[idx]


async def _run_turn(question: str, history: list[dict], conv_id: int) -> dict:
    """跑一轮，返回 {node_ms, total_ms, interrupted, errored, answer_len}。

    ⚠️ 只解析事件、不做任何业务处理 —— 本脚本是**观测者**，不是另一个客户端。
    """
    from app.graph import astream_answer, thread_config

    config = thread_config(conv_id)
    node_ms: dict[str, float] = {}
    answer_len = 0
    interrupted = False
    errored = False
    t0 = time.perf_counter()

    async for payload in astream_answer(
        question, history or None, config=config, user_id=BENCH_USER_ID
    ):
        evt = json.loads(payload)
        etype = evt.get("type")
        if etype == "timings":
            for entry in evt.get("data") or []:
                node = entry.get("node")
                if node:
                    # 同一节点一轮内理论上只跑一次；真重复就累加，别丢数据
                    node_ms[node] = node_ms.get(node, 0.0) + float(entry.get("ms") or 0)
        elif etype == "token":
            answer_len += len(evt.get("data") or "")
        elif etype == "clarification_request":
            interrupted = True
        elif etype == "error":
            errored = True

    return {
        "node_ms": node_ms,
        "total_ms": (time.perf_counter() - t0) * 1000,
        "interrupted": interrupted,
        "errored": errored,
        "answer_len": answer_len,
    }


async def _run_pass(label: str, questions: list[str], multi: list[list[str]]) -> dict:
    """跑一遍全部题（单轮 + 多轮），返回聚合结果。"""
    from app.checkpointer import delete_thread

    print(f"\n===== {label} =====")
    turns: list[dict] = []
    conv_id = _CONV_BASE + int(time.time()) % 1000 * 100

    # ---- 单轮：每题一个新 thread ----
    for i, q in enumerate(questions):
        conv_id += 1
        await delete_thread(conv_id)          # 清掉可能存在的旧快照，保证从空状态起步
        r = await _run_turn(q, [], conv_id)
        turns.append(r)
        flag = " [澄清中断]" if r["interrupted"] else (" [错误]" if r["errored"] else "")
        print(f"  单轮 {i + 1}/{len(questions)}  {r['total_ms'] / 1000:6.2f}s{flag}  {q[:24]}")

    # ---- 多轮：每组一个 thread，逐轮累积 history ----
    for gi, seq in enumerate(multi):
        conv_id += 1
        await delete_thread(conv_id)
        history: list[dict] = []
        for turn_i, q in enumerate(seq):
            r = await _run_turn(q, history, conv_id)
            turns.append(r)
            # 用占位助手回复即可：改写只读用户侧主题，助手正文不影响改写口径
            history.append({"role": "user", "content": q})
            history.append({"role": "assistant", "content": "（benchmark 占位回答）"})
            flag = " [澄清中断]" if r["interrupted"] else (" [错误]" if r["errored"] else "")
            print(f"  多轮 {gi + 1}-{turn_i + 1}    {r['total_ms'] / 1000:6.2f}s{flag}  {q[:24]}")

    return _aggregate(turns)


def _aggregate(turns: list[dict]) -> dict:
    from app.graph import _KIND_LLM_AUX, _KIND_LLM_STREAM, _NODE_KINDS

    nodes: dict[str, list[float]] = {}
    for t in turns:
        for node, ms in t["node_ms"].items():
            nodes.setdefault(node, []).append(ms)

    totals = [t["total_ms"] for t in turns]

    # 每轮实际发生的 LLM 调用次数（按节点类别数，同轮重复也算多次）
    llm_calls = [
        sum(1 for n in t["node_ms"] if _NODE_KINDS.get(n) in (_KIND_LLM_AUX, _KIND_LLM_STREAM))
        for t in turns
    ]

    return {
        "turns": len(turns),
        "nodes": {
            node: {
                "n": len(v),
                "p50_ms": round(_pct(v, 0.50)),
                "p95_ms": round(_pct(v, 0.95)),
                "max_ms": round(max(v)),
                "mean_ms": round(sum(v) / len(v)),
            }
            for node, v in sorted(nodes.items(), key=lambda kv: -_pct(kv[1], 0.95))
        },
        "total": {
            "p50_ms": round(_pct(totals, 0.50)),
            "p95_ms": round(_pct(totals, 0.95)),
            "max_ms": round(max(totals)),
            "mean_ms": round(sum(totals) / len(totals)),
        },
        "llm_calls_per_turn": {
            "p50": _pct([float(c) for c in llm_calls], 0.50),
            "max": max(llm_calls) if llm_calls else 0,
        },
        "interrupted_turns": sum(1 for t in turns if t["interrupted"]),
        "errored_turns": sum(1 for t in turns if t["errored"]),
        "empty_answers": sum(1 for t in turns if t["answer_len"] == 0 and not t["interrupted"]),
    }


def _worst_case_table() -> list[dict]:
    """按配置算各节点理论最坏墙钟（= 单次超时 × 客户端尝试 × 节点尝试）。"""
    from app.config import settings
    from app.graph import _KIND_LLM_AUX, _NODE_KINDS

    node_attempts = settings.node_retry_max_attempts if settings.node_retry_enabled else 1
    aux_attempts = settings.node_retry_aux_max_attempts if settings.node_retry_enabled else 1

    rows: list[dict] = []
    for node, kind in _NODE_KINDS.items():
        if kind == _KIND_LLM_AUX:
            # ⑦ 记忆抽取单独一个更短的超时
            timeout = (
                settings.llm_memory_timeout_sec if node == "remember"
                else settings.llm_aux_timeout_sec
            )
            worst = timeout * (settings.llm_aux_max_retries + 1) * aux_attempts
        else:
            # 流式生成节点：节点级恒不挂重试，只有客户端层的 1 次重试
            timeout = settings.llm_timeout_sec
            worst = timeout * 2
        rows.append({"node": node, "kind": kind, "timeout_sec": timeout, "worst_sec": round(worst)})
    return sorted(rows, key=lambda r: -r["worst_sec"])


def _print_report(agg: dict) -> None:
    print(f"  样本 {agg['turns']} 轮  "
          f"（澄清 {agg['interrupted_turns']} / 错误 {agg['errored_turns']} / "
          f"空答 {agg['empty_answers']}）")
    print(f"  单轮总墙钟  p50 {agg['total']['p50_ms'] / 1000:.2f}s  "
          f"p95 {agg['total']['p95_ms'] / 1000:.2f}s  "
          f"max {agg['total']['max_ms'] / 1000:.2f}s  "
          f"mean {agg['total']['mean_ms'] / 1000:.2f}s")
    print(f"  每轮 LLM 调用  中位 {agg['llm_calls_per_turn']['p50']:.0f} 次  "
          f"最多 {agg['llm_calls_per_turn']['max']} 次")
    print("  ---- 分节点（按 p95 降序）----")
    print(f"  {'节点':<14}{'n':>3}{'p50':>9}{'p95':>9}{'max':>9}{'mean':>9}")
    for node, s in agg["nodes"].items():
        print(f"  {node:<14}{s['n']:>3}"
              f"{s['p50_ms'] / 1000:>8.2f}s{s['p95_ms'] / 1000:>8.2f}s"
              f"{s['max_ms'] / 1000:>8.2f}s{s['mean_ms'] / 1000:>8.2f}s")


def _print_worst(worst: list[dict]) -> None:
    print("\n===== 理论最坏墙钟（按当前配置） =====")
    print(f"  {'节点':<14}{'类别':<12}{'单次超时':>9}{'最坏':>9}")
    for r in worst:
        print(f"  {r['node']:<14}{r['kind']:<12}{r['timeout_sec']:>8.1f}s{r['worst_sec']:>8}s")
    aux_total = sum(r["worst_sec"] for r in worst if r["kind"] == "llm_aux")
    print(f"  → 辅助节点全挂时最坏串行合计 ≈ {aux_total}s")


async def main() -> None:
    ap = argparse.ArgumentParser(description="单轮问答分环节测速（阶段六 Step 0）")
    ap.add_argument("--limit", type=int, default=10, help="单轮题数，默认 10")
    ap.add_argument("--no-multi", action="store_true", help="跳过 3 组多轮")
    ap.add_argument("--single-pass", action="store_true", help="只跑缓存开启那一遍")
    args = ap.parse_args()

    questions = [d["question"] for d in json.loads(TESTSET_PATH.read_text("utf-8"))[: args.limit]]
    multi = [] if args.no_multi else MULTI_TURN

    # ---- Pass A：按配置（rewrite 磁盘缓存可能命中）----
    agg_a = await _run_pass("Pass A · 缓存开启（as-configured）", questions, multi)
    _print_report(agg_a)

    # ---- Pass B：强制关掉改写缓存，隔离"缓存命中"对结论的污染 ----
    agg_b = None
    if not args.single_pass:
        import app.query_rewriter as qr
        from app.config import settings

        prev = settings.rewrite_cache_enabled
        settings.rewrite_cache_enabled = False
        # _get_cache() 把"是否启用"固化在模块级标志里，必须一并重置，否则改了配置也不生效
        qr._cache_ready = False
        qr._cache = None
        try:
            agg_b = await _run_pass("Pass B · 改写缓存关闭（每轮真调 LLM）", questions, multi)
            _print_report(agg_b)
        finally:
            settings.rewrite_cache_enabled = prev
            qr._cache_ready = False
            qr._cache = None

    worst = _worst_case_table()
    _print_worst(worst)

    # ---- 落盘 ----
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = OUT_DIR / f"{stamp}.json"
    out_path.write_text(
        json.dumps(
            {
                "timestamp": stamp,
                "limit": args.limit,
                "with_multi_turn": not args.no_multi,
                "pass_a_cache_on": agg_a,
                "pass_b_cache_off": agg_b,
                "worst_case": worst,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n结果已落盘：{out_path}")


if __name__ == "__main__":
    asyncio.run(main())