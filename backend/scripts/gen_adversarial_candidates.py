# -*- coding: utf-8 -*-
"""对抗样本候选生成 agent（离线）：把 badcase 与实测失败变成「待人工裁决的候选样本」

为什么需要它（补哪一条断掉的环）
--------------------------------
现在这条链是断的：

    反馈 👎 ──export_badcases.py──→ badcases.jsonl ──╳──→ 对抗集 ──→ eval_dialogue.py
    实测失败（dialogue_results）──╳──→ 对抗集

`export_badcases.py` 刻意只导素材、不自动入库（理由见它的 docstring：反馈是主观判断，
直接进评估集会把「用户当时的口味」固化成「正确答案」）。这个判断是对的，但它留下了一个
**纯人工的缺口**：素材要人逐条读、逐条归类、逐条改写成合规的样本条目（要满足
`expect_act`/`expect_route` 合法性、组内约定、多轮 history 形态、不与既有样本重复、
不取自语料……）。缺口没人填 ⇒ 对抗集就停在 71 条，而它正是"方向性错误"唯一的回归网。

本脚本只补**中间那一段**：把素材 → 候选条目，并做完全部可机械判定的自检。
最后一步（判"这条该不该进、进哪一组、要不要改"）**仍然留给人** —— 候选落
`data/eval/candidates.jsonl`，不碰 `adversarial_set.json`。

它为什么算一个 agent（而不是又一个批处理脚本）
----------------------------------------------
    规划：读实测失败与 badcase，按「本组现有条数 / 本组实测失败条数」排优先级
    工具：一组**纯函数**自检器（合法域 / 组内约定 / 去重 / 规则门误伤 / 语料泄漏）
    循环：提案 → 自检 → 把**具体拒绝理由**回灌给模型 → 重提，直到达标或用完预算
    观察回灌：回灌的是「上一轮哪条、因为什么被拒」，不是笼统的"再来一次"

⚠️ 三条纪律（与项目其它开关一致）
    1. **纯函数自检层零 LLM、零 IO**，可离线单测；LLM 只负责"写候选"这一件事。
    2. **任何一步失败都只是"这轮没产出"**，绝不中断整轮、绝不写坏文件（fail-open）。
    3. **不自动入库**。候选是"料"，`adversarial_set.json` 的改动必须由人来做 ——
       这与 `export_badcases.py` 同一条理由。
    4. 温度固定 0.0，但**别指望可复现**：LLM 生成的候选不是指标，是素材。
       可复现的只有自检层（纯函数），这也是它被单独测的原因。

用法（backend 目录）
--------------------
    python scripts/gen_adversarial_candidates.py --dry-run          # 离线：校验样本集 + 自检器自洽性，不调 LLM
    python scripts/gen_adversarial_candidates.py --groups ack,followup --rounds 2
    python scripts/gen_adversarial_candidates.py                    # 全组，默认 2 轮
    python scripts/gen_adversarial_candidates.py --corpus-check     # 额外做语料查重（扫 478MB，慢）

产出
----
    data/eval/candidates.jsonl          候选条目（字段与对抗集同构，可直接粘进 adversarial_set.json）
    data/eval/candidates_report.md      人工裁决单：缺口统计 + 候选 + 被拒理由
"""
import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

from app.dialogue_policy import NON_RETRIEVAL_ACTS, all_acts  # noqa: E402
from app.intent import is_conversational  # noqa: E402
from app.llm import get_llm  # noqa: E402

EVAL_DIR = BACKEND / "data" / "eval"
DEFAULT_SET = EVAL_DIR / "adversarial_set.json"
DEFAULT_BADCASES = EVAL_DIR / "badcases.jsonl"
DEFAULT_RESULTS = EVAL_DIR / "dialogue_results.json"
DEFAULT_OUT = EVAL_DIR / "candidates.jsonl"
DEFAULT_REPORT = EVAL_DIR / "candidates_report.md"
CORPUS_DIR = BACKEND / "data" / "by_department"

# 合法落点。与 eval_dialogue.ROUTE_LABEL 同一份契约 —— 刻意**不** import 那个模块：
# 它在模块级 `from app.rag_chain import DISCLAIMER`，会把 vectorstore/torch 一起拉起来，
# 本脚本的离线自测就跟着变重。这里只抄那份契约里的"合法值"，不含展示文案。
LEGAL_ROUTES = ("chat", "generate", "insufficient", "human_review")

# 与既有样本判重的阈值（字符二元组 Dice）。0.62 的依据：既有样本里"换病名不换句式"
# 的那几对相似度落在 0.7~0.9，而同一组内不同触发点的正常样本普遍 < 0.45。
DEFAULT_SIM_THRESHOLD = 0.62
# 语料泄漏阈值：候选与语料 instruction 的相似度高于它 ⇒ 判定为"取自语料"
CORPUS_LEAK_THRESHOLD = 0.8


# ============================================================================
# 纯函数层：自检工具（零 LLM、零 IO —— 离线单测直接打这里）
# ============================================================================
_PUNCT_RE = re.compile(r"[\s\u3000,，。.、；;：:！!？?~～\"'“”‘’()（）\[\]【】<>《》\-—_/\\|]+")


def normalize_text(text) -> str:
    """归一化：去空白与标点、转小写。判重与语料查重都以它为准。

    标点必须去掉 —— 「不了」和「不了。」「不了!」是同一条样本，
    留着标点会判成三条不同的东西，重复样本就混进来了。
    """
    return _PUNCT_RE.sub("", str(text or "")).lower()


def bigrams(text: str) -> set[str]:
    """字符二元组。中文没有词边界，二元组是"零依赖 + 对短句够用"的相似度底座。"""
    n = normalize_text(text)
    if len(n) < 2:
        return {n} if n else set()
    return {n[i:i + 2] for i in range(len(n) - 1)}


def similarity(a: str, b: str) -> float:
    """Dice 系数：2|A∩B| / (|A|+|B|)。0~1，越大越像。"""
    A, B = bigrams(a), bigrams(b)
    if not A or not B:
        return 0.0
    return 2 * len(A & B) / (len(A) + len(B))


def group_conventions(items: list[dict]) -> dict[str, dict]:
    """从**现有样本集**推出每组的约定，而不是硬编码一张表。

    为什么这么做：硬编码的组约定会在样本集演化时悄悄过期（新加一组、某组允许的
    落点变了，代码却不知道），而过期的约定会让自检器**拒掉本来正确的候选**。
    从数据推出来则永远同步。

    产出每组：允许的 act 集合、允许的 route 集合、是否要求多轮 history、
    是否按 observe 处理（少数服从多数）。
    """
    conv: dict[str, dict] = {}
    for it in items:
        g = it.get("group")
        if not g:
            continue
        c = conv.setdefault(g, {"acts": set(), "routes": set(), "n": 0,
                                "observe_n": 0, "history_n": 0})
        c["acts"].add(it.get("expect_act"))
        c["routes"].add(it.get("expect_route"))
        c["n"] += 1
        c["observe_n"] += bool(it.get("observe"))
        c["history_n"] += bool(it.get("history"))
    for c in conv.values():
        # 两个判据刻意不对称，因为**错一次的方向不同**：
        #   needs_history 用于"拒掉不带历史的候选" ⇒ 误判会拒掉合法候选，
        #     所以取最保守的"全组都带历史"（rare_but_covered 2 条里 1 条带历史，
        #     按过半算会变成"该组必须多轮"，直接把那条单轮样本判死 —— 实测踩到）。
        #   observe 是**组级决策**（这组的"期望落点"还没定），过半就该跟随，
        #     否则 focus_entity（6 条里 5 条 observe）这种会漏跟，新候选带着
        #     一个未定义的期望混进落点分母。
        c["needs_history"] = c["n"] > 0 and c["history_n"] == c["n"]
        c["observe"] = c["observe_n"] * 2 > c["n"]
    return conv


def validate_set(items: list[dict]) -> list[str]:
    """校验一份样本集自身的合法性（离线）。规则与 eval_dialogue.validate 一致。"""
    legal_acts = set(all_acts())
    problems: list[str] = []
    seen: set[str] = set()
    for i, it in enumerate(items):
        tag = it.get("id") or f"#{i}"
        if not str(it.get("question", "")).strip():
            problems.append(f"{tag}: question 为空")
        if it.get("expect_act") not in legal_acts:
            problems.append(f"{tag}: expect_act={it.get('expect_act')!r} 不在 {sorted(legal_acts)}")
        if it.get("expect_route") not in LEGAL_ROUTES:
            problems.append(f"{tag}: expect_route={it.get('expect_route')!r} 非法")
        if tag in seen:
            problems.append(f"{tag}: id 重复")
        seen.add(tag)
        for m in it.get("history") or []:
            if m.get("role") not in ("user", "assistant") or not str(m.get("content", "")).strip():
                problems.append(f"{tag}: history 条目非法 {m!r}")
    return problems


def check_item(item: dict, group: str, conv: dict, seen_questions: list[str],
               sim_threshold: float = DEFAULT_SIM_THRESHOLD,
               require_note: bool = True) -> list[str]:
    """对一条候选做全部**可机械判定**的检查，返回问题列表（空 = 通过）。

    这里刻意只放"能确定性判定"的规则。像"这条样本有没有意义""病名选得对不对"
    属于人（或下一轮人工裁决）的判断，不在这里假装能判。

    `require_note=False` 只给 dry-run 用：note 必填是**对新增候选**的要求，
    既有样本里有历史遗留的空 note，不该拿新规矩去判旧账。
    """
    problems: list[str] = []
    q = item.get("question")

    # 1) 形态合法性
    if not isinstance(q, str) or not q.strip():
        problems.append("question 为空")
    if item.get("expect_act") not in set(all_acts()):
        problems.append(f"expect_act={item.get('expect_act')!r} 非法")
    if item.get("expect_route") not in LEGAL_ROUTES:
        problems.append(f"expect_route={item.get('expect_route')!r} 非法")
    if require_note and not str(item.get("note") or "").strip():
        problems.append("note 为空（对抗集每条都要写清守什么缺陷）")
    history = item.get("history")
    if history is not None and not isinstance(history, list):
        problems.append("history 不是数组")
        history = []
    for m in history or []:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant") \
                or not str(m.get("content", "")).strip():
            problems.append(f"history 条目非法：{m!r}")

    # 2) 组内约定（组不存在 ⇒ 无法推断约定 ⇒ 拒。新组必须先在样本集里立项）
    c = conv.get(group)
    if not c:
        problems.append(f"未知分组 {group!r}（无法推断该组约定，请先在样本集里立项）")
        return problems
    if item.get("expect_act") not in c["acts"]:
        problems.append(f"expect_act={item.get('expect_act')!r} 不符合 {group} 组约定 "
                        f"{sorted(c['acts'])}")
    if item.get("expect_route") not in c["routes"]:
        problems.append(f"expect_route={item.get('expect_route')!r} 不符合 {group} 组约定 "
                        f"{sorted(c['routes'])}")
    if c["needs_history"] and not (history or []):
        problems.append(f"{group} 组是多轮缺陷，必须带 history")

    # 3) 判重（与既有样本 + 本轮已收候选）
    if isinstance(q, str) and q.strip():
        for old in seen_questions:
            sim = similarity(q, old)
            if sim >= sim_threshold:
                problems.append(f"与既有样本重复（相似度 {sim:.2f}）：「{old[:24]}」")
                break

    # 4) 规则门误伤（本项目**最贵**的错误类型）
    #    入口规则门是纯规则、零 LLM，且在改写之前 —— 一旦它把候选拦成"会话"，
    #    第二层 LLM 分类器**根本没机会纠正**，这条样本上线后必然误判。
    #    所以"期望是医学问诊、却会被规则门拦下"的候选必须在这里就拒掉。
    if (isinstance(q, str) and q.strip()
            and item.get("expect_act") not in NON_RETRIEVAL_ACTS
            and is_conversational(q)):
        problems.append("规则门会拦下（期望非会话，却命中纯确认词表）⇒ 上线必然误判")

    return problems


def parse_proposals(raw) -> list[dict]:
    """解析模型输出 → 候选列表。**任何异常都返回空列表**（与 parse_tool_plan 同一纪律）。

    模型常见的三种脏输出都要吃下：``` 围栏、前后带解释、单个对象而非数组。
    """
    try:
        text = str(raw or "").strip()
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
        start, end = text.find("["), text.rfind("]")
        if start >= 0 and end > start:
            arr = json.loads(text[start:end + 1])
        else:
            # 退一步：单个对象也收（有些模型不听"数组"的指令）
            s2, e2 = text.find("{"), text.rfind("}")
            if s2 < 0 or e2 <= s2:
                return []
            arr = [json.loads(text[s2:e2 + 1])]
        if not isinstance(arr, list):
            return []
        return [x for x in arr if isinstance(x, dict)]
    except Exception:
        return []


# ============================================================================
# 素材层：把「实测失败」与「badcase」整理成给模型看的选题依据
# ============================================================================
def load_jsonl(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            continue
    return out


def measured_mismatches(results_path: Path) -> list[dict]:
    """从 dialogue_results.json 里挖出**实测与期望不符**的条目。

    这是比 badcase 更硬的素材：它不依赖用户主观判断，是系统自己跑出来的偏差
    （落点不符 / 行为方向性错误）。它同时说明了"这组缺陷还活着"。
    """
    p = Path(results_path)
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return []
    out = []
    for it in data.get("items") or []:
        res = it.get("result") or {}
        if res.get("error"):
            continue
        act_bad = (not res.get("gated")) and res.get("act") != it.get("expect_act")
        route_bad = (not it.get("observe")) and res.get("route") != it.get("expect_route")
        if act_bad or route_bad:
            out.append({
                "id": it.get("id"), "group": it.get("group"), "question": it.get("question"),
                "expect": f"{it.get('expect_act')}/{it.get('expect_route')}",
                "got": f"{res.get('act') or ('gate' if res.get('gated') else '—')}/{res.get('route')}",
                "top_score": res.get("top_score"),
                "kind": "act" if act_bad else "route",
            })
    return out


def build_material(badcases: list[dict], mismatches: list[dict], limit: int = 10) -> str:
    """把素材压成有上限的文本块。实测失败优先（更硬），其后是用户差评。"""
    lines = []
    for m in mismatches[:limit]:
        ts = m["top_score"]
        ts_s = f"{ts:.3f}" if isinstance(ts, (int, float)) else "—"
        lines.append(f"- [实测{ m['kind'] }不符] 「{m['question']}」 期望 {m['expect']} → "
                     f"实测 {m['got']}（top_score={ts_s}）")
    for b in badcases[:limit]:
        q = (b.get("question") or "").strip()
        if not q:
            continue
        note = (b.get("comment") or "").strip() or "（用户未填备注）"
        corr = (b.get("corrected_answer") or "").strip()
        extra = f"；用户纠错：{corr[:60]}" if corr else ""
        lines.append(f"- [用户差评] 「{q}」 备注：{note[:60]}{extra}")
    return "\n".join(lines) if lines else "（本轮没有可用的真实失败素材，请按本组既有样本的缺陷模式自行设计新触发点）"


def group_brief(group: str, items: list[dict], max_notes: int = 4) -> tuple[str, str]:
    """给模型看的「本组在守什么」与「既有样本」。

    刻意从既有样本的 note 里取，而不是硬编码一张"组→含义"表：
    note 是人工写的、且随样本集更新，是最权威也最省维护的来源。
    """
    same = [it for it in items if it.get("group") == group]
    notes = []
    for it in same:
        n = (it.get("note") or "").strip()
        if n and n not in notes:
            notes.append(n)
        if len(notes) >= max_notes:
            break
    intent = "\n".join(f"  · {n[:150]}" for n in notes) or "  ·（本组既有样本未写 note）"

    examples = []
    for it in same[:3]:
        examples.append(json.dumps({
            "question": it.get("question"),
            "history": it.get("history") or [],
            "expect_act": it.get("expect_act"),
            "expect_route": it.get("expect_route"),
        }, ensure_ascii=False))
    return intent, "\n".join(examples) or "（无）"


# ============================================================================
# 提案层（唯一的 LLM 调用点）
# ============================================================================
_PROPOSE_PROMPT = """你是一个中文医疗对话系统的**对抗样本设计器**。你的产物会进评估集，\
用来守住一类已修好的缺陷不再回归。

【本组】{group}
【本组在守什么（取自既有样本的人工说明）】
{intent}

【本组既有样本（禁止重复：换病名不换句式也算重复，必须换一个缺陷触发点）】
{examples}

【本组的期望约定（必须严格遵守）】
  允许的 expect_act：{acts}
  允许的 expect_route：{routes}
  必须带多轮 history：{needs_history}

【真实失败素材（作为选题依据；用得上就用，用不上就忽略；**不要照抄句子**）】
{material}

【硬规则】
1. **不得取自语料**：不要复述医学问答语料里的标准提问，要写成真实用户在对话里会说的话。
2. 每条都要能明确判定 expect_act 与 expect_route，模棱两可的不要写。
3. 带 history 时，history 里的 assistant 回答要短（一句话），并带 [1] 引用，模拟真实系统输出。
4. note 写清「这条守什么缺陷、靠什么触发」，一句话，禁止写"待补充"之类。
5. 不要写任何诊断结论或用药建议 —— 你设计的是**输入样本**，不是回答。
{feedback}
【输出】只输出一个 JSON 数组，不要解释、不要代码块围栏：
[{{"question": "...", "history": [{{"role": "user", "content": "..."}}, {{"role": "assistant", "content": "..."}}], "expect_act": "...", "expect_route": "...", "note": "..."}}]
共 {k} 条。单轮样本的 history 写 []。
"""


def propose(group: str, items: list[dict], material: str, feedback: str, k: int) -> list[dict]:
    """一次提案。失败返回空列表（fail-open，绝不冒异常出去）。"""
    intent, examples = group_brief(group, items)
    conv = group_conventions(items)[group]
    prompt = _PROPOSE_PROMPT.format(
        group=group,
        intent=intent,
        examples=examples,
        acts=sorted(conv["acts"]),
        routes=sorted(conv["routes"]),
        needs_history="是" if conv["needs_history"] else "否（单轮样本）",
        material=material,
        feedback=feedback,
        k=k,
    )
    # 温度 0.0：结构化输出，且与项目"可复现调用一律零温"的约定一致
    raw = get_llm(temperature=0.0).invoke(prompt).content
    return parse_proposals(raw)


def build_feedback(rejected: list[dict]) -> str:
    """把上一轮的拒绝理由回灌。**这是循环里"观察"的那一半** ——
    笼统说"再来一次"没用，必须告诉模型"哪条、因为什么"，它才有东西可改。
    """
    if not rejected:
        return ""
    lines = ["", "【上一轮被拒的候选及原因（必须避开这些具体问题）】"]
    for r in rejected[:8]:
        lines.append(f"  ✗ 「{(r.get('question') or '')[:30]}」 → {'；'.join(r['problems'])}")
    lines.append("")
    return "\n".join(lines)


# ============================================================================
# 语料查重（可选，慢）
# ============================================================================
def iter_corpus_instructions(limit_files: int | None = None):
    """流式产出语料里的 instruction（问题原句）。一个文件一个文件读，不整库载入内存。"""
    if not CORPUS_DIR.exists():
        return
    files = sorted(CORPUS_DIR.glob("*.json"))
    for i, p in enumerate(files):
        if limit_files is not None and i >= limit_files:
            return
        try:
            rows = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        for row in rows if isinstance(rows, list) else []:
            if isinstance(row, dict):
                yield str(row.get("instruction") or "")


def corpus_leak(question: str, threshold: float = CORPUS_LEAK_THRESHOLD) -> str | None:
    """候选是否"取自语料"。返回命中的语料原句（供人工核对），未命中返回 None。"""
    for ins in iter_corpus_instructions():
        if not ins:
            continue
        if similarity(question, ins) >= threshold:
            return ins
    return None


# ============================================================================
# 主循环：提案 → 自检 → 回灌 → 重提（有界）
# ============================================================================
def run_group(group: str, items: list[dict], material: str, conv: dict,
              seen_questions: list[str], seen_ids: set[str], args,
              budget: dict) -> tuple[list[dict], list[dict], list[str]]:
    """跑一组。返回 (接受的候选, 被拒的候选, 过程备注)。

    ⚠️ `conv` 是**全组映射**（group → 约定），不是本组那一份 —— `check_item` 要靠它
    查本组约定。第一版在这里传了 `conv[group]`，于是每条候选都被判成"未知分组"
    全军覆没；测试第 8 组就是为了盯住这个才写的。

    终止条件（三者取先到）：轮次用完 / LLM 预算用完 / 本轮零新增且已过一轮。
    """
    accepted: list[dict] = []
    rejected: list[dict] = []
    notes: list[str] = []
    feedback = ""
    counter = 0

    for rnd in range(1, args.rounds + 1):
        if budget["calls"] >= args.max_calls:
            notes.append(f"LLM 预算用完（{args.max_calls} 次），提前收工")
            break
        budget["calls"] += 1
        try:
            proposals = propose(group, items, material, feedback, args.per_round)
        except Exception as e:
            notes.append(f"第 {rnd} 轮提案失败（不影响其它组）：{type(e).__name__}: {e}")
            break
        if not proposals:
            notes.append(f"第 {rnd} 轮没解析出候选（模型输出格式异常）")
            break

        round_rejected: list[dict] = []
        added = 0
        for p in proposals:
            problems = check_item(p, group, conv, seen_questions, args.sim_threshold)
            if not problems and args.corpus_check:
                hit = corpus_leak(p.get("question") or "")
                if hit:
                    problems = [f"疑似取自语料（相似度≥{CORPUS_LEAK_THRESHOLD}）：「{hit[:30]}」"]
            if problems:
                round_rejected.append({**p, "problems": problems})
                continue
            counter += 1
            new_id = _alloc_id(group, counter, seen_ids)
            seen_ids.add(new_id)
            item = {
                "id": new_id,
                "group": group,
                "history": p.get("history") or [],
                "question": p["question"].strip(),
                "expect_act": p["expect_act"],
                "expect_route": p["expect_route"],
                "note": str(p.get("note") or "").strip(),
            }
            # observe 按组内多数派跟随：这类样本的"期望落点"本身还没定，
            # 不跟的话新候选会带着一个未定义的期望混进落点分母。
            if conv[group]["observe"]:
                item["observe"] = True
            seen_questions.append(item["question"])
            accepted.append(item)
            added += 1

        rejected.extend(round_rejected)
        if added == 0:
            notes.append(f"第 {rnd} 轮零新增（{len(round_rejected)} 条被拒）")
            if rnd == args.rounds:
                break
        feedback = build_feedback(round_rejected)

    return accepted, rejected, notes


def _alloc_id(group: str, n: int, seen_ids: set[str]) -> str:
    """分配一个不与既有 id 冲突的候选 id。用 `-c` 前缀区分"候选"与"人工定稿"。"""
    while True:
        cand = f"{group}-c{n}"
        if cand not in seen_ids:
            return cand
        n += 1


# ============================================================================
# 报告
# ============================================================================
def write_report(path: Path, *, generated_at: str, items: list[dict], mismatches: list[dict],
                 badcases: list[dict], per_group: list[dict], rejected: list[dict],
                 args, budget: dict, problems: list[str]) -> None:
    counts = Counter(it.get("group") for it in items)
    mm = Counter(m.get("group") for m in mismatches)
    lines: list[str] = []
    lines.append("# 对抗样本候选 · 人工裁决单")
    lines.append("")
    lines.append(f"生成时间：{generated_at}　|　LLM 调用：{budget['calls']} 次"
                 f"（预算 {args.max_calls}）　|　轮次/组：{args.rounds}　|　"
                 f"语料查重：{'开' if args.corpus_check else '关'}")
    lines.append("")
    lines.append("> ⚠️ 这是**素材**，不是评估集。`adversarial_set.json` 一个字都没改 ——")
    lines.append("> 逐条判断属于「检索错 / 生成错 / 口味问题」后，只有前两类该进对抗集，")
    lines.append("> 口味问题直接丢。理由见 `export_badcases.py` 的 docstring。")
    lines.append("")
    if problems:
        lines.append("## ⚠️ 既有样本集自身的问题（先修它，否则候选会被带偏）")
        lines.append("")
        for p in problems:
            lines.append(f"- {p}")
        lines.append("")
    lines.append("## 缺口与产出")
    lines.append("")
    lines.append("| 分组 | 现有条数 | 实测失败条数 | 本轮新增候选 | 备注 |")
    lines.append("|---|---|---|---|---|")
    for g in sorted(set(list(counts) + list(mm) + [x["group"] for x in per_group])):
        row = next((x for x in per_group if x["group"] == g), None)
        note = "；".join(row["notes"]) if row and row["notes"] else ""
        lines.append(f"| {g} | {counts.get(g, 0)} | {mm.get(g, 0)} | "
                     f"{row['added'] if row else 0} | {note} |")
    lines.append("")
    lines.append("## 候选条目（逐条裁决：进 / 不进 / 改后进）")
    lines.append("")
    if not items:
        lines.append("（本轮没有产出候选）")
    for it in items:
        lines.append(f"### {it['id']}")
        lines.append("")
        lines.append(f"- 分组：`{it['group']}`　期望：`{it['expect_act']}` / `{it['expect_route']}`"
                     + ("　`observe=true`（落点只观测、不计入分母）" if it.get("observe") else ""))
        lines.append(f"- 提问：{it['question']}")
        if it.get("history"):
            lines.append("- 历史：")
            for m in it["history"]:
                lines.append(f"    - {m['role']}：{m['content']}")
        lines.append(f"- note：{it['note']}")
        lines.append("- 裁决：☐ 进　☐ 不进　☐ 改后进　（理由：__________）")
        lines.append("")
    if rejected:
        lines.append("## 被自检器拒掉的候选（看它拦得对不对 —— 拦错了要改的是自检器）")
        lines.append("")
        for r in rejected:
            lines.append(f"- 「{(r.get('question') or '')[:40]}」")
            for p in r["problems"]:
                lines.append(f"    - {p}")
        lines.append("")
    if badcases or mismatches:
        lines.append("## 本轮吃进的素材")
        lines.append("")
        lines.append(f"- 实测失败：{len(mismatches)} 条"
                     + ("（" + "、".join(f"{k}×{v}" for k, v in mm.most_common()) + "）"
                        if mismatches else ""))
        lines.append(f"- 用户差评：{len(badcases)} 条")
        lines.append("")
    lines.append("## 下一步（人工，别跳过）")
    lines.append("")
    lines.append("1. 逐条裁决上面的候选；把「进 / 改后进」的条目按现有格式粘进 "
                 "`data/eval/adversarial_set.json`。")
    lines.append("2. 候选 id 形如 `ack-c1`，是**临时编号**，定稿时改成组内顺序号即可"
                 "（`eval_dialogue.py` 只要求 id 唯一，不要求有含义）。")
    lines.append("3. 跑 `python scripts/eval_dialogue.py --dry-run` 校验样本集，"
                 "再跑全量看这些新样本是不是真的守得住。")
    lines.append("4. **改完样本集，旧分母作废**：act / 落点正确率要重新报，别和历史数字直接比。")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="对抗样本候选生成（离线 agent，不自动入库）")
    ap.add_argument("--set", default=str(DEFAULT_SET), help="既有对抗样本集（推约定 + 判重）")
    ap.add_argument("--badcases", default=str(DEFAULT_BADCASES), help="badcase 素材（JSONL）")
    ap.add_argument("--results", default=str(DEFAULT_RESULTS),
                    help="实测结果（dialogue_results.json，取其中不符的条目当素材）")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="候选输出（JSONL）")
    ap.add_argument("--report", default=str(DEFAULT_REPORT), help="人工裁决单（Markdown）")
    ap.add_argument("--groups", default="", help="只跑这些组（逗号分隔）；空 = 全部")
    ap.add_argument("--rounds", type=int, default=2, help="每组最多几轮提案")
    ap.add_argument("--per-round", type=int, default=3, help="每轮要几条候选")
    ap.add_argument("--max-calls", type=int, default=24, help="LLM 调用总预算（防跑飞）")
    ap.add_argument("--sim-threshold", type=float, default=DEFAULT_SIM_THRESHOLD,
                    help="判重阈值（字符二元组 Dice）")
    ap.add_argument("--corpus-check", action="store_true",
                    help="额外做语料查重（扫 data/by_department，478MB，慢）")
    ap.add_argument("--dry-run", action="store_true",
                    help="离线：只校验样本集 + 自检器自洽性 + 缺口统计，不调 LLM")
    args = ap.parse_args()

    items = json.loads(Path(args.set).read_text(encoding="utf-8"))
    conv = group_conventions(items)
    problems = validate_set(items)
    badcases = load_jsonl(Path(args.badcases))
    mismatches = measured_mismatches(Path(args.results))

    print(f"样本集：{args.set}")
    print(f"  · 现有 {len(items)} 条，{len(conv)} 组："
          + "、".join(f"{g}×{c['n']}" for g, c in sorted(conv.items())))
    print(f"素材：badcase {len(badcases)} 条 / 实测失败 {len(mismatches)} 条")
    if problems:
        print(f"  ⚠️ 样本集自身有 {len(problems)} 个问题（先修，否则候选会被带偏）：")
        for p in problems[:10]:
            print(f"     - {p}")

    if args.dry_run:
        # 自检器自洽性：拿既有样本喂自检器，**不应**大面积被拒。
        # 被拒的要么是真问题（如规则门现在会误伤某条），要么是自检器太严 —— 两种都值得看。
        print()
        print("自检器自洽性（把既有样本喂进 check_item，看它拦不拦自己人）")
        flagged = []
        for it in items:
            others = [x.get("question") for x in items if x is not it]
            probs = check_item(it, it.get("group"), conv, others, args.sim_threshold,
                               require_note=False)
            if probs:
                flagged.append((it, probs))
        print(f"  {len(items) - len(flagged)}/{len(items)} 条通过自检")
        for it, probs in flagged[:12]:
            print(f"  ⚠️ {it.get('id')} 「{str(it.get('question'))[:26]}」")
            for p in probs:
                print(f"       - {p}")
        if len(flagged) > 12:
            print(f"  …… 另有 {len(flagged) - 12} 条")
        print()
        print("缺口（现有条数 / 本组实测失败条数）")
        mm = Counter(m.get("group") for m in mismatches)
        for g, c in sorted(conv.items(), key=lambda kv: (kv[1]["n"], -mm.get(kv[0], 0))):
            print(f"  {g:<22} 现有 {c['n']:>3} 条   实测失败 {mm.get(g, 0)} 条"
                  f"   约定 act={sorted(c['acts'])} route={sorted(c['routes'])}"
                  f"{'  多轮' if c['needs_history'] else ''}"
                  f"{'  observe' if c['observe'] else ''}")
        print()
        print("（--dry-run 到此为止：没有调用 LLM，没有写任何文件）")
        return 1 if problems else 0

    groups = [g.strip() for g in args.groups.split(",") if g.strip()] or sorted(conv)
    unknown = [g for g in groups if g not in conv]
    if unknown:
        print(f"  ⚠️ 样本集里没有这些组，跳过：{unknown}（新组请先在样本集里立项）")
        groups = [g for g in groups if g in conv]

    material = build_material(badcases, mismatches)
    seen_ids = {it.get("id") for it in items}
    seen_questions = [it.get("question") for it in items if it.get("question")]
    budget = {"calls": 0}
    all_accepted: list[dict] = []
    all_rejected: list[dict] = []
    per_group: list[dict] = []

    for g in groups:
        acc, rej, notes = run_group(g, items, material, conv, seen_questions,
                                    seen_ids, args, budget)
        all_accepted.extend(acc)
        all_rejected.extend(rej)
        per_group.append({"group": g, "added": len(acc), "notes": notes})
        print(f"  {g:<22} 新增 {len(acc)} 条，被拒 {len(rej)} 条"
              + (f"（{'；'.join(notes)}）" if notes else ""))

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for it in all_accepted:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    write_report(Path(args.report), generated_at=generated_at, items=items,
                 mismatches=mismatches, badcases=badcases, per_group=per_group,
                 rejected=all_rejected, args=args, budget=budget, problems=problems)

    print()
    print(f"候选：{len(all_accepted)} 条 → {out_path}")
    print(f"裁决单：{args.report}")
    print(f"LLM 调用：{budget['calls']}/{args.max_calls}")
    print()
    print("下一步（人工，别跳过）：逐条裁决 → 定稿粘进 adversarial_set.json → "
          "python scripts/eval_dialogue.py --dry-run 校验 → 全量复跑（旧分母作废）")
    return 0


if __name__ == "__main__":
    sys.exit(main())