"""会话历史的预算、可追溯摘录与原文回查。"""

import re

from .intent import is_conversational

_TOKEN_PARTS = re.compile(r"[A-Za-z0-9]+|[^\s]")
_SENTENCES = re.compile(r"[^。！？\n]+[。！？]?")
_FACT_TYPES = {
    "更正": re.compile(r"更正|说错|其实|改成"),
    "否定": re.compile(r"否认|没有|未出现|无(?:发热|疼痛|不适)"),
    "过敏": re.compile(r"过敏"),
    "用药": re.compile(r"用药|服用|停药|剂量"),
    "时间或数值": re.compile(r"\d|昨天|今天|上周|个月"),
}
_RECALL = re.compile(r"刚才|之前|先前|前面|上次|最早|第一次|第[一二三四五六七八九十\d]+轮|我说过|你说过|说错|更正|纠正")
_SEARCH_TERMS = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]{2,}")
_REFERENCE_WORDS = re.compile(r"刚才|之前|先前|前面|上次|最早|第一次|我说过|你说过|说错|更正|纠正|是什么|是多少|说的|记得")


def estimate_tokens(text: str) -> int:
    """离线近似计数。中文逐字计，ASCII 字母数字按每三字符估算。"""
    return sum(
        (len(part) + 2) // 3 if part.isascii() else 2 if ord(part) > 0xFFFF else 1
        for part in _TOKEN_PARTS.findall(text)
    )


def render_message(message: dict) -> str:
    role = "用户" if message.get("source_role", message["role"]) == "user" else "助手"
    label = {"summary": "早期摘录", "recall": "历史原文"}.get(message["role"])
    if label:
        kind = f"，{message['kind']}" if message.get("kind") else ""
        return f"（{label} #{message['id']}，{role}{kind}）{message['content']}"
    return f"{role}: {message['content']}"


def _message_cost(message: dict) -> int:
    return estimate_tokens(render_message(message)) + 1


def _fit_message(message: dict, budget: int) -> dict | None:
    if _message_cost(message) <= budget:
        return message
    body = message["content"]
    # 太长的单条消息仍保留一个带标记的连续片段。
    low, high = 0, min(len(body), budget * 6)
    while low < high:
        mid = (low + high + 1) // 2
        if _message_cost({**message, "content": body[:mid] + "…（截断）"}) <= budget:
            low = mid
        else:
            high = mid - 1
    return {**message, "content": body[:low] + "…（截断）"} if low else None


def _recent_window(history: list[dict], budget: int) -> tuple[int, list[dict]]:
    starts = [i for i, msg in enumerate(history) if msg["role"] == "user"]
    if history and (not starts or starts[0] != 0):
        starts.insert(0, 0)
    end = len(history)
    for start in reversed(starts):
        turn = history[start:end]
        cost = sum(map(_message_cost, turn))
        if cost <= budget:
            budget -= cost
            end = start
        elif end == len(history):
            # 单轮本身超预算时，优先保留用户原话，再用余额保留回复。
            recent = []
            for message in turn:
                if fitted := _fit_message(message, budget):
                    recent.append(fitted)
                    budget -= _message_cost(fitted)
            return start, recent
        else:
            break
    return end, history[end:]


def _fit_archive(messages: list[dict], budget: int) -> list[dict]:
    kept = []
    for message in messages:
        cost = _message_cost(message)
        if cost <= budget:
            kept.append(message)
            budget -= cost
    return sorted(kept, key=lambda item: item["id"])


def _summarize(older: list[dict], previous: list[dict], cursor: int, budget: int) -> list[dict]:
    candidates = [item for item in previous if item["id"] <= cursor]
    for message in older:
        if message["id"] <= cursor or message["role"] != "user":
            continue
        for sentence in _SENTENCES.findall(message["content"]):
            sentence = sentence.strip()
            if sentence and not is_conversational(sentence):
                candidates.append({
                    "id": message["id"], "role": "summary",
                    "source_role": "user", "content": sentence,
                    "kind": next((kind for kind, pattern in _FACT_TYPES.items()
                                  if pattern.search(sentence)), "用户自述"),
                })
    # 保留完整的原话片段，优先留下含时间、数字、否定或更正的句子。
    candidates.sort(key=lambda item: (item["kind"] != "用户自述", item["id"]), reverse=True)
    unique = {}
    for item in candidates:
        unique.setdefault(item["content"], item)
    return _fit_archive(list(unique.values()), budget)


def _search_terms(text: str) -> set[str]:
    terms = set()
    for word in _SEARCH_TERMS.findall(text.lower()):
        if word.isascii():
            terms.add(word)
        else:
            terms.update(word[i:i + 2] for i in range(len(word) - 1))
    return terms


def _recall(older: list[dict], question: str, summary: list[dict], budget: int) -> list[dict]:
    if not older or not _RECALL.search(question):
        return []
    terms = _search_terms(_REFERENCE_WORDS.sub(" ", question))
    source_ids = {item["id"] for item in summary}
    focus_assistant = "你说" in question
    earliest = "第一次" in question or "最早" in question
    ranked = sorted(
        older,
        key=lambda msg: (
            len(terms & _search_terms(msg["content"])),
            msg["role"] == ("assistant" if focus_assistant else "user"),
            msg["id"] in source_ids if not earliest else False,
            -msg["id"] if earliest else msg["id"],
        ),
        reverse=True,
    )
    recalled = []
    for message in ranked[:2]:
        entry = {**message, "role": "recall", "source_role": message["role"]}
        share = budget // min(2, len(ranked))
        if _message_cost(entry) > share and terms:
            # 长原文优先回查匹配问题的句子，避免只读到长回复的开头。
            sentences = _SENTENCES.findall(message["content"])
            best = max(sentences, key=lambda sentence: len(terms & _search_terms(sentence)), default="")
            if best and terms & _search_terms(best):
                entry["content"] = "（原文节选）" + best
        if fitted := _fit_message(entry, share):
            recalled.append(fitted)
    return sorted(recalled, key=lambda item: item["id"])


def prepare_history(
    history: list[dict], question: str, previous: list[dict], cursor: int,
    *, recent_budget: int, archive_budget: int,
) -> tuple[list[dict], list[dict], int]:
    """生成本轮历史，并返回可持久化的摘要及其最新处理到的消息 ID。"""
    boundary, recent = _recent_window(history, recent_budget)
    if not archive_budget:
        return _mark_budgeted(recent), previous, cursor
    older = history[:boundary]
    latest = older[-1]["id"] if older else 0
    visible_ids = {item["id"] for item in older}
    summary = _summarize(older, previous, cursor, archive_budget) if latest > cursor else previous
    visible_summary = [item for item in summary if item["id"] in visible_ids]
    recalled = _recall(older, question, visible_summary, archive_budget // 2)
    recalled_ids = {item["id"] for item in recalled}
    remaining = archive_budget - sum(map(_message_cost, recalled))
    excerpts = _fit_archive(
        list(reversed([item for item in visible_summary if item["id"] not in recalled_ids])),
        remaining,
    )
    archive = sorted(excerpts + recalled, key=lambda item: item["id"])
    return _mark_budgeted(archive + recent), summary, max(cursor, latest)


def _mark_budgeted(messages: list[dict]) -> list[dict]:
    if messages:
        return [{**messages[0], "budgeted": True}, *messages[1:]]
    return []
