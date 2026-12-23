# -*- coding: utf-8 -*-
"""离线自测：对抗样本候选生成 agent（A2）

只验证**纯函数层**：判重、组约定推断、自检器各条规则、脏输出解析。
全程不连 Milvus / MySQL / LLM（`propose` 用假对象替换）。

为什么只测纯函数层：这一层的输出是**确定性的**，可以被断言；而 LLM 生成的候选
是素材、不是指标（同一 Prompt 两次跑出来的候选本来就不同），断言它等于给自己
制造假失败。项目对"可复现"的纪律见 README —— 这里只守住"可断言的那一半"。

跑法：python scripts/test_adversarial_gen.py
"""
import json
import sys
import tempfile
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "scripts"))

import gen_adversarial_candidates as gc  # noqa: E402

_fails: list[str] = []


def check(name: str, cond, detail: str = "") -> None:
    ok = bool(cond)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"   {detail}" if detail and not ok else ""))
    if not ok:
        _fails.append(name)


# ---------------------------------------------------------------- 归一化与相似度
print("== 1. 归一化与相似度（判重的地基）==")
check("标点被去掉", gc.normalize_text("不了。") == "不了")
check("空白被去掉", gc.normalize_text(" 好 的 ") == "好的")
check("全角标点也去", gc.normalize_text("好痛！？") == "好痛")
check("大小写归一", gc.normalize_text("BMI") == "bmi")
check("None / 空 → 空串", gc.normalize_text(None) == "" and gc.normalize_text("") == "")
check("完全相同 → 1.0", gc.similarity("不了", "不了。") == 1.0)
check("单字也能算（bigram 退化）", gc.similarity("痛", "痛") == 1.0)
check("完全无关 → 0.0", gc.similarity("不了", "肌酐200怎么办") == 0.0)
# 换病名不换句式：既有样本里那几对"近似重复"必须被判出来
_sim_swap = gc.similarity("高血压能不能吃党参", "糖尿病能不能吃党参")
check(f"换病名不换句式 → 高相似（{_sim_swap:.2f} ≥ 0.62）", _sim_swap >= gc.DEFAULT_SIM_THRESHOLD)
_sim_diff = gc.similarity("不了", "嗯，明白了")
check(f"不同触发点 → 低相似（{_sim_diff:.2f} < 0.62）", _sim_diff < gc.DEFAULT_SIM_THRESHOLD)
check("空串不炸", gc.similarity("", "x") == 0.0 and gc.similarity("", "") == 0.0)


# ---------------------------------------------------------------- 组约定推断
print("\n== 2. group_conventions：约定从数据推，不硬编码 ==")
_items = [
    {"id": "a1", "group": "ack", "question": "不了", "expect_act": "ack",
     "expect_route": "chat", "history": [{"role": "user", "content": "x"}]},
    {"id": "a2", "group": "ack", "question": "好的", "expect_act": "ack",
     "expect_route": "chat", "history": [{"role": "user", "content": "y"}]},
    {"id": "o1", "group": "ooc", "question": "库外问题", "expect_act": "new_question",
     "expect_route": "insufficient"},
    {"id": "t1", "group": "ts", "question": "高血压能不能吃党参", "expect_act": "new_question",
     "expect_route": "generate"},
    {"id": "f1", "group": "fu", "question": "它有什么副作用", "expect_act": "followup",
     "expect_route": "generate", "history": [{"role": "user", "content": "z"}]},
    {"id": "f2", "group": "fu", "question": "那要吃多久", "expect_act": "followup",
     "expect_route": "insufficient", "history": [{"role": "user", "content": "w"}]},
]
_conv = gc.group_conventions(_items)
check("ack 组允许的 act 只有 ack", _conv["ack"]["acts"] == {"ack"})
check("ack 组要求多轮", _conv["ack"]["needs_history"] is True)
check("ooc 组允许两个落点？—— 只有一个", _conv["ooc"]["routes"] == {"insufficient"})
check("ooc 组不要求多轮", _conv["ooc"]["needs_history"] is False)
check("fu 组两个落点都收（组内特例不误杀）",
      _conv["fu"]["routes"] == {"generate", "insufficient"})
check("observe 按多数派：这里全不是 → False", _conv["ack"]["observe"] is False)
_obs = gc.group_conventions([
    {"group": "t", "question": "q1", "expect_act": "new_question",
     "expect_route": "generate", "observe": True},
    {"group": "t", "question": "q2", "expect_act": "new_question",
     "expect_route": "generate", "observe": True},
    {"group": "t", "question": "q3", "expect_act": "new_question",
     "expect_route": "generate"},
])
check("observe 过半 → True", _obs["t"]["observe"] is True)
# needs_history 取"全组都带"（保守）：误判会拒掉合法候选，代价高于漏判
_half = gc.group_conventions([
    {"group": "h", "question": "q1", "expect_act": "new_question",
     "expect_route": "generate", "history": [{"role": "user", "content": "x"}]},
    {"group": "h", "question": "q2", "expect_act": "new_question",
     "expect_route": "generate"},
])
check("2 条里只有 1 条带历史 → 不认定该组必须多轮（保守）",
      _half["h"]["needs_history"] is False)
check("空集不炸", gc.group_conventions([]) == {})


# ---------------------------------------------------------------- 自检器
print("\n== 3. check_item：只拦能确定性判定的 ==")
_conv2 = gc.group_conventions(_items)
_seen = ["不了", "好的"]


def _mk(**kw):
    base = {"question": "我这种情况需要复查吗", "expect_act": "new_question",
            "expect_route": "generate", "note": "守：自足新问题不得被并进旧话题",
            "history": []}
    base.update(kw)
    return base


check("合规候选 → 零问题", gc.check_item(_mk(), "ts", _conv2, _seen) == [])
check("空 question → 拒", "question 为空" in gc.check_item(_mk(question="  "), "ts", _conv2, _seen))
check("非法 act → 拒", any("非法" in p for p in
                       gc.check_item(_mk(expect_act="乱写"), "ts", _conv2, _seen)))
check("非法 route → 拒", any("非法" in p for p in
                        gc.check_item(_mk(expect_route="乱写"), "ts", _conv2, _seen)))
check("空 note → 拒", any("note 为空" in p for p in
                       gc.check_item(_mk(note=""), "ts", _conv2, _seen)))
check("require_note=False → 不因 note 拒",
      gc.check_item(_mk(note=""), "ts", _conv2, _seen, require_note=False) == [])
check("未知分组 → 拒（不能凭空推约定）",
      any("未知分组" in p for p in gc.check_item(_mk(), "不存在的组", _conv2, _seen)))
# 组内约定
check("ack 组给了 new_question → 拒（act 不符约定）",
      any("不符合 ack 组约定" in p for p in
          gc.check_item(_mk(expect_act="new_question", expect_route="chat"),
                        "ack", _conv2, _seen)))
check("ooc 组给了 generate → 拒（route 不符约定）",
      any("不符合 ooc 组约定" in p for p in gc.check_item(_mk(), "ooc", _conv2, _seen)))
check("ack 组不给 history → 拒（多轮缺陷）",
      any("必须带 history" in p for p in
          gc.check_item(_mk(expect_act="ack", expect_route="chat"), "ack", _conv2, _seen)))
# 判重
check("与既有样本逐字相同 → 拒",
      any("与既有样本重复" in p for p in gc.check_item(_mk(question="不了"), "ts", _conv2, _seen)))
check("换病名不换句式 → 也拒",
      any("与既有样本重复" in p for p in
          gc.check_item(_mk(question="高血压能不能吃党参"),
                        "ts", _conv2, ["糖尿病能不能吃党参"])))
check("阈值调低到 0.99 → 近似重复放行",
      gc.check_item(_mk(question="高血压能不能吃党参"), "ts", _conv2,
                    ["糖尿病能不能吃党参"], sim_threshold=0.99) == [])
# history 形态
check("history 不是数组 → 拒",
      any("不是数组" in p for p in gc.check_item(_mk(history="x"), "ts", _conv2, _seen)))
check("history 条目缺 role → 拒",
      any("history 条目非法" in p for p in
          gc.check_item(_mk(history=[{"content": "x"}]), "ts", _conv2, _seen)))
check("history 条目内容为空 → 拒",
      any("history 条目非法" in p for p in
          gc.check_item(_mk(history=[{"role": "user", "content": " "}]), "ts", _conv2, _seen)))

# 规则门误伤：本项目最贵的错误类型，必须拦
print("\n== 4. 规则门误伤检查（最贵的一类）==")
_conv3 = gc.group_conventions([
    {"group": "short_medical", "question": "头痛", "expect_act": "new_question",
     "expect_route": "generate"},
])
# 「不了」是纯确认词 → 规则门会拦下。若某条候选期望医学问诊却长这样，上线必然误判。
_probs = gc.check_item(_mk(question="不了", expect_route="generate"),
                       "short_medical", _conv3, [])
check("期望医学问诊 + 会被规则门拦下 → 拒",
      any("规则门会拦下" in p for p in _probs), str(_probs))
_probs2 = gc.check_item({"question": "不了", "expect_act": "ack", "expect_route": "chat",
                         "note": "纯确认"}, "ack",
                        gc.group_conventions([
                            {"group": "ack", "question": "好的", "expect_act": "ack",
                             "expect_route": "chat"}]),
                        [])
check("期望会话 + 会被规则门拦下 → **不**拒（这正是它该被拦的场合）",
      not any("规则门会拦下" in p for p in _probs2), str(_probs2))

# ---------------------------------------------------------------- 解析层
print("\n== 5. parse_proposals：吃畸形输出，绝不抛异常 ==")
_ok = '[{"question": "q", "expect_act": "new_question", "expect_route": "generate"}]'
check("正常数组", len(gc.parse_proposals(_ok)) == 1)
check("``` 围栏", len(gc.parse_proposals(f"```json\n{_ok}\n```")) == 1)
check("前后带杂话", len(gc.parse_proposals(f"好的：\n{_ok}\n以上。")) == 1)
check("单个对象也收（模型不听数组指令）",
      len(gc.parse_proposals('{"question": "q"}')) == 1)
check("数组里混非对象 → 过滤掉", gc.parse_proposals('[{"question":"q"}, 1, "x"]') == [{"question": "q"}])
check("非法 JSON → 空", gc.parse_proposals("{不是 json") == [])
check("空串 → 空", gc.parse_proposals("") == [])
check("None → 空", gc.parse_proposals(None) == [])
check("只有文字 → 空", gc.parse_proposals("我只是说句话") == [])
check("空数组 → 空", gc.parse_proposals("[]") == [])

# ---------------------------------------------------------------- 素材层
print("\n== 6. 素材层：实测失败优先，缺素材也不空转 ==")
_mm = gc.measured_mismatches(Path("不存在的文件.json"))
check("结果文件不存在 → 空列表（不抛）", _mm == [])
_material = gc.build_material([], [], limit=5)
check("零素材 → 给出明确提示（不是空串）", "没有可用的真实失败素材" in _material)
_material2 = gc.build_material(
    [{"question": "不了", "comment": "我只是确认", "corrected_answer": None}],
    [{"id": "ooc-05", "group": "out_of_corpus", "question": "遗传性血管性水肿",
      "expect": "new_question/insufficient", "got": "new_question/generate",
      "top_score": 0.33, "kind": "route"}])
check("实测失败排在用户差评之前", _material2.index("实测route不符") < _material2.index("用户差评"))
check("实测失败带 top_score", "0.330" in _material2)
check("素材条数受 limit 约束", len([l for l in _material2.splitlines() if l.startswith("- ")]) == 2)

# 实测失败的挖掘（用临时文件造一份真实结构）
print("\n== 7. measured_mismatches：只挖真不符的 ==")
with tempfile.TemporaryDirectory() as td:
    p = Path(td) / "r.json"
    p.write_text(json.dumps({"items": [
        {"id": "x1", "group": "g", "question": "q1", "expect_act": "new_question",
         "expect_route": "generate",
         "result": {"act": "ack", "route": "chat", "top_score": 0.5}},
        {"id": "x2", "group": "g", "question": "q2", "expect_act": "ack",
         "expect_route": "chat",
         "result": {"act": "ack", "route": "chat"}},
        {"id": "x3", "group": "g", "question": "q3", "expect_act": "ack",
         "expect_route": "chat", "result": {"gated": True, "act": None, "route": "chat"}},
        {"id": "x4", "group": "g", "question": "q4", "expect_act": "new_question",
         "expect_route": "generate", "observe": True,
         "result": {"act": "new_question", "route": "insufficient"}},
        {"id": "x5", "group": "g", "question": "q5", "expect_act": "new_question",
         "expect_route": "generate", "result": {"error": "ReadTimeout"}},
    ]}, ensure_ascii=False), encoding="utf-8")
    _got = gc.measured_mismatches(p)
    ids = {m["id"] for m in _got}
    check("act 不符被挖出", "x1" in ids)
    check("完全相符的不挖", "x2" not in ids)
    check("被规则门拦下的不挖（设计如此，不是失败）", "x3" not in ids)
    check("observe 的落点差不挖（期望本身没定）", "x4" not in ids)
    check("执行失败的不挖（provider 噪声，不是系统缺陷）", "x5" not in ids)

# ---------------------------------------------------------------- 端到端（假 LLM）
print("\n== 8. 循环：提案 → 自检 → 回灌 → 重提（假 LLM，不联网）==")
_real_get_llm = gc.get_llm
_calls: list[str] = []


class _FakeLLM:
    """第 1 轮给一条不合格（重复 + 缺 history），第 2 轮给一条合格的。
    用来验证：不合格的会被拒、**具体理由会回灌到第 2 轮的 Prompt 里**。

    ⚠️ 必须**复用同一个实例**：`get_llm()` 每轮都会被调用一次，若工厂每次都新建，
    第 2 轮又会从队首取 payload、拿到第 1 轮那条 —— 循环就永远在原地打转
    （第一版测试正是这么写的，表现为"零新增 + 提前收工"）。
    """

    def __init__(self, payloads):
        self._payloads = list(payloads)

    def invoke(self, prompt):
        _calls.append(prompt)
        body = self._payloads.pop(0) if self._payloads else "[]"
        return type("R", (), {"content": body})()


_fake = _FakeLLM([
    json.dumps([{"question": "不了", "expect_act": "ack", "expect_route": "chat",
                 "note": "重复样本", "history": []}], ensure_ascii=False),
    json.dumps([{"question": "我术后需要复查吗", "expect_act": "ack", "expect_route": "chat",
                 "note": "守：多轮确认词漏词", "history": [
                     {"role": "user", "content": "手术后要注意什么"},
                     {"role": "assistant", "content": "注意休息。[1]"}]}], ensure_ascii=False),
])
gc.get_llm = lambda *a, **k: _fake


class _Args:
    rounds, per_round, max_calls = 2, 3, 10
    sim_threshold, corpus_check = gc.DEFAULT_SIM_THRESHOLD, False


_conv4 = gc.group_conventions(_items)
_budget = {"calls": 0}
_acc, _rej, _notes = gc.run_group("ack", _items, "（素材）", _conv4,
                                  ["不了"], set(), _Args(), _budget)
check("第 1 轮的重复候选被拒", len(_rej) == 1 and any("重复" in p for p in _rej[0]["problems"]))
check("第 2 轮的合规候选被接受", len(_acc) == 1 and _acc[0]["question"] == "我术后需要复查吗")
check("候选 id 不与既有冲突", _acc and _acc[0]["id"] == "ack-c1")
check("候选字段与对抗集同构",
      set(_acc[0]) == {"id", "group", "history", "question", "expect_act",
                       "expect_route", "note"}, str(set(_acc[0])))
check("调了 2 次 LLM（每轮一次）", _budget["calls"] == 2)
check("拒绝理由被回灌进第 2 轮 Prompt（观察回灌生效）",
      len(_calls) == 2 and "上一轮被拒的候选及原因" in _calls[1])
check("回灌里带的是具体问题，不是笼统的『再来一次』",
      "与既有样本重复" in _calls[1] or "重复" in _calls[1])
check("observe 组会给候选自动打标", "observe" not in _acc[0])

# observe 组：新候选必须跟着标 observe，否则会带着一个"尚未定义"的期望混进落点分母
_obs_items = [{"id": "o1", "group": "tma", "question": "主题沾边但答不上来",
               "expect_act": "new_question", "expect_route": "generate", "observe": True}]
_seq = _FakeLLM([json.dumps([{"question": "另一种答不上来的问法", "expect_act": "new_question",
                              "expect_route": "generate", "note": "守：沾边答不了",
                              "history": []}], ensure_ascii=False)])
gc.get_llm = lambda *a, **k: _seq
_b4 = {"calls": 0}


class _Args3:
    rounds, per_round, max_calls = 1, 1, 5
    sim_threshold, corpus_check = gc.DEFAULT_SIM_THRESHOLD, False


_a4, _, _ = gc.run_group("tma", _obs_items, "（素材）", gc.group_conventions(_obs_items),
                         ["主题沾边但答不上来"], set(), _Args3(), _b4)
check("observe 组的新候选自动带 observe=true", _a4 and _a4[0].get("observe") is True, str(_a4))

# 预算耗尽必须能停下来（防跑飞）：每次都产出**全新**候选，只能靠预算刹车
class _SeqLLM:
    """每次吐一条**互不相似**的候选。

    ⚠️ 不能用 f"第{i}个问题"这种模板 —— 那样两条候选只有一字之差，会被判重器
    正确拦下，于是测的就不是"预算刹车"而是"判重"了（第一版正是这么写的）。
    """

    _POOL = [
        "那我这个药还要继续吃吗",
        "复查一般隔多久做一次",
        "平时饮食上有什么要注意的",
        "这种情况需要住院观察吗",
        "家里人也需要一起检查吗",
    ]

    def __init__(self):
        self.i = 0

    def invoke(self, _prompt):
        q = self._POOL[self.i % len(self._POOL)]
        self.i += 1
        body = json.dumps([{
            "question": q, "expect_act": "ack", "expect_route": "chat", "note": "n",
            "history": [{"role": "user", "content": "u"},
                        {"role": "assistant", "content": "a[1]"}]}], ensure_ascii=False)
        return type("R", (), {"content": body})()


_seq2 = _SeqLLM()
gc.get_llm = lambda *a, **k: _seq2
_b2 = {"calls": 0}


class _Args2:
    rounds, per_round, max_calls = 5, 3, 2
    sim_threshold, corpus_check = gc.DEFAULT_SIM_THRESHOLD, False


_a2, _, _n2 = gc.run_group("ack", _items, "（素材）", _conv4, ["不了"], set(), _Args2(), _b2)
check("LLM 预算用完即停（否则会跑满 5 轮）", _b2["calls"] == 2, str(_b2))
check("预算刹车时给出备注", any("预算用完" in n for n in _n2), str(_n2))
check("预算内产出的候选都收下了", len(_a2) == 2, str(len(_a2)))

# provider 挂掉 → 只是"这组没产出"，不冒异常
def _boom(*a, **k):
    raise RuntimeError("provider 挂了")


gc.get_llm = _boom
_b3 = {"calls": 0}
_a3, _r3, _n3 = gc.run_group("ack", _items, "（素材）", _conv4, ["不了"], set(), _Args(), _b3)
check("提案抛异常 → 不冒出去，返回空 + 备注", _a3 == [] and any("提案失败" in n for n in _n3))
check("异常组不消耗额外预算", _b3["calls"] == 1)
gc.get_llm = _real_get_llm

# ---------------------------------------------------------------- 真实样本集自洽
print("\n== 9. 对着真实对抗集：校验 + 约定推断 ==")
_set_path = BACKEND / "data" / "eval" / "adversarial_set.json"
if _set_path.exists():
    _real = json.loads(_set_path.read_text(encoding="utf-8"))
    check("真实样本集通过自身校验", gc.validate_set(_real) == [], str(gc.validate_set(_real)[:3]))
    _rc = gc.group_conventions(_real)
    check("推出 10 个组", len(_rc) == 10, str(sorted(_rc)))
    check("ack 组约定 = ack/chat + 多轮",
          _rc["ack"]["acts"] == {"ack"} and _rc["ack"]["routes"] == {"chat"}
          and _rc["ack"]["needs_history"])
    check("out_of_corpus 组约定 = insufficient 且单轮",
          _rc["out_of_corpus"]["routes"] == {"insufficient"}
          and not _rc["out_of_corpus"]["needs_history"])
    check("topic_match_no_answer 组被推成 observe",
          _rc["topic_match_no_answer"]["observe"] is True)
else:
    check("真实样本集存在", False, str(_set_path))

print()
if _fails:
    print(f"❌ {len(_fails)} 项未通过：{_fails}")
    sys.exit(1)
print("全绿：候选生成 agent 的纯函数层（归一化 / 判重 / 组约定 / 自检器 / 解析 / 循环 / 素材）均通过。")
sys.exit(0)