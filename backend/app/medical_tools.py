"""确定性医学计算工具（T62-⑤ 工具节点）

为什么需要它
    医学里有一批量是**有确定公式**的 —— eGFR、BMI、按体重给药剂量。这类问题：
      · 让模型"心算"经常算错（指数项、单位换算尤其容易翻车）；
      · 去检索也检索不出"你这个具体数值对应的答案"（语料里不会有 42.6 这个数）。
    正解是**算**。这正是 Agentic RAG 里"工具节点"的用武之地：
    确定性的事交给代码，不确定性的事才交给生成。

设计纪律（与项目其它开关一致）
    1. 工具本体是**纯函数**：零 LLM、零 IO、可离线单测。这是它与"再调一次模型"
       的本质区别，也是它值得被信任的理由。
    2. **调哪个工具、参数是多少，由一次 LLM 结构化输出决定**（自然语言表述太散，
       正则抽不稳）；但这次调用只回答"要不要算、算什么、参数是多少"。
    3. **解析失败 / 参数缺失 ⇒ 不调任何工具**（fail-open）。工具层绝不能变成新的
       故障点 —— 宁可少算一次，不可拦下一轮正常问答。
    4. 结果永远带**免责声明**，且只作参考，不替代医生判断。
    5. 开关 `TOOL_NODE_ENABLED` 默认关（打开后每轮 +1 次 LLM 调用）。

⚠️ 单位约定
    肌酐入参统一走 `creatinine_to_mg_dl()` 归一，**函数内部一律 mg/dL**。
    μmol/L → mg/dL 用 88.4，这是国内化验单最常见的单位，漏换算会让 eGFR 差 ~10 倍。
"""
from __future__ import annotations

import json
import re

from .llm import get_aux_llm

# 免责声明：所有工具结果都要带上，措辞与 no-evidence 路径保持一致。
DISCLAIMER = "以上为按标准公式的换算结果，仅供参考，不能替代医生的诊断与处方。"

_UMOL_PER_MGDL = 88.4


# --------------------------------------------------------------------------
# 纯计算层（无 LLM、无 IO —— 单测直接打这里）
# --------------------------------------------------------------------------

def creatinine_to_mg_dl(value: float, unit: str = "mg/dL") -> float:
    """把肌酐归一为 mg/dL。支持 mg/dL 与 μmol/L（含 umol/L、μmol/l、微摩尔/升等写法）。"""
    u = (unit or "").strip().lower().replace("μ", "u").replace("µ", "u")
    if u in ("umol/l", "umol", "μmol/l", "微摩尔/升", "微摩尔"):
        return value / _UMOL_PER_MGDL
    return value


def _norm_sex(sex: str) -> str:
    s = (sex or "").strip().lower()
    if s in ("male", "m", "男", "男性"):
        return "male"
    if s in ("female", "f", "女", "女性"):
        return "female"
    return ""


def ckd_stage(egfr: float) -> str:
    """KDIGO 的 GFR 分期（G1~G5）。"""
    if egfr >= 90:
        return "G1（肾功能正常或偏高）"
    if egfr >= 60:
        return "G2（轻度下降）"
    if egfr >= 45:
        return "G3a（轻中度下降）"
    if egfr >= 30:
        return "G3b（中重度下降）"
    if egfr >= 15:
        return "G4（重度下降）"
    return "G5（肾衰竭）"


def egfr_ckd_epi(scr_mg_dl: float, age: float, sex: str) -> float:
    """CKD-EPI 2021（**无种族项**）估算肾小球滤过率，单位 mL/min/1.73m²。

    公式：142 × min(Scr/κ,1)^α × max(Scr/κ,1)^-1.200 × 0.9938^Age × (1.012 若女性)
        κ = 0.7（女）/ 0.9（男）；α = -0.241（女）/ -0.302（男）
    ⚠️ 2021 版删掉了种族系数，这是本公式与旧版最容易混淆的地方。
    """
    s = _norm_sex(sex)
    if not s:
        raise ValueError("性别必须能识别为男/女（male/female）")
    if scr_mg_dl <= 0 or age <= 0:
        raise ValueError("肌酐与年龄必须为正数")
    if age < 18:
        raise ValueError("CKD-EPI 2021 公式仅适用于 18 岁及以上成人，儿童肾功能评估请遵儿科医师指导")
    kappa = 0.7 if s == "female" else 0.9
    alpha = -0.241 if s == "female" else -0.302
    ratio = scr_mg_dl / kappa
    egfr = (142.0 * (min(ratio, 1.0) ** alpha) * (max(ratio, 1.0) ** -1.200)
            * (0.9938 ** age))
    if s == "female":
        egfr *= 1.012
    return egfr


def bmi(weight_kg: float, height_cm: float) -> float:
    """体重指数 BMI = 体重(kg) / 身高(m)²。"""
    if weight_kg <= 0 or height_cm <= 0:
        raise ValueError("体重与身高必须为正数")
    h = height_cm / 100.0
    return weight_kg / (h * h)


def bmi_category(value: float) -> str:
    """**中国成人**标准分类（与 WHO 国际标准不同，别混用）。

    WHO 的肥胖切点是 30，中国是 28；超重中国是 24、WHO 是 25。
    本项目面向中文语料，一律用中国标准。
    """
    if value < 18.5:
        return "偏瘦"
    if value < 24:
        return "正常"
    if value < 28:
        return "超重"
    return "肥胖"


_ACETAMINOPHEN_MAX_SINGLE_LO_MG = 500.0
_ACETAMINOPHEN_MAX_SINGLE_HI_MG = 650.0
_IBUPROFEN_MAX_SINGLE_MG = 400.0


def pediatric_acetaminophen_dose(weight_kg: float) -> dict:
    """儿童对乙酰氨基酚（扑热息痛）按体重剂量：10~15 mg/kg/次，q4~6h，24h ≤4 次。

    ⚠️ 临床安全封顶：单次剂量不超过 500~650 mg（避免高体重儿童/青少年按体重线性放大
    导致超极量肝毒性）；24h 总量不超过 60 mg/kg 且儿童 ≤ 2000 mg/日。
    """
    if weight_kg <= 0:
        raise ValueError("体重必须为正数")
    raw_lo, raw_hi = 10.0 * weight_kg, 15.0 * weight_kg
    lo = min(raw_lo, _ACETAMINOPHEN_MAX_SINGLE_LO_MG)
    hi = min(raw_hi, _ACETAMINOPHEN_MAX_SINGLE_HI_MG)
    capped = raw_lo > _ACETAMINOPHEN_MAX_SINGLE_LO_MG or raw_hi > _ACETAMINOPHEN_MAX_SINGLE_HI_MG
    result = {
        "per_dose_mg": (round(lo, 1), round(hi, 1)),
        "interval_h": "4~6 小时一次",
        "max_per_day": "24 小时内不超过 4 次，总量不超过 60 mg/kg/日且单日极量不超过 2000 mg（成人不超过 4000 mg）",
        "capped": capped,
    }
    if capped:
        result["warning"] = "体重较高已触发单次最大安全剂量封顶（500~650 mg/次），请结合年龄遵医嘱或按成人剂型核对"
    return result


def classify_blood_pressure(sbp: float, dbp: float) -> dict:
    """中国成人高血压防治指南标准分级（单位 mmHg）。"""
    if sbp <= 0 or dbp <= 0 or sbp > 300 or dbp > 200:
        raise ValueError("收缩压/舒张压数值不合理，请输入有效的血压值（mmHg）")
    if sbp <= dbp:
        raise ValueError("收缩压（高压）应大于舒张压（低压）")

    warning = ""
    if sbp >= 180 or dbp >= 120:
        grade = "3级高血压（重度 / 高血压危象风险）"
        level = "danger"
        advice = "血压已达危急高值，如伴头痛、胸痛、视物模糊或恶心呕吐，请立即前往急诊或拨打 120。"
        warning = "血压 ≥ 180/120 mmHg 属高危警戒值，切勿自行加倍服药，建议立即就医评估。"
    elif sbp >= 180 or dbp >= 110:
        grade = "3级高血压（重度）"
        level = "danger"
        advice = "建议尽快到心内科就诊，规范评估靶器官及调整降压方案。"
    elif sbp >= 160 or dbp >= 100:
        grade = "2级高血压（中度）"
        level = "warn"
        advice = "建议近期心内科面诊，规律监测早晚血压并记录 1 周供医师参考。"
    elif sbp >= 140 and dbp < 90:
        grade = "单纯收缩期高血压（1级及以上）"
        level = "warn"
        advice = "中老年人群常见，建议减盐限酒、规律监测并在医生指导下评估降压治疗。"
    elif sbp >= 140 or dbp >= 90:
        grade = "1级高血压（轻度）"
        level = "warn"
        advice = "建议非同日多次静息复测确认，优先改善生活方式（控盐、减重、规律运动），必要时就诊评估。"
    elif sbp >= 120 or dbp >= 80:
        grade = "正常高值血压"
        level = "info"
        advice = "尚未达到高血压诊断标准，建议低盐饮食、控制体重并定期复测血压。"
    elif sbp < 90 or dbp < 60:
        grade = "偏低血压"
        level = "info"
        advice = "若无头晕乏力等不适可见于部分健康人群；若伴头晕黑矇请及时就医。"
    else:
        grade = "正常血压"
        level = "ok"
        advice = "血压处于理想范围，请继续保持健康作息与清淡饮食。"

    return {
        "sbp": round(float(sbp), 1),
        "dbp": round(float(dbp), 1),
        "pulse_pressure": round(float(sbp - dbp), 1),
        "category": grade,
        "level": level,
        "advice": advice,
        "warning": warning,
    }


def hba1c_to_eag(hba1c_pct: float) -> dict:
    """ADAG 标准公式：糖化血红蛋白 HbA1c（%）换算近 2~3 个月估算平均血糖 eAG。"""
    if not (3.0 <= hba1c_pct <= 20.0):
        raise ValueError("糖化血红蛋白（HbA1c）应在 3.0% ~ 20.0% 之间")
    eag_mg_dl = round(28.7 * hba1c_pct - 46.7, 1)
    eag_mmol_l = round(eag_mg_dl / 18.015, 2)
    if hba1c_pct < 5.7:
        category = "正常范围（< 5.7%）"
        level = "ok"
    elif hba1c_pct < 6.5:
        category = "糖尿病前期 / 糖代谢异常区间（5.7% ~ 6.4%）"
        level = "warn"
    elif hba1c_pct < 7.0:
        category = "达到糖尿病诊断切点，但在一般成人控糖目标（< 7.0%）内"
        level = "warn"
    else:
        category = "显著升高（≥ 7.0%），提示近 2~3 个月血糖控制欠佳"
        level = "danger"
    return {
        "hba1c_pct": round(float(hba1c_pct), 2),
        "eag_mmol_l": eag_mmol_l,
        "eag_mg_dl": eag_mg_dl,
        "category": category,
        "level": level,
    }


def pediatric_ibuprofen_dose(weight_kg: float) -> dict:
    """儿童布洛芬按体重剂量：5~10 mg/kg/次，q6~8h，24h ≤4 次；<6 月龄不推荐。

    ⚠️ 临床安全封顶：单次剂量不超过 400 mg，24h 总量不超过 40 mg/kg 且儿童 ≤ 1200 mg/日。
    """
    if weight_kg <= 0:
        raise ValueError("体重必须为正数")
    raw_lo, raw_hi = 5.0 * weight_kg, 10.0 * weight_kg
    lo = min(raw_lo, _IBUPROFEN_MAX_SINGLE_MG)
    hi = min(raw_hi, _IBUPROFEN_MAX_SINGLE_MG)
    capped = raw_lo > _IBUPROFEN_MAX_SINGLE_MG or raw_hi > _IBUPROFEN_MAX_SINGLE_MG
    warning = "6 月龄以下婴儿不推荐使用；脱水、肾功能异常时慎用"
    if capped:
        warning += "；体重较高已触发单次最大安全剂量封顶（400 mg/次），请遵医嘱核对"
    return {
        "per_dose_mg": (round(lo, 1), round(hi, 1)),
        "interval_h": "6~8 小时一次",
        "max_per_day": "24 小时内不超过 4 次，总量不超过 40 mg/kg/日且儿童单日极量不超过 1200 mg（成人不超过 2400 mg）",
        "warning": warning,
        "capped": capped,
    }


# --------------------------------------------------------------------------
# 工具登记表：名字 → (实现, 一句话说明)
# 说明会写进给 LLM 的 Prompt，也是 trace 里给用户看的
# --------------------------------------------------------------------------
TOOL_SPECS: dict[str, str] = {
    "egfr": "估算肾小球滤过率（CKD-EPI 2021）。参数：creatinine（数值）、"
            "creatinine_unit（mg/dL 或 umol/L，默认 mg/dL）、age、sex（male/female）",
    "bmi": "计算体重指数并给出中国成人分类。参数：weight_kg、height_cm",
    "pediatric_acetaminophen": "儿童对乙酰氨基酚按体重剂量。参数：weight_kg",
    "pediatric_ibuprofen": "儿童布洛芬按体重剂量。参数：weight_kg",
}


def run_tool(name: str, args: dict) -> dict:
    """跑一个工具，返回 {"summary": str, "data": dict}。

    任何异常（参数缺失 / 取值非法）都抛给调用方，由 `compute_for_question`
    统一按 fail-open 处理 —— 这里不吞异常，否则"算错了"和"没算"就分不清了。
    """
    if name == "egfr":
        raw_scr = float(args["creatinine"])
        raw_unit = (args.get("creatinine_unit") or "").strip()
        inferred_umol = False
        if not raw_unit and raw_scr > 20.0:
            # 国内化验单肌酐常用 μmol/L（通常 40~1500），mg/dL 罕见超过 20；
            # 缺单位且数值 >20 时按 μmol/L 换算并在结论中显式注明，避免 88 倍误算。
            raw_unit = "umol/L"
            inferred_umol = True
        scr = creatinine_to_mg_dl(raw_scr, raw_unit or "mg/dL")
        value = egfr_ckd_epi(scr, float(args["age"]), str(args["sex"]))
        unit_note = "（未注明肌酐单位，按国内常用 μmol/L 换算）" if inferred_umol else ""
        return {
            "summary": (f"按 CKD-EPI 2021 公式估算{unit_note}，eGFR ≈ {value:.1f} mL/min/1.73m²，"
                        f"对应 {ckd_stage(value)}。"),
            "data": {"egfr": round(value, 1), "stage": ckd_stage(value),
                     "scr_mg_dl": round(scr, 3), "inferred_umol": inferred_umol},
        }
    if name == "bmi":
        value = bmi(float(args["weight_kg"]), float(args["height_cm"]))
        return {
            "summary": f"BMI ≈ {value:.1f}，按中国成人标准属于「{bmi_category(value)}」。",
            "data": {"bmi": round(value, 1), "category": bmi_category(value)},
        }
    if name == "pediatric_acetaminophen":
        data = pediatric_acetaminophen_dose(float(args["weight_kg"]))
        lo, hi = data["per_dose_mg"]
        warn = f" {data['warning']}。" if data.get("warning") else ""
        return {
            "summary": (f"按体重 {args['weight_kg']}kg 计，对乙酰氨基酚每次 {lo}~{hi} mg，"
                        f"{data['interval_h']}；{data['max_per_day']}。{warn}"),
            "data": data,
        }
    if name == "pediatric_ibuprofen":
        data = pediatric_ibuprofen_dose(float(args["weight_kg"]))
        lo, hi = data["per_dose_mg"]
        return {
            "summary": (f"按体重 {args['weight_kg']}kg 计，布洛芬每次 {lo}~{hi} mg，"
                        f"{data['interval_h']}；{data['max_per_day']}。{data['warning']}"),
            "data": data,
        }
    raise ValueError(f"未知工具：{name}")


# --------------------------------------------------------------------------
# 规划层：让 LLM 决定"要不要算、算什么、参数是多少"
# --------------------------------------------------------------------------

_PLAN_PROMPT = """你是一个医学计算工具调度器。判断用户问题是否需要调用下面的确定性计算工具。

可用工具（名字 → 用途）：
{tools}

【规则】
1. 只有当用户**明确给出了计算所需的数值**时才选工具；缺任何一个必需参数就返回 null。
2. 只做"算"，不做诊断、不建议用药方案 —— 那不是你的事。
3. 不要从问题里"猜"参数（例如用户只说身高没说体重，就不要编体重）。
4. creatinine_unit：用户写 μmol/L、umol/L 或微摩尔/升时填 "umol/L"，写 mg/dL 时填 "mg/dL"；若用户未写单位且肌酐数值 > 20（国内常规化验单为 μmol/L），填 "umol/L"，否则填 "mg/dL"。
5. sex 用 "male" / "female"。用户写"男/女"也要转过去。

【输出】只输出一个 JSON 对象，不要解释、不要代码块围栏。两种形态：
  需要计算：{{"tool": "工具名", "args": {{...}}}}
  不需要或参数不全：{{"tool": null}}

示例：
  用户：肌酐 200μmol/L，男，70 岁，eGFR 多少
  => {{"tool": "egfr", "args": {{"creatinine": 200, "creatinine_unit": "umol/L", "age": 70, "sex": "male"}}}}
  用户：孩子发烧了怎么办
  => {{"tool": null}}

用户问题：{question}
"""

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)
_DIGIT_RE = re.compile(r"\d")


def has_numeric_candidate(question: str) -> bool:
    """问题里是否可能出现工具所需的数值参数。**纯规则、零 LLM、零 IO。**

    这是阶段六 P3 的前置门：`compute_for_question` 每轮（医学路径）都要调一次
    LLM 判"要不要算"，但工具只在极少数轮次真的用得上。

    **为什么这条规则是可证明充分的**：`TOOL_SPECS` 四个工具的入参**全部是数值型**
    （creatinine / age / sex 里的 age、weight_kg / height_cm）。所以

        问题里没有任何数字 ⇒ 不可能凑齐任何一个工具的参数 ⇒ 不可能算。

    这是一条必要条件，不是启发式 —— 它不会误杀任何"本来算得出"的问题，
    因此可以放在 LLM 之前短路，省掉一次调用而不改变任何可算场景。

    ⚠️ 刻意**不**再加"必须命中关键词（肌酐/身高/kg…）"这一档：第一档已经充分，
    加关键词只会多引入一种失败模式（误杀），换来的仅是"少调几次 LLM"。
    """
    return bool(_DIGIT_RE.search(question or ""))


def parse_tool_plan(raw: str) -> tuple[str, dict]:
    """解析规划层输出 → (tool_name, args)。**任何异常/缺参数都返回 ("", {})**。

    与 `parse_grade_output` 同一条纪律：解析层绝不抛异常出去，绝不变成故障点。
    """
    try:
        text = _FENCE_RE.sub("", str(raw)).strip()
        # 模型偶尔会在 JSON 前后加一句话，截取第一个 {...}
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return "", {}
        obj = json.loads(text[start:end + 1])
        tool = obj.get("tool") or ""
        if tool not in TOOL_SPECS:
            return "", {}
        args = obj.get("args") or {}
        if not isinstance(args, dict):
            return "", {}
        return tool, args
    except Exception:
        return "", {}


def _compute_for_question_core(question: str, *, raise_on_llm_error: bool = False) -> dict | None:
    """工具规划与执行核心：LLM 异常在 `raise_on_llm_error=True` 时向上抛出，
    供 LangGraph 节点层触发 RetryPolicy 与降级 handler；参数校验失败仍按 fail-open 返回 None。
    """
    if not has_numeric_candidate(question):
        return None
    prompt = _PLAN_PROMPT.format(
        tools="\n".join(f"  {k} —— {v}" for k, v in TOOL_SPECS.items()),
        question=question,
    )
    try:
        raw = get_aux_llm(temperature=0).invoke(prompt).content
    except Exception as e:
        if raise_on_llm_error:
            raise
        print(f"[工具节点] 跳过（不影响本轮问答）: {type(e).__name__}: {e}")
        return None
    try:
        name, args = parse_tool_plan(str(raw))
        if not name:
            return None
        out = run_tool(name, args)
        return {"tool": name, "args": args, **out}
    except Exception as e:
        print(f"[工具节点] 跳过（不影响本轮问答）: {type(e).__name__}: {e}")
        return None


def compute_for_question(question: str) -> dict | None:
    """整条工具链的入口：判 → 算 → 返回结果 dict；不需要或任何失败返回 None。

    返回 {"tool", "args", "summary", "data"}。
    ⚠️ 这条链上**任何一步失败都只是"没算"**，调用方按"没有工具结果"继续走原路径。

    先过 `has_numeric_candidate` 规则门（阶段六 P3）：问题里没有数字就直接返回
    None，**不调 LLM**。四类工具的入参全是数值型，所以这不会漏掉任何可算的问题。
    """
    return _compute_for_question_core(question, raise_on_llm_error=False)


_DEFAULT_COMPUTE_FOR_QUESTION = compute_for_question
