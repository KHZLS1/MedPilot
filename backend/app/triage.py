"""智能分诊与预约挂号（阶段七）。

链路
----
急症规则（确定性）→ 规则科室映射 → 知识库检索（fail-open）→ 辅助 LLM 结构化判断
→ 确定性校验（科室必须在库、只取有余号的医生/号源）→ 落库 + 观测。

关键取舍
--------
· **LLM 只给建议，数据库才是事实**：模型可能编一个不存在的科室，或推荐一个
  近期没有号源的医生。所以科室要对着 `departments` 表校验，医生/号源只从
  真实排班里取 —— 任何"模型说得对但库里没有"的组合都不能出现在界面上。
· **急症不走 LLM**：`safety.scan_emergency` 命中即返回，连检索都不做。
· **预约用乐观锁**：`UPDATE ... WHERE version = ? AND remain_num > 0`，
  影响行数为 0 就是"被抢完了"，不靠数据库锁、也不靠先查后改。
"""
from __future__ import annotations

import json
import re
import time
from datetime import date, timedelta

from sqlalchemy import case, update
from sqlalchemy.orm import Session

from .ai_config import get_value
from .config import settings
from .llm import get_aux_llm
from .models import Appointment, Department, Doctor, Schedule, TriageRecord
from .observability import record_run
from .safety import build_emergency_answer, scan_emergency

# 分诊 Prompt。存库键为 `prompt.triage`；这里作为默认值，管理端可覆盖。
TRIAGE_PROMPT = """你是一名医院智能分诊助手。请根据患者主诉，从可选科室中选择最合适的一个。

【患者信息】
年龄：{age}
性别：{sex}
病程：{duration}
主诉：{question}

【可选科室】（只能从中选择一个，输出必须与列表逐字一致）
{departments}

【知识库参考资料】（仅作参考，可能不完整）
{context}

【任务】
1. 选择最匹配的一个科室；
2. 给出 0~1 的置信度：症状典型、资料充分才给高分；信息不足或跨科室时给低分；
3. 判断紧急度：emergency（需立即急诊）、urgent（尽快就诊）、routine（普通门诊）；
4. 用不超过 40 字说明推荐理由；
5. 抽取 1~5 个症状关键词。

【输出】只输出一个 JSON 对象，不要代码块、不要解释。键固定为：
{{"department": "科室名", "confidence": 0.0, "urgency": "routine", "reason": "理由", "symptoms": ["症状1"]}}
"""

# 规则科室映射：关键词 → 科室。顺序有意义：靠前的科室在得分相同时优先。
# 这些名称必须与 `scripts/seed_triage.py` 写入的 departments.name 一致。
DEPARTMENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "呼吸科": ("咳嗽", "咳痰", "气喘", "呼吸困难", "哮喘", "肺炎", "支气管", "肺", "咯血"),
    "消化科": ("腹痛", "腹泻", "恶心", "呕吐", "胃痛", "反酸", "烧心", "腹胀", "便秘", "肝", "胆囊", "胰腺"),
    "心血管科": ("心慌", "心悸", "血压", "冠心病", "心绞痛", "心律失常", "血脂", "心衰"),
    "神经科": ("头痛", "头晕", "眩晕", "手抖", "麻木", "记忆力", "癫痫", "面瘫", "失眠"),
    "内分泌科": ("血糖", "糖尿病", "甲亢", "甲减", "甲状腺", "肥胖", "多饮", "多尿", "尿酸"),
    "泌尿科": ("尿频", "尿急", "尿痛", "前列腺", "泌尿", "血尿", "包皮"),
    "肾内科": ("水肿", "蛋白尿", "肾功能", "肾炎", "腰痛伴尿"),
    "皮肤科": ("皮疹", "瘙痒", "湿疹", "荨麻疹", "痤疮", "痘痘", "脱发", "皮肤"),
    "骨科": ("骨折", "关节痛", "颈椎", "腰椎", "腰痛", "腿痛", "扭伤", "肩痛", "膝盖"),
    "妇产科": ("月经", "痛经", "怀孕", "孕期", "白带", "妇科", "阴道", "子宫", "卵巢"),
    "眼科": ("眼睛", "视力", "眼痛", "流泪", "红眼", "看不清"),
    "耳鼻喉科": ("耳朵", "耳痛", "耳鸣", "鼻塞", "鼻炎", "流鼻血", "咽喉", "嗓子", "扁桃体", "打鼾"),
    "口腔科": ("牙痛", "牙龈", "口腔", "智齿", "牙齿"),
    "儿科其他": ("儿童", "小孩", "宝宝", "婴幼儿", "孩子", "小儿"),
    "精神心理": ("焦虑", "抑郁", "情绪", "压力", "心理", "恐慌", "睡不着"),
    "风湿免疫科": ("风湿", "类风湿", "红斑狼疮", "强直", "关节肿", "免疫"),
    "普通外科": ("伤口", "肿块", "疝气", "阑尾", "痔疮", "静脉曲张", "结节", "乳腺"),
    "肿瘤科": ("肿瘤", "癌症", "化疗", "放疗", "癌"),
    "急诊科": ("晕厥", "大出血", "中毒", "高热", "抽搐", "昏迷"),
    "内科": (),
}

# 语料 / 模型可能输出的别名 → 本系统的标准科室名
_DEPARTMENT_ALIASES: dict[str, str] = {
    "呼吸内科": "呼吸科",
    "消化内科": "消化科",
    "心血管内科": "心血管科",
    "心内科": "心血管科",
    "神经内科": "神经科",
    "内分泌与代谢科": "内分泌科",
    "泌尿外科": "泌尿科",
    "普外科": "普通外科",
    "普通内科": "内科",
    "儿科": "儿科其他",
    "小儿科": "儿科其他",
    "精神科": "精神心理",
    "心理科": "精神心理",
}

_URGENT_HINTS = ("剧烈", "突然", "持续加重", "越来越重", "大汗", "高热", "无法忍受", "疼得厉害")
_VALID_URGENCY = {"emergency", "urgent", "routine"}


# ---------------------------------------------------------------------------
# 解析与归一化
# ---------------------------------------------------------------------------

def normalize_department(name: str, valid: set[str] | None = None) -> str:
    """把科室名归一化到标准名；`valid` 给出时只返回库里存在的科室（否则空串）。"""
    raw = (name or "").strip()
    if not raw:
        return ""
    if raw in _DEPARTMENT_ALIASES:
        raw = _DEPARTMENT_ALIASES[raw]
    # 模型偶尔会输出「呼吸科（建议）」这类带后缀的文本，按长度降序确定性匹配，
    # 避免 set 遍历顺序随机导致「内科」抢先吞掉「肾内科」等更具体的科室。
    if valid and raw not in valid:
        ordered_valid = sorted(valid, key=lambda c: (-len(c), c))
        for candidate in ordered_valid:
            if raw.startswith(candidate):
                return candidate
        for candidate in ordered_valid:
            if candidate in raw:
                return candidate
        return ""
    return raw


def parse_triage_output(
    raw: str,
    valid: set[str] | None = None,
    question: str = "",
) -> dict | None:
    """解析 LLM 的结构化输出；失败返回 None（由上层回退规则科室）。

    校验是保守的：department 归一化后必须在 `valid` 里；confidence 截断到
    [0,1]；urgency 只认三个固定值；symptoms 最多 5 个短词。
    """
    text = (raw or "").strip()
    if not text:
        return None
    # 剥 ```json ... ``` 代码块
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text).strip()
    # 容忍模型在 JSON 前后多说一句：取第一个 { 到最后一个 }
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except Exception:
        return None
    if not isinstance(data, dict):
        return None

    department = normalize_department(str(data.get("department", "")), valid)
    if not department:
        return None

    try:
        confidence = float(data.get("confidence", 0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    urgency = str(data.get("urgency", "")).strip().lower()
    if urgency not in _VALID_URGENCY:
        hint_source = question or text
        urgency = "urgent" if any(h in hint_source for h in _URGENT_HINTS) else "routine"

    reason = str(data.get("reason", "") or "").strip()[:200]
    raw_symptoms = data.get("symptoms", [])
    symptoms: list[str] = []
    if isinstance(raw_symptoms, list):
        for item in raw_symptoms[:5]:
            word = str(item).strip()
            if word and len(word) <= 20:
                symptoms.append(word)

    return {
        "department": department,
        "confidence": round(confidence, 3),
        "urgency": urgency,
        "reason": reason,
        "symptoms": symptoms,
    }


def rule_departments(question: str, age: int | None = None) -> tuple[str, list[str]]:
    """关键词规则映射：返回 (首选科室, 候选科室列表)。

    只做"够用的兜底"：LLM 失败时至少给出一个像样的科室，而不是直接把问题
    扔回给用户。年龄 ≤ 14 时给儿科加权 —— 这是分诊里最容易出错的一维。
    """
    text = question or ""
    scores: dict[str, int] = {}
    for dept, keywords in DEPARTMENT_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text)
        if score:
            scores[dept] = score

    if age is not None and age <= 14:
        scores["儿科其他"] = scores.get("儿科其他", 0) + 2

    if not scores:
        return "内科", ["内科"]

    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], list(DEPARTMENT_KEYWORDS).index(kv[0])))
    return ordered[0][0], [name for name, _ in ordered[:3]]


# ---------------------------------------------------------------------------
# 检索与 LLM
# ---------------------------------------------------------------------------

def _retrieve(question: str) -> tuple[str, list[dict], list[str], str | None]:
    """调知识库检索；任何失败都返回空结果（fail-open），不影响规则分诊。"""
    try:
        from .rag_chain import retrieve

        docs, context, sources, _ = retrieve(question)
        depts: list[str] = []
        for doc in docs:
            name = normalize_department((doc.metadata or {}).get("department", ""))
            if name and name not in depts:
                depts.append(name)
        return context, sources, depts, None
    except Exception as e:
        return "（知识库检索不可用）", [], [], f"{type(e).__name__}: {e}"


def _llm_content(resp) -> str:
    content = getattr(resp, "content", resp)
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))
        return "".join(parts)
    return str(content)


def _ask_llm(prompt: str) -> str:
    return _llm_content(get_aux_llm(temperature=0).invoke(prompt))


# ---------------------------------------------------------------------------
# 序列化
# ---------------------------------------------------------------------------

def _slot_to_dict(slot: Schedule) -> dict:
    return {
        "id": slot.id,
        "doctor_id": slot.doctor_id,
        "doctor_name": slot.doctor.name if slot.doctor else "",
        "work_date": slot.work_date.isoformat() if slot.work_date else "",
        "period": slot.period,
        "remain_num": slot.remain_num,
        "total_num": slot.total_num,
    }


def _appointment_to_dict(appt: Appointment) -> dict:
    return {
        "id": appt.id,
        "schedule_id": appt.schedule_id,
        "triage_id": appt.triage_id,
        "doctor_name": appt.doctor_name,
        "department_name": appt.department_name,
        "work_date": appt.work_date.isoformat() if appt.work_date else "",
        "period": appt.period,
        "fee": appt.fee,
        "status": appt.status,
        "created_at": appt.created_at.isoformat() if appt.created_at else None,
    }


def ensure_upcoming_schedules(db: Session, days: int = 7, default_total: int = 12) -> int:
    """确保在岗医生未来 N 天始终有可约排班（幂等滚动续期，避免演示号源 7 天后全部过期）。

    仅补齐缺失的 (doctor_id, work_date, period) 组合，绝不覆盖或重置已有排班的剩余号源。
    """
    days = max(1, min(int(days or 7), 30))
    today = date.today()
    end_date = today + timedelta(days=days - 1)

    doctors = db.query(Doctor).filter(Doctor.active.is_(True)).order_by(Doctor.id.asc()).all()
    if not doctors:
        return 0
    doctor_ids = [d.id for d in doctors]
    existing = {
        (row.doctor_id, row.work_date, row.period)
        for row in db.query(Schedule.doctor_id, Schedule.work_date, Schedule.period)
        .filter(
            Schedule.doctor_id.in_(doctor_ids),
            Schedule.work_date >= today,
            Schedule.work_date <= end_date,
        )
        .all()
    }

    created = 0
    for doc in doctors:
        for offset in range(days):
            d = today + timedelta(days=offset)
            # 确定性排班模式：每位医生每周约 5 个出诊半日，兼顾上午与下午
            mod = (doc.id + offset) % 3
            periods = ("上午",) if mod == 0 else (("下午",) if mod == 1 else ("上午", "下午"))
            for period in periods:
                key = (doc.id, d, period)
                if key in existing:
                    continue
                db.add(
                    Schedule(
                        doctor_id=doc.id,
                        work_date=d,
                        period=period,
                        total_num=default_total,
                        remain_num=default_total,
                        version=0,
                    )
                )
                existing.add(key)
                created += 1

    if created > 0:
        try:
            db.commit()
        except Exception as e:
            db.rollback()
            print(f"[triage][警告] 滚动补齐排班冲突，已忽略: {type(e).__name__}: {e}")
            return 0
    return created


def list_upcoming_schedule_summary(db: Session, days: int = 7) -> dict:
    """管理员排班总览：统计未来 N 天各科室有效号源与近期明细。"""
    days = max(1, min(int(days or 7), 30))
    today = date.today()
    end_date = today + timedelta(days=days - 1)
    rows = (
        db.query(Schedule, Doctor, Department)
        .join(Doctor, Schedule.doctor_id == Doctor.id)
        .join(Department, Doctor.department_id == Department.id)
        .filter(Schedule.work_date >= today, Schedule.work_date <= end_date)
        .order_by(Schedule.work_date.asc(), Department.id.asc(), Doctor.id.asc(), Schedule.period.asc())
        .all()
    )
    by_dept: dict[str, dict] = {}
    items: list[dict] = []
    total_remain = 0
    total_capacity = 0
    for sched, doc, dept in rows:
        total_remain += int(sched.remain_num or 0)
        total_capacity += int(sched.total_num or 0)
        agg = by_dept.setdefault(
            dept.name,
            {"department": dept.name, "slots": 0, "remain": 0, "total": 0},
        )
        agg["slots"] += 1
        agg["remain"] += int(sched.remain_num or 0)
        agg["total"] += int(sched.total_num or 0)
        if len(items) < 60:
            items.append({
                "id": sched.id,
                "department": dept.name,
                "doctor_name": doc.name,
                "doctor_title": doc.title,
                "work_date": sched.work_date.isoformat(),
                "period": sched.period,
                "remain_num": sched.remain_num,
                "total_num": sched.total_num,
            })
    return {
        "days": days,
        "from_date": today.isoformat(),
        "to_date": end_date.isoformat(),
        "total_slots": len(rows),
        "total_remain": total_remain,
        "total_capacity": total_capacity,
        "by_department": sorted(by_dept.values(), key=lambda x: (-x["slots"], x["department"])),
        "upcoming": items,
    }


def _valid_departments(db: Session) -> set[str]:
    try:
        return {row.name for row in db.query(Department).all()}
    except Exception as e:
        print(f"[triage][警告] 读取科室失败，使用规则字典兜底: {type(e).__name__}: {e}")
        return set(DEPARTMENT_KEYWORDS)


# ---------------------------------------------------------------------------
# 分诊主流程
# ---------------------------------------------------------------------------

def run_triage(
    db: Session,
    user_id: int,
    question: str,
    age: int | None = None,
    sex: str | None = None,
    duration: str | None = None,
) -> dict:
    """执行一次分诊，返回结构化结果（同时落 `triage_records` 与 `agent_runs`）。"""
    started = time.monotonic()
    question = (question or "").strip()
    trace: list[dict] = []
    tool_calls: list[dict] = [{"tool": "safety.scan_emergency"}]

    # 1) 急症安全网：命中即短路，不检索、不调 LLM（遵循 EMERGENCY_GATE_ENABLED）
    hit = scan_emergency(question) if settings.emergency_gate_enabled else None
    trace.append({"step": "safety", "hit": bool(hit)})
    if hit:
        answer = build_emergency_answer(hit)
        tool_calls.append({"tool": "safety.build_emergency_answer", "category": hit.category})
        record = TriageRecord(
            user_id=user_id,
            question=question,
            age=age,
            sex=sex,
            duration=duration,
            department="急诊科",
            confidence=1.0,
            urgency="emergency",
            reason=f"命中急症规则：{hit.category}",
            symptoms=json.dumps([hit.matched], ensure_ascii=False),
            candidates=json.dumps(["急诊科"], ensure_ascii=False),
            tool_calls=json.dumps(tool_calls, ensure_ascii=False),
            trace=json.dumps(trace, ensure_ascii=False),
            status="open",
        )
        record_id = None
        try:
            db.add(record)
            db.commit()
            db.refresh(record)
            record_id = record.id
        except Exception as e:
            db.rollback()
            print(f"[triage][警告] 急症分诊记录落库失败: {type(e).__name__}: {e}")

        record_run(
            kind="triage",
            status="emergency",
            user_id=user_id,
            question=question,
            answer=answer,
            elapsed_ms=int((time.monotonic() - started) * 1000),
            model="rules",
            sources_count=0,
            trace=trace,
        )
        return {
            "record_id": record_id,
            "department": "急诊科",
            "confidence": 1.0,
            "urgency": "emergency",
            "reason": f"命中急症规则：{hit.category}",
            "symptoms": [hit.matched],
            "candidates": ["急诊科"],
            "doctors": [],
            "slots": [],
            "sources": [],
            "trace": trace,
            "tool_calls": tool_calls,
            "safety": {
                "category": hit.category,
                "matched": hit.matched,
                "answer": answer,
            },
        }

    # 2) 规则候选 + 知识库候选
    valid = _valid_departments(db)
    rule_dept, rule_candidates = rule_departments(question, age)
    trace.append({"step": "rules", "department": rule_dept, "candidates": rule_candidates})

    context, sources, retrieved_depts, retrieval_error = _retrieve(question)
    tool_calls.append({"tool": "rag_chain.retrieve", "ok": retrieval_error is None})
    trace.append({
        "step": "retrieve",
        "ok": retrieval_error is None,
        "departments": retrieved_depts[:5],
        "error": retrieval_error,
    })

    candidates: list[str] = []
    for name in [rule_dept, *retrieved_depts, *rule_candidates]:
        normalized = normalize_department(name, valid) if valid else normalize_department(name)
        if normalized and normalized not in candidates:
            candidates.append(normalized)
    if not candidates:
        candidates = ["内科"]

    # 3) 辅助 LLM 结构化判断（失败回退规则；读取 ai_settings 中的 prompt.triage 热配置）
    dept_names = "、".join(sorted(valid)) if valid else "、".join(DEPARTMENT_KEYWORDS)
    prompt_tpl = get_value("prompt.triage", TRIAGE_PROMPT) or TRIAGE_PROMPT
    fmt_kwargs = {
        "age": age if age is not None else "未提供",
        "sex": sex or "未提供",
        "duration": duration or "未提供",
        "question": question,
        "departments": dept_names,
        "context": (context or "（无）")[:3000],
    }
    try:
        prompt = prompt_tpl.format(**fmt_kwargs)
    except Exception as e:
        print(f"[triage][警告] 热配置 prompt.triage 格式化失败，回退默认模板: {type(e).__name__}: {e}")
        prompt = TRIAGE_PROMPT.format(**fmt_kwargs)
    parsed = None
    llm_error = None
    try:
        parsed = parse_triage_output(_ask_llm(prompt), valid, question=question)
        tool_calls.append({"tool": "llm.triage", "ok": parsed is not None})
    except Exception as e:
        llm_error = f"{type(e).__name__}: {e}"
        tool_calls.append({"tool": "llm.triage", "ok": False, "error": llm_error})
    trace.append({"step": "llm", "ok": parsed is not None, "error": llm_error})

    if parsed:
        department = parsed["department"]
        confidence = parsed["confidence"]
        urgency = parsed["urgency"]
        reason = parsed["reason"] or "根据症状与知识库资料推荐"
        symptoms = parsed["symptoms"]
    else:
        department = normalize_department(rule_dept, valid) if valid else rule_dept
        if not department:
            department = candidates[0]
        confidence = 0.4
        urgency = "urgent" if any(h in question for h in _URGENT_HINTS) else "routine"
        reason = "模型分诊不可用，已按症状关键词规则推荐"
        symptoms = []

    # 4) 确定性校验：科室必须在库；低置信度回退规则科室
    if valid and department not in valid:
        trace.append({"step": "verify", "adjusted_from": department, "reason": "科室不存在"})
        department = normalize_department(rule_dept, valid) or candidates[0]
    if confidence < settings.triage_confidence_threshold and department != rule_dept:
        fallback_dept = normalize_department(rule_dept, valid) if valid else rule_dept
        if fallback_dept:
            trace.append({
                "step": "verify",
                "adjusted_from": department,
                "adjusted_to": fallback_dept,
                "reason": "置信度低于阈值",
            })
            department = fallback_dept
            confidence = max(confidence, 0.4)

    # 5) 取真实医生与号源（库里有才算数）
    dept_row = None
    doctors: list[Doctor] = []
    slots: list[Schedule] = []
    try:
        dept_row = db.query(Department).filter(Department.name == department).first()
        if dept_row:
            doctors = (
                db.query(Doctor)
                .filter(Doctor.department_id == dept_row.id, Doctor.active.is_(True))
                .order_by(Doctor.id.asc())
                .limit(3)
                .all()
            )
            doctor_ids = [d.id for d in doctors]
            if doctor_ids:
                slots = (
                    db.query(Schedule)
                    .filter(
                        Schedule.doctor_id.in_(doctor_ids),
                        Schedule.work_date >= date.today(),
                        Schedule.remain_num > 0,
                    )
                    .order_by(Schedule.work_date.asc(), Schedule.period.asc(), Schedule.id.asc())
                    .limit(6)
                    .all()
                )
                # 若在岗医生近期已无任何未来排班（例如超过 7 天未续期），自动滚动补齐未来 7 天号源
                if not slots:
                    any_future = (
                        db.query(Schedule.id)
                        .filter(Schedule.doctor_id.in_(doctor_ids), Schedule.work_date >= date.today())
                        .first()
                    )
                    if not any_future and ensure_upcoming_schedules(db, days=7) > 0:
                        slots = (
                            db.query(Schedule)
                            .filter(
                                Schedule.doctor_id.in_(doctor_ids),
                                Schedule.work_date >= date.today(),
                                Schedule.remain_num > 0,
                            )
                            .order_by(Schedule.work_date.asc(), Schedule.period.asc(), Schedule.id.asc())
                            .limit(6)
                            .all()
                        )
    except Exception as e:
        trace.append({"step": "schedule", "ok": False, "error": f"{type(e).__name__}: {e}"})
    trace.append({
        "step": "schedule",
        "ok": bool(doctors),
        "doctors": len(doctors),
        "slots": len(slots),
    })

    doctors_payload = [
        {
            "id": d.id,
            "name": d.name,
            "title": d.title,
            "specialty": d.specialty or "",
            "fee": d.fee,
        }
        for d in doctors
    ]
    slots_payload = [_slot_to_dict(s) for s in slots]

    # 6) 落库（失败不影响本次返回）
    record = TriageRecord(
        user_id=user_id,
        question=question,
        age=age,
        sex=sex,
        duration=duration,
        department=department,
        confidence=confidence,
        urgency=urgency,
        reason=reason[:500],
        symptoms=json.dumps(symptoms, ensure_ascii=False),
        candidates=json.dumps(candidates[:6], ensure_ascii=False),
        sources=json.dumps(sources[:5], ensure_ascii=False),
        tool_calls=json.dumps(tool_calls, ensure_ascii=False),
        trace=json.dumps(trace, ensure_ascii=False),
        status="open",
    )
    record_id = None
    try:
        db.add(record)
        db.commit()
        db.refresh(record)
        record_id = record.id
    except Exception as e:
        db.rollback()
        print(f"[triage][警告] 分诊记录落库失败: {type(e).__name__}: {e}")

    elapsed_ms = int((time.monotonic() - started) * 1000)
    used_model = (
        (get_value("llm.aux_model") or get_value("llm.model", settings.llm_model))
        if parsed
        else "rules"
    )
    record_run(
        kind="triage",
        status="ok",
        user_id=user_id,
        question=question,
        answer=reason,
        elapsed_ms=elapsed_ms,
        model=used_model,
        sources_count=len(sources),
        trace=trace,
        error=llm_error,
    )

    return {
        "record_id": record_id,
        "department": department,
        "confidence": round(float(confidence), 3),
        "urgency": urgency,
        "reason": reason,
        "symptoms": symptoms,
        "candidates": candidates[:6],
        "doctors": doctors_payload,
        "slots": slots_payload,
        "sources": sources[:5],
        "trace": trace,
        "tool_calls": tool_calls,
        "safety": None,
    }


# ---------------------------------------------------------------------------
# 预约
# ---------------------------------------------------------------------------

class BookingError(ValueError):
    """预约业务错误（号源不存在/已约满/已过期），由 API 层转成 400/409。"""


def book_appointment(
    db: Session,
    user_id: int,
    schedule_id: int,
    triage_id: int | None = None,
) -> dict:
    """预约一个号源。并发安全由 `version` 乐观锁保证。"""
    schedule = db.query(Schedule).filter(Schedule.id == schedule_id).first()
    if not schedule:
        raise BookingError("号源不存在")
    if schedule.work_date and schedule.work_date < date.today():
        raise BookingError("该号源已过期")
    if schedule.remain_num <= 0:
        raise BookingError("该号源已约满")

    # 防止同一用户对同一排班重复占号
    dup_appt = (
        db.query(Appointment)
        .filter(
            Appointment.user_id == user_id,
            Appointment.schedule_id == schedule_id,
            Appointment.status == "booked",
        )
        .first()
    )
    if dup_appt:
        raise BookingError("您已预约过该时段号源，请勿重复预约")

    triage = None
    if triage_id:
        triage = (
            db.query(TriageRecord)
            .filter(TriageRecord.id == triage_id, TriageRecord.user_id == user_id)
            .first()
        )
        if not triage:
            raise BookingError("分诊记录不存在")
        if triage.status == "converted":
            raise BookingError("该分诊记录已关联预约，请勿重复使用")

    doctor = schedule.doctor
    department = doctor.department if doctor else None
    snapshot = {
        "doctor_name": doctor.name if doctor else "医生",
        "department_name": department.name if department else "未知科室",
        "work_date": schedule.work_date,
        "period": schedule.period,
        "fee": doctor.fee if doctor else 0,
    }

    result = db.execute(
        update(Schedule)
        .where(
            Schedule.id == schedule_id,
            Schedule.remain_num > 0,
            Schedule.version == schedule.version,
        )
        .values(remain_num=Schedule.remain_num - 1, version=Schedule.version + 1)
    )
    if result.rowcount == 0:
        db.rollback()
        raise BookingError("该号源刚刚被约走，请刷新后重试")

    appointment = Appointment(
        user_id=user_id,
        schedule_id=schedule_id,
        triage_id=triage_id,
        doctor_name=snapshot["doctor_name"],
        department_name=snapshot["department_name"],
        work_date=snapshot["work_date"],
        period=snapshot["period"],
        fee=snapshot["fee"],
        status="booked",
    )
    db.add(appointment)
    db.flush()  # 在同一事务内拿到自增 ID，保证预约与分诊转化原子提交
    if triage:
        triage.status = "converted"
        triage.appointment_id = appointment.id
    db.commit()
    db.refresh(appointment)

    return _appointment_to_dict(appointment)


def cancel_appointment(db: Session, user_id: int, appointment_id: int) -> dict:
    """取消预约并归还号源。

    用带状态条件的 UPDATE 抢占这次取消（并发两次取消只有一次生效），
    再对号源 `remain_num + 1`（不超过 total_num），并同步回退关联分诊状态；
    所有操作在同一事务里提交。
    """
    appointment = (
        db.query(Appointment)
        .filter(Appointment.id == appointment_id, Appointment.user_id == user_id)
        .first()
    )
    if not appointment:
        raise LookupError("预约不存在")
    if appointment.work_date and appointment.work_date < date.today():
        raise BookingError("已过就诊日期的预约无法取消")

    result = db.execute(
        update(Appointment)
        .where(Appointment.id == appointment_id, Appointment.status == "booked")
        .values(status="cancelled")
    )
    if result.rowcount == 0:
        db.rollback()
        raise BookingError("该预约已取消，无需重复操作")

    if appointment.schedule_id:
        db.execute(
            update(Schedule)
            .where(Schedule.id == appointment.schedule_id)
            .values(
                remain_num=case(
                    (Schedule.remain_num < Schedule.total_num, Schedule.remain_num + 1),
                    else_=Schedule.total_num,
                ),
                version=Schedule.version + 1,
            )
        )
    if appointment.triage_id:
        db.execute(
            update(TriageRecord)
            .where(
                TriageRecord.id == appointment.triage_id,
                TriageRecord.user_id == user_id,
                TriageRecord.appointment_id == appointment.id,
            )
            .values(status="open", appointment_id=None)
        )
    db.commit()
    db.refresh(appointment)
    return _appointment_to_dict(appointment)


def list_appointments(db: Session, user_id: int, limit: int = 50) -> list[dict]:
    rows = (
        db.query(Appointment)
        .filter(Appointment.user_id == user_id)
        .order_by(Appointment.created_at.desc(), Appointment.id.desc())
        .limit(max(1, min(limit, 100)))
        .all()
    )
    return [_appointment_to_dict(r) for r in rows]


def list_triage_history(db: Session, user_id: int, limit: int = 20) -> list[dict]:
    rows = (
        db.query(TriageRecord)
        .filter(TriageRecord.user_id == user_id)
        .order_by(TriageRecord.created_at.desc(), TriageRecord.id.desc())
        .limit(max(1, min(limit, 50)))
        .all()
    )
    return [
        {
            "id": r.id,
            "question": r.question,
            "department": r.department,
            "confidence": r.confidence,
            "urgency": r.urgency,
            "reason": r.reason,
            "status": r.status,
            "appointment_id": r.appointment_id,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]
