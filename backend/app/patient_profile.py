"""用户结构化健康档案（患者年龄、性别、身高体重、临床病史、过敏史、长期用药）。

存储策略：
  复用 `long_term_memory` 的线程安全 SQLite BaseStore（独立 namespace `("profile", str(user_id))`），
  按用户账号严格隔离，不与跨会话自动抽取记忆混用，也无需额外变更 MySQL 表结构。
  读取纯本地微秒级开销、零 LLM 调用，填写后每轮医学问诊与智能分诊均可自动带入。
"""
from __future__ import annotations

import re
from datetime import datetime

from .long_term_memory import _store_lock, get_store

VALID_SEX = ("", "男", "女", "其他")
_PROFILE_KEY = "current"
_TAG_SPLIT_RE = re.compile(r"[，,、；;\n]+")


def _ns(user_id) -> tuple[str, ...] | None:
    if user_id is None or str(user_id).strip() == "":
        return None
    return ("profile", str(user_id))


def empty_profile() -> dict:
    return {
        "age": None,
        "sex": "",
        "height_cm": None,
        "weight_kg": None,
        "chronic_conditions": [],
        "allergies": [],
        "medications": "",
        "other_history": "",
        "updated_at": None,
    }


def _normalize_tags(raw, max_items: int = 20, max_len: int = 40) -> list[str]:
    """将标签列表或逗号/顿号分隔字符串清洗、去重、截断为 `list[str]`。"""
    if raw is None:
        return []
    if isinstance(raw, str):
        items = _TAG_SPLIT_RE.split(raw)
    elif isinstance(raw, (list, tuple, set)):
        items = []
        for elem in raw:
            if elem is None:
                continue
            items.extend(_TAG_SPLIT_RE.split(str(elem)))
    else:
        return []

    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        clean = item.strip()[:max_len]
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
            if len(out) >= max_items:
                break
    return out


def _normalize_profile(raw: dict | None) -> dict:
    base = empty_profile()
    if not isinstance(raw, dict):
        return base

    age = raw.get("age")
    if age is not None and str(age).strip() != "":
        try:
            age_int = int(age)
        except (TypeError, ValueError) as e:
            raise ValueError("年龄必须是整数") from e
        if not (0 <= age_int <= 120):
            raise ValueError("年龄必须在 0 ~ 120 之间")
        base["age"] = age_int

    sex = str(raw.get("sex") or "").strip()
    if sex not in VALID_SEX:
        raise ValueError("性别仅支持：男、女、其他或留空")
    base["sex"] = sex

    for field, lo, hi, label in (
        ("height_cm", 30.0, 250.0, "身高（cm）"),
        ("weight_kg", 1.0, 300.0, "体重（kg）"),
    ):
        val = raw.get(field)
        if val is not None and str(val).strip() != "":
            try:
                num = round(float(val), 1)
            except (TypeError, ValueError) as e:
                raise ValueError(f"{label}必须是数字") from e
            if not (lo <= num <= hi):
                raise ValueError(f"{label}必须在 {int(lo)} ~ {int(hi)} 之间")
            base[field] = num

    base["chronic_conditions"] = _normalize_tags(raw.get("chronic_conditions"))
    base["allergies"] = _normalize_tags(raw.get("allergies"))
    base["medications"] = str(raw.get("medications") or "").strip()[:500]
    base["other_history"] = str(raw.get("other_history") or "").strip()[:1000]

    if raw.get("updated_at"):
        base["updated_at"] = str(raw["updated_at"])
    return base


def has_profile_data(profile: dict | None) -> bool:
    if not isinstance(profile, dict):
        return False
    return any(
        [
            profile.get("age") is not None,
            bool(profile.get("sex")),
            profile.get("height_cm") is not None,
            profile.get("weight_kg") is not None,
            bool(profile.get("chronic_conditions")),
            bool(profile.get("allergies")),
            bool(profile.get("medications")),
            bool(profile.get("other_history")),
        ]
    )


def get_profile(user_id) -> dict:
    """读取当前用户的结构化健康档案；失败或未填写时返回空档案（fail-open）。"""
    ns = _ns(user_id)
    if ns is None:
        return empty_profile()
    try:
        with _store_lock:
            item = get_store().get(ns, _PROFILE_KEY)
        if item and isinstance(item.value, dict):
            return _normalize_profile(item.value)
    except Exception as e:
        print(f"[patient_profile][警告] 读取健康档案失败: {type(e).__name__}: {e}")
    return empty_profile()


def save_profile(user_id, data: dict) -> dict:
    """校验并保存当前用户的健康档案。"""
    ns = _ns(user_id)
    if ns is None:
        raise ValueError("缺少有效用户身份")
    normalized = _normalize_profile(data)
    normalized["updated_at"] = datetime.now().isoformat(timespec="seconds")
    with _store_lock:
        get_store().put(ns, _PROFILE_KEY, normalized)
    return normalized


def clear_profile(user_id) -> dict:
    """清空当前用户的健康档案。"""
    ns = _ns(user_id)
    if ns is not None:
        with _store_lock:
            get_store().delete(ns, _PROFILE_KEY)
    return empty_profile()


def format_profile_for_prompt(profile: dict | None) -> str:
    """把健康档案拼成注入生成链与临床工具的紧凑段落；未填写时返回空串。"""
    if not has_profile_data(profile):
        return ""
    assert profile is not None
    lines: list[str] = []

    basic: list[str] = []
    if profile.get("sex"):
        basic.append(str(profile["sex"]))
    if profile.get("age") is not None:
        basic.append(f"{profile['age']}岁")
    if profile.get("height_cm") is not None:
        basic.append(f"身高 {profile['height_cm']}cm")
    if profile.get("weight_kg") is not None:
        basic.append(f"体重 {profile['weight_kg']}kg")
    if profile.get("height_cm") and profile.get("weight_kg"):
        h_m = float(profile["height_cm"]) / 100.0
        if h_m > 0:
            bmi_val = float(profile["weight_kg"]) / (h_m * h_m)
            basic.append(f"BMI {bmi_val:.1f}")
    if basic:
        lines.append(f"- 基本情况：{'，'.join(basic)}")
    chronic = profile.get("chronic_conditions") or []
    if chronic:
        text = "、".join(chronic) if isinstance(chronic, list) else str(chronic)
        lines.append(f"- 既往慢病史：{text}")
    allergies = profile.get("allergies") or []
    if allergies:
        text = "、".join(allergies) if isinstance(allergies, list) else str(allergies)
        lines.append(f"- 过敏史：{text}")
    if profile.get("medications"):
        lines.append(f"- 长期用药：{profile['medications']}")
    if profile.get("other_history"):
        lines.append(f"- 其他病史/备注：{profile['other_history']}")

    if not lines:
        return ""
    return "\n".join(lines)
