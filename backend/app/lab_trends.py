"""体检与化验指标结构化抽取及纵向趋势存储（按登录用户严格隔离）。

能力：
  1. `extract_lab_metrics(text)`：零 LLM 确定性解析常见中文检验/体检报告文本中的
     14 项核心指标（血压、血糖、糖化、血脂、肝肾功能、血常规等），并按临床通用参考范围
     判定 low / normal / high。
  2. 基于 `long_term_memory` 的线程安全 SQLite BaseStore（namespace `("lab_trends", str(user_id))`）
     持久化用户的历次化验记录，前端据此绘制历次趋势曲线与参考区间。
"""
from __future__ import annotations

import re
import uuid
from datetime import date, datetime

from .long_term_memory import _store_lock, get_store

METRIC_CATALOG: tuple[dict, ...] = (
    {
        "key": "sbp",
        "label": "收缩压（高压）",
        "unit": "mmHg",
        "ref_low": 90.0,
        "ref_high": 139.0,
        "min_val": 50.0,
        "max_val": 260.0,
        "category": "血压",
    },
    {
        "key": "dbp",
        "label": "舒张压（低压）",
        "unit": "mmHg",
        "ref_low": 60.0,
        "ref_high": 89.0,
        "min_val": 30.0,
        "max_val": 160.0,
        "category": "血压",
    },
    {
        "key": "fbg",
        "label": "空腹血糖",
        "unit": "mmol/L",
        "ref_low": 3.9,
        "ref_high": 6.1,
        "min_val": 1.0,
        "max_val": 40.0,
        "category": "血糖",
    },
    {
        "key": "hba1c",
        "label": "糖化血红蛋白",
        "unit": "%",
        "ref_low": 4.0,
        "ref_high": 6.0,
        "min_val": 2.5,
        "max_val": 20.0,
        "category": "血糖",
    },
    {
        "key": "tc",
        "label": "总胆固醇",
        "unit": "mmol/L",
        "ref_low": 2.8,
        "ref_high": 5.2,
        "min_val": 1.0,
        "max_val": 20.0,
        "category": "血脂",
    },
    {
        "key": "tg",
        "label": "甘油三酯",
        "unit": "mmol/L",
        "ref_low": 0.4,
        "ref_high": 1.7,
        "min_val": 0.1,
        "max_val": 30.0,
        "category": "血脂",
    },
    {
        "key": "ldl",
        "label": "低密度脂蛋白",
        "unit": "mmol/L",
        "ref_low": 1.0,
        "ref_high": 3.4,
        "min_val": 0.2,
        "max_val": 15.0,
        "category": "血脂",
    },
    {
        "key": "cr",
        "label": "血肌酐",
        "unit": "μmol/L",
        "ref_low": 44.0,
        "ref_high": 106.0,
        "min_val": 10.0,
        "max_val": 2000.0,
        "category": "肾功",
    },
    {
        "key": "ua",
        "label": "血尿酸",
        "unit": "μmol/L",
        "ref_low": 150.0,
        "ref_high": 420.0,
        "min_val": 50.0,
        "max_val": 1200.0,
        "category": "代谢",
    },
    {
        "key": "wbc",
        "label": "白细胞计数",
        "unit": "×10⁹/L",
        "ref_low": 3.5,
        "ref_high": 9.5,
        "min_val": 0.5,
        "max_val": 100.0,
        "category": "血常规",
    },
    {
        "key": "hgb",
        "label": "血红蛋白",
        "unit": "g/L",
        "ref_low": 115.0,
        "ref_high": 175.0,
        "min_val": 30.0,
        "max_val": 240.0,
        "category": "血常规",
    },
    {
        "key": "plt",
        "label": "血小板计数",
        "unit": "×10⁹/L",
        "ref_low": 125.0,
        "ref_high": 350.0,
        "min_val": 5.0,
        "max_val": 1500.0,
        "category": "血常规",
    },
    {
        "key": "alt",
        "label": "谷丙转氨酶 ALT",
        "unit": "U/L",
        "ref_low": 0.0,
        "ref_high": 40.0,
        "min_val": 1.0,
        "max_val": 3000.0,
        "category": "肝功",
    },
    {
        "key": "ast",
        "label": "谷草转氨酶 AST",
        "unit": "U/L",
        "ref_low": 0.0,
        "ref_high": 40.0,
        "min_val": 1.0,
        "max_val": 3000.0,
        "category": "肝功",
    },
)

CATALOG_BY_KEY: dict[str, dict] = {m["key"]: m for m in METRIC_CATALOG}

_BP_PAIR_RE = re.compile(
    r"(?:血压|BP|收缩压\s*/\s*舒张压)[^\d\n]{0,12}(\d{2,3})\s*/\s*(\d{2,3})",
    re.IGNORECASE,
)

_METRIC_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    ("sbp", re.compile(r"(?:收缩压|高压|SBP)[^\d\n]{0,12}(\d{2,3}(?:\.\d+)?)", re.IGNORECASE)),
    ("dbp", re.compile(r"(?:舒张压|低压|DBP)[^\d\n]{0,12}(\d{2,3}(?:\.\d+)?)", re.IGNORECASE)),
    ("fbg", re.compile(r"(?:空腹血糖|静脉血糖|GLU|FBG)[^\d\n]{0,14}(\d{1,2}(?:\.\d{1,2})?)", re.IGNORECASE)),
    ("hba1c", re.compile(r"(?:糖化血红蛋白(?:\s*[（(]?\s*HbA1c\s*[）)]?)?|HbA1c)[^\d\n]{0,14}(\d{1,2}(?:\.\d{1,2})?)", re.IGNORECASE)),
    ("tc", re.compile(r"(?:总胆固醇|TC\b|CHOL)[^\d\n]{0,14}(\d{1,2}(?:\.\d{1,2})?)", re.IGNORECASE)),
    ("tg", re.compile(r"(?:甘油三酯|TG\b)[^\d\n]{0,14}(\d{1,2}(?:\.\d{1,2})?)", re.IGNORECASE)),
    ("ldl", re.compile(r"(?:低密度脂蛋白(?:胆固醇)?|LDL-?C?)[^\d\n]{0,14}(\d{1,2}(?:\.\d{1,2})?)", re.IGNORECASE)),
    ("cr", re.compile(r"(?:血?肌酐|CREA|Cr\b)[^\d\n]{0,14}(\d{2,4}(?:\.\d{1,2})?)", re.IGNORECASE)),
    ("ua", re.compile(r"(?:血?尿酸|UA\b)[^\d\n]{0,14}(\d{2,4}(?:\.\d{1,2})?)", re.IGNORECASE)),
    ("wbc", re.compile(r"(?:白细胞(?:计数)?|WBC)[^\d\n]{0,14}(\d{1,2}(?:\.\d{1,2})?)", re.IGNORECASE)),
    ("hgb", re.compile(r"(?:血红蛋白|HGB|Hb\b)[^\d\n]{0,14}(\d{2,3}(?:\.\d{1,2})?)", re.IGNORECASE)),
    ("plt", re.compile(r"(?:血小板(?:计数)?|PLT)[^\d\n]{0,14}(\d{2,4}(?:\.\d{1,2})?)", re.IGNORECASE)),
    ("alt", re.compile(r"(?:谷丙转氨酶|丙氨酸氨基转移酶|ALT)[^\d\n]{0,14}(\d{1,4}(?:\.\d{1,2})?)", re.IGNORECASE)),
    ("ast", re.compile(r"(?:谷草转氨酶|天门冬氨酸氨基转移酶|AST)[^\d\n]{0,14}(\d{1,4}(?:\.\d{1,2})?)", re.IGNORECASE)),
)


def classify_metric(key: str, value: float) -> str:
    meta = CATALOG_BY_KEY.get(key)
    if not meta:
        return "normal"
    if value < meta["ref_low"]:
        return "low"
    if value > meta["ref_high"]:
        return "high"
    return "normal"


def extract_lab_metrics(text: str) -> list[dict]:
    """从医疗报告/图片识别文本中提取常见化验指标（纯确定性，无 LLM）。"""
    if not text or not text.strip():
        return []

    found: dict[str, float] = {}

    bp_match = _BP_PAIR_RE.search(text)
    if bp_match:
        sbp_val = float(bp_match.group(1))
        dbp_val = float(bp_match.group(2))
        if 50 <= sbp_val <= 260 and 30 <= dbp_val <= 160 and sbp_val > dbp_val:
            found["sbp"] = round(sbp_val, 1)
            found["dbp"] = round(dbp_val, 1)

    for key, pattern in _METRIC_PATTERNS:
        if key in found:
            continue
        m = pattern.search(text)
        if not m:
            continue
        try:
            val = float(m.group(1))
        except ValueError:
            continue
        meta = CATALOG_BY_KEY[key]
        if meta["min_val"] <= val <= meta["max_val"]:
            found[key] = round(val, 2)

    results: list[dict] = []
    for meta in METRIC_CATALOG:
        key = meta["key"]
        if key not in found:
            continue
        val = found[key]
        results.append({
            "key": key,
            "label": meta["label"],
            "value": val,
            "unit": meta["unit"],
            "ref_low": meta["ref_low"],
            "ref_high": meta["ref_high"],
            "status": classify_metric(key, val),
            "category": meta["category"],
        })
    return results


def _ns(user_id) -> tuple[str, ...] | None:
    if user_id is None or str(user_id).strip() == "":
        return None
    return ("lab_trends", str(user_id))


def _parse_iso_date(raw: str | None) -> str:
    s = (raw or "").strip()
    if not s:
        return date.today().isoformat()
    try:
        return date.fromisoformat(s[:10]).isoformat()
    except ValueError as e:
        raise ValueError("检测日期格式需为 YYYY-MM-DD") from e


def add_lab_record(
    user_id,
    items: list[dict],
    *,
    recorded_at: str | None = None,
    source_name: str = "",
) -> dict:
    """保存一条或多条化验指标记录（按 user_id 隔离）。"""
    ns = _ns(user_id)
    if ns is None:
        raise ValueError("缺少有效用户身份")
    if not items:
        raise ValueError("请至少提供一项化验指标")

    rec_date = _parse_iso_date(recorded_at)
    src = (source_name or "手动录入").strip()[:80]
    created_items: list[dict] = []

    with _store_lock:
        store = get_store()
        for raw in items[:20]:
            key = str(raw.get("key") or "").strip().lower()
            meta = CATALOG_BY_KEY.get(key)
            if not meta:
                raise ValueError(f"不支持的化验指标键: {key}")
            try:
                val = round(float(raw.get("value")), 2)
            except (TypeError, ValueError) as e:
                raise ValueError(f"{meta['label']} 必须是数字") from e
            if not (meta["min_val"] <= val <= meta["max_val"]):
                raise ValueError(
                    f"{meta['label']} 数值超出合理范围（{meta['min_val']} ~ {meta['max_val']} {meta['unit']}）"
                )
            rec_id = uuid.uuid4().hex[:12]
            entry = {
                "id": rec_id,
                "key": key,
                "label": meta["label"],
                "value": val,
                "unit": meta["unit"],
                "status": classify_metric(key, val),
                "recorded_at": rec_date,
                "source_name": src,
                "created_at": datetime.now().isoformat(timespec="seconds"),
            }
            store.put(ns, rec_id, entry)
            created_items.append(entry)

    return {"added": len(created_items), "items": created_items}


def delete_lab_record(user_id, record_id: str) -> bool:
    ns = _ns(user_id)
    if ns is None or not record_id:
        return False
    with _store_lock:
        store = get_store()
        existing = store.get(ns, record_id)
        if not existing:
            return False
        store.delete(ns, record_id)
        return True


def list_lab_trends(user_id) -> dict:
    """返回用户的指标目录、全部记录及按指标聚合的时间趋势序列。"""
    ns = _ns(user_id)
    records: list[dict] = []
    if ns is not None:
        try:
            with _store_lock:
                found = get_store().search(ns, limit=300)
            for item in found:
                if isinstance(item.value, dict) and item.value.get("key") in CATALOG_BY_KEY:
                    records.append(dict(item.value))
        except Exception as e:
            print(f"[lab_trends][警告] 读取化验趋势失败: {type(e).__name__}: {e}")

    records.sort(key=lambda r: (r.get("recorded_at", ""), r.get("created_at", "")))

    grouped: dict[str, list[dict]] = {}
    for rec in records:
        grouped.setdefault(rec["key"], []).append(rec)

    series: list[dict] = []
    for meta in METRIC_CATALOG:
        key = meta["key"]
        pts = grouped.get(key)
        if not pts:
            continue
        latest = pts[-1]
        prev = pts[-2] if len(pts) >= 2 else None
        delta = round(float(latest["value"]) - float(prev["value"]), 2) if prev else None
        series.append({
            "key": key,
            "label": meta["label"],
            "unit": meta["unit"],
            "category": meta["category"],
            "ref_low": meta["ref_low"],
            "ref_high": meta["ref_high"],
            "latest_value": latest["value"],
            "latest_status": latest["status"],
            "latest_date": latest["recorded_at"],
            "delta": delta,
            "points": [
                {
                    "id": p["id"],
                    "recorded_at": p["recorded_at"],
                    "value": p["value"],
                    "status": p["status"],
                    "source_name": p.get("source_name") or "",
                }
                for p in pts
            ],
        })

    return {
        "catalog": list(METRIC_CATALOG),
        "series": series,
        "records": list(reversed(records)),
    }
