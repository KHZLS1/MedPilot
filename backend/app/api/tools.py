"""确定性临床计算器路由（零 LLM、纯公式，面向已登录用户）。

支持 5 项常用循证医学计算：
  - bmi             中国成人 BMI 与体脂分级
  - egfr            CKD-EPI 2021 肾小球滤过率估算 + KDIGO 分期
  - pediatric_dose  儿童对乙酰氨基酚 / 布洛芬按体重安全封顶剂量
  - bp              中国成人高血压指南分级与脉压差
  - hba1c           糖化血红蛋白（HbA1c）↔ 近 3 个月平均血糖（eAG）换算
"""
from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .. import medical_tools as mt

router = APIRouter(prefix="/api/tools", tags=["临床计算工具"])


class CalculateRequest(BaseModel):
    tool: Literal["bmi", "egfr", "pediatric_dose", "bp", "hba1c"]
    params: dict[str, Any] = Field(default_factory=dict)


def _req_float(params: dict[str, Any], key: str, label: str) -> float:
    raw = params.get(key)
    if raw is None or str(raw).strip() == "":
        raise ValueError(f"请填写{label}")
    try:
        return float(raw)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{label}必须是有效数字") from e


@router.post("/calculate", summary="执行确定性临床公式计算")
def calculate_clinical_tool(req: CalculateRequest):
    p = req.params or {}
    try:
        if req.tool == "bmi":
            h = _req_float(p, "height_cm", "身高（cm）")
            w = _req_float(p, "weight_kg", "体重（kg）")
            val = mt.bmi(w, h)
            cat = mt.bmi_category(val)
            level = "ok" if cat == "正常" else ("danger" if cat == "肥胖" else "warn")
            summary = f"身高 {h} cm、体重 {w} kg：BMI = {val:.1f} kg/m²（中国成人标准：{cat}）"
            return {
                "tool": "bmi",
                "title": "中国成人 BMI 指数",
                "value_display": f"{val:.1f} kg/m²",
                "category": f"中国成人标准：{cat}",
                "level": level,
                "summary": summary,
                "details": [
                    "中国成人参考切点：偏瘦 <18.5，正常 18.5~23.9，超重 24.0~27.9，肥胖 ≥28.0",
                    f"对应健康体重参考范围（BMI 18.5~23.9）：{18.5 * (h / 100) ** 2:.1f} ~ {23.9 * (h / 100) ** 2:.1f} kg",
                ],
                "warning": "",
                "disclaimer": mt.DISCLAIMER,
            }

        if req.tool == "egfr":
            scr = _req_float(p, "creatinine", "血肌酐")
            unit = str(p.get("unit") or "μmol/L").strip()
            age = _req_float(p, "age", "年龄")
            sex = str(p.get("sex") or "").strip()
            scr_mg = mt.creatinine_to_mg_dl(scr, unit)
            val = mt.egfr_ckd_epi(scr_mg, age, sex)
            stage = mt.ckd_stage(val)
            level = "ok" if val >= 90 else ("info" if val >= 60 else ("warn" if val >= 30 else "danger"))
            summary = (
                f"血肌酐 {scr} {unit}、年龄 {int(age)} 岁（{sex}）："
                f"CKD-EPI 2021 估算 eGFR = {val:.1f} mL/min/1.73m²，对应 KDIGO 分期 {stage}"
            )
            return {
                "tool": "egfr",
                "title": "肾小球滤过率 eGFR（CKD-EPI 2021）",
                "value_display": f"{val:.1f} mL/min/1.73m²",
                "category": f"KDIGO 分期：{stage}",
                "level": level,
                "summary": summary,
                "details": [
                    f"换算肌酐：{scr_mg:.2f} mg/dL（按 1 mg/dL = 88.4 μmol/L）",
                    "仅凭单次 eGFR 不能直接确诊慢性肾脏病（需结合尿蛋白及 3 个月以上复查）",
                ],
                "warning": "eGFR < 60 建议及时前往肾内科复查评估，并避免自行服用肾毒性药物（如部分止痛药）。" if val < 60 else "",
                "disclaimer": mt.DISCLAIMER,
            }

        if req.tool == "pediatric_dose":
            w = _req_float(p, "weight_kg", "儿童体重（kg）")
            drug = str(p.get("drug") or "acetaminophen").strip().lower()
            if drug in ("ibuprofen", "布洛芬"):
                res = mt.pediatric_ibuprofen_dose(w)
                drug_label = "儿童布洛芬（混悬液/颗粒）"
                rule_desc = "按 5~10 mg/kg/次，单次极量封顶 400 mg"
                extra_note = res.get("note", "")
            else:
                res = mt.pediatric_acetaminophen_dose(w)
                drug_label = "儿童对乙酰氨基酚（扑热息痛）"
                rule_desc = "按 10~15 mg/kg/次，单次极量封顶 500~650 mg"
                extra_note = "3 月龄以下婴儿发热不建议自行用药，请直接就诊儿科"
            lo, hi = res["per_dose_mg"]
            summary = f"儿童体重 {w} kg 使用{drug_label}：参考单次剂量 {lo}~{hi} mg，{res['interval_h']}"
            return {
                "tool": "pediatric_dose",
                "title": drug_label,
                "value_display": f"{lo} ~ {hi} mg / 次",
                "category": res["interval_h"],
                "level": "warn" if res.get("capped") else "info",
                "summary": summary,
                "details": [
                    f"计算依据：{rule_desc}",
                    f"日极量约束：{res['max_per_day']}",
                    extra_note,
                    "不同品牌混悬液浓度不同，换算毫升（mL）时请务必核对药瓶标注浓度并遵医嘱",
                ],
                "warning": res.get("warning", ""),
                "disclaimer": mt.DISCLAIMER,
            }

        if req.tool == "bp":
            sbp = _req_float(p, "sbp", "收缩压（高压）")
            dbp = _req_float(p, "dbp", "舒张压（低压）")
            res = mt.classify_blood_pressure(sbp, dbp)
            summary = f"血压 {res['sbp']:.0f}/{res['dbp']:.0f} mmHg（脉压差 {res['pulse_pressure']:.0f} mmHg）：{res['category']}"
            return {
                "tool": "bp",
                "title": "成人血压分级评估",
                "value_display": f"{res['sbp']:.0f} / {res['dbp']:.0f} mmHg",
                "category": res["category"],
                "level": res["level"],
                "summary": summary,
                "details": [
                    f"脉压差：{res['pulse_pressure']:.0f} mmHg（正常参考约 30~40 mmHg）",
                    res["advice"],
                ],
                "warning": res["warning"],
                "disclaimer": mt.DISCLAIMER,
            }

        if req.tool == "hba1c":
            pct = _req_float(p, "hba1c_pct", "糖化血红蛋白（%）")
            res = mt.hba1c_to_eag(pct)
            summary = (
                f"糖化血红蛋白 HbA1c = {res['hba1c_pct']}% → "
                f"对应近 2~3 个月估算平均血糖 eAG ≈ {res['eag_mmol_l']} mmol/L（{res['eag_mg_dl']} mg/dL），{res['category']}"
            )
            return {
                "tool": "hba1c",
                "title": "糖化血红蛋白（HbA1c）↔ 平均血糖换算",
                "value_display": f"{res['eag_mmol_l']} mmol/L",
                "category": res["category"],
                "level": res["level"],
                "summary": summary,
                "details": [
                    f"折合美标单位：{res['eag_mg_dl']} mg/dL（ADAG 公式：28.7 × HbA1c - 46.7）",
                    "一般成人 2 型糖尿病综合控糖目标通常为 HbA1c < 7.0%，老年或易低血糖人群目标可个体化放宽，请遵内分泌科医嘱",
                ],
                "warning": "",
                "disclaimer": mt.DISCLAIMER,
            }

        raise ValueError(f"不支持的计算工具: {req.tool}")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
