"""写入分诊 / 预约的演示数据（幂等）。

用法：
    cd backend
    python scripts/seed_triage.py

内容：
  · 20 个科室（与 app/triage.py 的规则字典、语料 department 对齐）
  · 每科 3 位医生
  · 未来 7 天、每天上午/下午各一个号源（每号 20 个）

重复执行不会重复插入：科室按 name、医生按 (department_id, name)、
号源按 (doctor_id, work_date, period) 判重。已有号源只补缺、不重置余号，
避免把演示中已经约掉的号又放回去。
"""
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.database import Base, SessionLocal, engine  # noqa: E402
from app.models import Department, Doctor, Schedule  # noqa: E402

# (科室名, 简介)
DEPARTMENTS: list[tuple[str, str]] = [
    ("内科", "常见内科疾病、发热、乏力等综合诊治"),
    ("呼吸科", "咳嗽、咳痰、哮喘、肺炎等呼吸系统疾病"),
    ("消化科", "腹痛、腹泻、胃炎、肝胆胰腺疾病"),
    ("心血管科", "高血压、冠心病、心律失常、心力衰竭"),
    ("神经科", "头痛、头晕、脑血管病、癫痫、面瘫"),
    ("内分泌科", "糖尿病、甲状腺疾病、肥胖、痛风"),
    ("肾内科", "肾炎、肾功能不全、蛋白尿、水肿"),
    ("皮肤科", "皮疹、湿疹、荨麻疹、痤疮、脱发"),
    ("骨科", "骨折、颈腰椎病、关节痛、运动损伤"),
    ("儿科其他", "儿童发热、咳嗽、腹泻等常见病"),
    ("妇产科", "月经不调、孕期保健、妇科炎症"),
    ("眼科", "视力下降、眼痛、红眼、干眼症"),
    ("耳鼻喉科", "鼻炎、咽喉炎、中耳炎、耳鸣、打鼾"),
    ("口腔科", "牙痛、牙龈炎、口腔溃疡、智齿"),
    ("精神心理", "焦虑、抑郁、失眠、情绪与压力问题"),
    ("泌尿科", "尿频尿急、前列腺疾病、泌尿系结石"),
    ("风湿免疫科", "类风湿、强直性脊柱炎、红斑狼疮"),
    ("普通外科", "伤口、肿块、疝气、阑尾、痔疮"),
    ("肿瘤科", "肿瘤筛查、化疗放疗随访、结节管理"),
    ("急诊科", "急危重症的初步处置与分诊"),
]

SURNAMES = "王李张刘陈杨黄赵吴周徐孙马朱胡郭何高林罗"
GIVEN_NAMES = ["建华", "慧敏", "志强", "晓燕", "文博", "丽娟", "海涛", "静怡", "国栋", "雅琴"]
TITLES = ("主任医师", "副主任医师", "主治医师")
FEES = (50, 30, 20)


def _ensure_departments(db) -> list[Department]:
    result = []
    for name, description in DEPARTMENTS:
        dept = db.query(Department).filter(Department.name == name).first()
        if not dept:
            dept = Department(name=name, description=description)
            db.add(dept)
            db.flush()
        result.append(dept)
    return result


def _ensure_doctors(db, departments: list[Department]) -> None:
    index = 0
    for dept in departments:
        for slot in range(3):
            name = SURNAMES[index % len(SURNAMES)] + GIVEN_NAMES[(index // len(SURNAMES)) % len(GIVEN_NAMES)]
            index += 1
            exists = (
                db.query(Doctor)
                .filter(Doctor.department_id == dept.id, Doctor.name == name)
                .first()
            )
            if exists:
                continue
            db.add(
                Doctor(
                    department_id=dept.id,
                    name=name,
                    title=TITLES[slot],
                    specialty=f"{dept.name}常见病与多发病诊治",
                    introduction=f"从事{dept.name}临床工作十余年，擅长{dept.name}常见病、多发病的规范化诊治。",
                    fee=FEES[slot],
                    active=True,
                )
            )


def _ensure_schedules(db) -> None:
    today = date.today()
    doctors = db.query(Doctor).filter(Doctor.active.is_(True)).all()
    for doctor in doctors:
        for offset in range(7):
            work_date = today + timedelta(days=offset)
            for period in ("上午", "下午"):
                exists = (
                    db.query(Schedule)
                    .filter(
                        Schedule.doctor_id == doctor.id,
                        Schedule.work_date == work_date,
                        Schedule.period == period,
                    )
                    .first()
                )
                if exists:
                    continue
                db.add(
                    Schedule(
                        doctor_id=doctor.id,
                        work_date=work_date,
                        period=period,
                        total_num=20,
                        remain_num=20,
                        version=0,
                    )
                )


def main() -> None:
    # 表还没迁移时先建出来（create_all 对已存在的表是 no-op）
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        departments = _ensure_departments(db)
        db.flush()
        _ensure_doctors(db, departments)
        db.flush()
        _ensure_schedules(db)
        db.commit()

        print(
            f"[seed_triage] 完成：科室 {db.query(Department).count()} 个，"
            f"医生 {db.query(Doctor).count()} 位，"
            f"号源 {db.query(Schedule).count()} 条"
        )
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


if __name__ == "__main__":
    main()
