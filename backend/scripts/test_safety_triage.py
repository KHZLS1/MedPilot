"""离线测试：急症规则 / 分诊解析 / 预约乐观锁。

不依赖 MySQL、不依赖 Milvus、不调 LLM：
  · 规则与解析是纯函数；
  · 预约测试用临时 sqlite 文件（导入 app 前先改写 DATABASE_URL）。

用法：
    cd backend
    python scripts/test_safety_triage.py
"""
import os
import sys
import tempfile
from datetime import date
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

# ⚠️ 必须在导入 app.config / app.database 之前设置：engine 在导入期按此建连
_DB_PATH = Path(tempfile.gettempdir()) / "medical_rag_test_triage.sqlite3"
if _DB_PATH.exists():
    _DB_PATH.unlink()
os.environ["DATABASE_URL"] = f"sqlite:///{_DB_PATH.as_posix()}"
os.environ.setdefault("AUTH_JWT_SECRET", "test-secret-0123456789abcdef")

from sqlalchemy import update  # noqa: E402

from app.database import Base, SessionLocal, engine  # noqa: E402
from app.models import Department, Doctor, Schedule, User  # noqa: E402
from app.safety import build_emergency_answer, scan_emergency  # noqa: E402
from app.triage import (  # noqa: E402
    BookingError,
    book_appointment,
    cancel_appointment,
    parse_triage_output,
    rule_departments,
)

PASSED: list[str] = []


def check(name: str, condition: bool) -> None:
    if not condition:
        raise AssertionError(f"❌ {name}")
    PASSED.append(name)
    print(f"✅ {name}")


def test_safety() -> None:
    hit = scan_emergency("突发胸痛伴大汗，持续二十分钟")
    check("急症：胸痛命中", hit is not None and hit.category == "胸痛")
    check("急症：回答包含 120", hit is not None and "120" in build_emergency_answer(hit))

    check("否定窗口：没有胸痛不判急症", scan_emergency("我没有胸痛，只是有点咳嗽") is None)
    check("否定窗口：否认意识不清", scan_emergency("否认意识不清") is None)
    check(
        "不误判：无明显诱因出现胸痛仍是急症",
        (lambda h: h is not None and h.category == "胸痛")(
            scan_emergency("无明显诱因出现胸痛3小时")
        ),
    )
    check("普通症状不误报", scan_emergency("这两天有点咳嗽，嗓子干") is None)
    check(
        "高热惊厥命中",
        (lambda h: h is not None and h.category == "高热惊厥")(
            scan_emergency("孩子高热惊厥了")
        ),
    )


def test_rules_and_parse() -> None:
    dept, candidates = rule_departments("咳嗽咳痰三天，伴气喘")
    check("规则：呼吸系统症状 → 呼吸科", dept == "呼吸科" and "呼吸科" in candidates)

    child_dept, _ = rule_departments("发烧咳嗽", age=5)
    check("规则：儿童加权 → 儿科其他", child_dept == "儿科其他")

    raw = """```json
    {"department": "呼吸科", "confidence": 1.5, "urgency": "routine",
     "reason": "咳嗽咳痰", "symptoms": ["咳嗽", "咳痰"]}
    ```"""
    parsed = parse_triage_output(raw, {"呼吸科", "消化科"})
    check("解析：剥代码块并 clamp 置信度", parsed is not None and parsed["confidence"] == 1.0)
    check("解析：症状抽取", parsed is not None and parsed["symptoms"] == ["咳嗽", "咳痰"])

    bad = '{"department": "不存在的科室", "confidence": 0.9}'
    check("解析：非法科室返回 None", parse_triage_output(bad, {"呼吸科"}) is None)
    check("解析：非 JSON 返回 None", parse_triage_output("我觉得是呼吸科", {"呼吸科"}) is None)


def _seed_booking_fixture() -> tuple[int, int, int]:
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.username == "triage_tester").first()
        if not user:
            user = User(username="triage_tester", password_hash="!test!", role="user")
            db.add(user)
            db.flush()

        dept = Department(name="呼吸科", description="测试科室")
        db.add(dept)
        db.flush()
        doctor = Doctor(
            department_id=dept.id, name="测试医生", title="主治医师",
            specialty="呼吸", fee=20, active=True,
        )
        db.add(doctor)
        db.flush()
        schedule = Schedule(
            doctor_id=doctor.id, work_date=date.today(),
            period="上午", total_num=1, remain_num=1, version=0,
        )
        db.add(schedule)
        db.commit()
        return user.id, dept.id, schedule.id
    finally:
        db.close()


def test_booking() -> None:
    user_id, _dept_id, schedule_id = _seed_booking_fixture()

    db = SessionLocal()
    try:
        appointment = book_appointment(db, user_id, schedule_id)
        check("预约：成功创建 booked 记录", appointment["status"] == "booked")

        schedule = db.query(Schedule).filter(Schedule.id == schedule_id).first()
        check("预约：余号 -1、version +1", schedule.remain_num == 0 and schedule.version == 1)

        # 超卖防线一：业务守卫（remain_num <= 0）
        try:
            book_appointment(db, user_id, schedule_id)
            check("预约：满号必须失败", False)
        except BookingError:
            check("预约：满号必须失败", True)

        # 超卖防线二：乐观锁。用过期 version 执行同一条 UPDATE，必须 0 行
        stale = db.execute(
            update(Schedule)
            .where(
                Schedule.id == schedule_id,
                Schedule.remain_num > 0,
                Schedule.version == 0,
            )
            .values(remain_num=Schedule.remain_num - 1, version=Schedule.version + 1)
        )
        check("预约：过期 version 的更新影响 0 行", stale.rowcount == 0)

        cancelled = cancel_appointment(db, user_id, appointment["id"])
        check("取消：状态变为 cancelled", cancelled["status"] == "cancelled")

        schedule = db.query(Schedule).filter(Schedule.id == schedule_id).first()
        check("取消：余号恢复为 1", schedule.remain_num == 1)

        try:
            cancel_appointment(db, user_id, appointment["id"])
            check("取消：重复取消必须失败", False)
        except BookingError:
            check("取消：重复取消必须失败", True)
    finally:
        db.close()


def main() -> None:
    try:
        test_safety()
        test_rules_and_parse()
        test_booking()
    finally:
        engine.dispose()
        if _DB_PATH.exists():
            _DB_PATH.unlink()
    print(f"\n全部通过：{len(PASSED)} 项")


if __name__ == "__main__":
    main()
