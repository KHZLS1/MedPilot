"""离线回归测试：覆盖本次全面代码审查修复的全部关键问题。

不依赖 MySQL、Milvus 或外部 LLM，直接用临时 SQLite 与 stub 运行：
  1. AI 热配置：get_public 纯默认值、validate_values 校验、api_key 落库加密、链缓存联动失效
  2. 急症安全网：纯科普问题豁免、急性/具体患者/自伤不漏拦、「有没有胸痛」不误判为否定
  3. 临床工具：儿童退烧药单次极量封顶、eGFR 拒绝未成年人、省略单位自动识别 umol/L
  4. 智能分诊与挂号：最长优先科室归一化、急症词兜底、防重复预约、防复用已转化分诊、
     取消过期预约拒绝、剩余号源不超 total_num、取消回退分诊状态
  5. 可观测统计：emergency 计入成功率且不拉低正常问答平均耗时
  6. 线程安全：长期记忆 SQLite 跨线程并发、改写缓存并发读写
  7. LangGraph 节点：跨轮次状态重置（clarify_rounds 等）、insufficient 清理检索污染、
     transient 错误抛出以触发重试/降级
  8. 杂项：GB18030 CSV 加载、Reranker 空过滤保护、启动日志密码脱敏、登录限流桶清理

用法：
    cd backend
    python scripts/test_fixes_regression.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

# ⚠️ 必须在导入 app.* 之前配置临时 SQLite 与必需环境变量
_TMP_DIR = Path(tempfile.mkdtemp(prefix="medical_rag_fixes_reg_"))
_DB_PATH = _TMP_DIR / "regression.sqlite3"
os.environ["DATABASE_URL"] = f"sqlite:///{_DB_PATH.as_posix()}"
os.environ["LONG_TERM_MEMORY_DB_PATH"] = str(_TMP_DIR / "memory.sqlite")
os.environ["AUTH_JWT_SECRET"] = "regression-test-secret-0123456789"
os.environ.setdefault("LLM_API_KEY", "test-dummy-key")

from langchain_core.documents import Document  # noqa: E402

from app import ai_config, graph, long_term_memory, medical_tools, rag_chain, safety  # noqa: E402
from app.api import auth as api_auth  # noqa: E402
from app.data_loader import _load_csv  # noqa: E402
from app.database import Base, SessionLocal, engine  # noqa: E402
from app.main import _mask_db_url  # noqa: E402
from app.models import (  # noqa: E402
    AgentRun,
    AiSetting,
    Appointment,
    Department,
    Doctor,
    Schedule,
    TriageRecord,
    User,
)
from app.observability import run_stats  # noqa: E402
from app.query_rewriter import RewriteResult  # noqa: E402
from app.reranker import rerank_documents  # noqa: E402
from app.rewrite_cache import RewriteCache  # noqa: E402
from app.triage import (  # noqa: E402
    BookingError,
    book_appointment,
    cancel_appointment,
    normalize_department,
    parse_triage_output,
)

PASSED: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    if not condition:
        msg = f"❌ {name}" + (f" ({detail})" if detail else "")
        raise AssertionError(msg)
    PASSED.append(name)
    print(f"✅ {name}")


def _expect_raises(exc_type: type[BaseException], fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return True
    return False


# ============================================================================
# 1. AI 热配置：纯默认值 / 校验 / 加密存储 / 链缓存失效
# ============================================================================
def test_ai_config() -> None:
    Base.metadata.create_all(bind=engine)

    # 校验非法输入
    check(
        "ai_config：拒绝未知配置键",
        _expect_raises(ValueError, ai_config.validate_values, {"llm.unknown": "1"}),
    )
    check(
        "ai_config：拒绝越界温度（>2）",
        _expect_raises(ValueError, ai_config.validate_values, {"llm.temperature": "2.5"}),
    )
    check(
        "ai_config：拒绝负数温度",
        _expect_raises(ValueError, ai_config.validate_values, {"llm.temperature": "-0.1"}),
    )
    check(
        "ai_config：拒绝非数字温度",
        _expect_raises(ValueError, ai_config.validate_values, {"llm.temperature": "warm"}),
    )
    check(
        "ai_config：拒绝非法 base_url",
        _expect_raises(ValueError, ai_config.validate_values, {"llm.base_url": "ftp://bad.host"}),
    )
    check(
        "ai_config：拒绝缺少必需占位符的 prompt.medical",
        _expect_raises(
            ValueError,
            ai_config.validate_values,
            {"prompt.medical": "只有 {question}"},
        ),
    )
    check(
        "ai_config：拒绝包含未知占位符的 prompt.triage",
        _expect_raises(
            ValueError,
            ai_config.validate_values,
            {"prompt.triage": "{age}{sex}{duration}{question}{department}{context}"},
        ),
    )
    check(
        "ai_config：接受合法 prompt.triage 与双花括号 JSON 示例",
        not _expect_raises(
            ValueError,
            ai_config.validate_values,
            {
                "prompt.triage": (
                    "{age}{sex}{duration}{question}{departments}{context}"
                    ' 输出示例 {{"department": "内科"}}'
                )
            },
        ),
    )

    # 写入覆盖 + 校验密文落库 + get_public 纯默认值 + 二次保存不清空覆盖
    secret_key = "sk-regression-secret-key-9999"
    ai_config.set_values({"llm.model": "custom-model-v1", "llm.api_key": secret_key})
    db = SessionLocal()
    try:
        raw_row = db.query(AiSetting).filter(AiSetting.key == "llm.api_key").first()
        check(
            "ai_config：llm.api_key 落库已加密而非明文",
            raw_row is not None
            and raw_row.value.startswith("enc:v1:")
            and secret_key not in raw_row.value,
            f"raw={getattr(raw_row, 'value', None)!r}",
        )
    finally:
        db.close()

    check(
        "ai_config：读取 llm.api_key 自动透明解密",
        ai_config.get_value("llm.api_key") == secret_key,
    )

    pub = ai_config.get_public()
    check(
        "ai_config：get_public.defaults 返回纯默认值而非覆盖值",
        pub["defaults"]["llm.model"] == ai_config.DEFAULTS["llm.model"]
        and pub["values"].get("llm.model") == "custom-model-v1",
        f"defaults={pub['defaults'].get('llm.model')!r}, values={pub['values'].get('llm.model')!r}",
    )
    check(
        "ai_config：get_public 不回传明文密钥且标记 api_key_set",
        pub["api_key_set"] is True and secret_key not in str(pub),
    )

    # 模拟管理端仅改温度后的第二次保存（其余键原样带回）
    # 修复前因为 defaults 错等于 effective，前端会把已覆盖项误判为"等于默认"而发送空串清空
    payload = {}
    for k, default_val in pub["defaults"].items():
        shown = pub["values"].get(k) or default_val
        payload[k] = "" if shown == default_val else shown
    payload["llm.temperature"] = "0.55"
    ai_config.set_values(payload)

    check(
        "ai_config：二次保存其它项不会清空已有 llm.model 覆盖",
        ai_config.get_value("llm.model") == "custom-model-v1"
        and ai_config.get_value("llm.temperature") == "0.55",
    )

    # 链缓存联动失效
    rag_chain._PROMPT_CHAIN_CACHE[("dummy", "tpl", -1)] = object()  # type: ignore[assignment]
    v_before = ai_config.get_version()
    ai_config.set_values({"llm.temperature": "0.65"})
    v_after = ai_config.get_version()
    check(
        "ai_config：保存配置后递增版本号并清空 rag_chain 缓存",
        v_after > v_before and len(rag_chain._PROMPT_CHAIN_CACHE) == 0,
        f"v={v_before}->{v_after}, cache={len(rag_chain._PROMPT_CHAIN_CACHE)}",
    )

    # 清理测试覆盖，避免影响后续测试
    ai_config.set_values({"llm.model": "", "llm.api_key": "", "llm.temperature": ""})

    # 多厂商预设 + 自定义厂商 + 下次启动默认沿用上次使用（清缓存模拟重启）
    init_pub = ai_config.get_llm_providers_public()
    preset_ids = {p["id"] for p in init_pub["presets"]}
    check(
        "llm_providers：内置主流厂商预设完整（>=8 家）",
        {"siliconflow", "deepseek", "qwen", "zhipu", "moonshot", "volcengine", "openai", "ollama"} <= preset_ids,
        f"preset_ids={preset_ids}",
    )

    # 配置并启用 DeepSeek
    ds_key = "sk-deepseek-test-1234567890"
    res_ds = ai_config.save_llm_provider(
        "deepseek",
        base_url="https://api.deepseek.com/v1",
        model="deepseek-chat",
        temperature="0.2",
        api_key=ds_key,
        activate=True,
    )
    check(
        "llm_providers：保存并启用内置厂商后生效且密钥脱敏",
        res_ds["active_provider"] == "deepseek"
        and res_ds["active"]["model"] == "deepseek-chat"
        and res_ds["active"]["api_key_set"] is True
        and ds_key not in str(res_ds),
    )

    # 检验 llm.providers 落库密文（不含明文 key）
    db = SessionLocal()
    try:
        prow = db.query(AiSetting).filter(AiSetting.key == "llm.providers").first()
        check(
            "llm_providers：厂商档案落库已加密密钥而非明文",
            prow is not None and "enc:v1:" in prow.value and ds_key not in prow.value,
        )
    finally:
        db.close()

    # 添加自定义厂商并设为默认
    custom_key = "sk-custom-vllm-abcdef1234"
    res_custom = ai_config.save_llm_provider(
        "custom-myproxy",
        name="自建医院网关",
        description="内网测试节点",
        base_url="http://127.0.0.1:8088/v1",
        model="med-qwen-32b",
        api_key=custom_key,
        activate=True,
    )
    check(
        "llm_providers：支持添加自定义厂商并激活",
        res_custom["active_provider"] == "custom-myproxy"
        and res_custom["active"]["provider_name"] == "自建医院网关"
        and res_custom["active"]["model"] == "med-qwen-32b"
        and len(res_custom["custom_providers"]) == 1,
    )

    # 模拟服务重启（清空进程内缓存）后，默认仍为上次使用的自定义厂商
    ai_config.invalidate()
    after_restart = ai_config.get_llm_providers_public()
    check(
        "llm_providers：清空缓存（模拟重启）后自动默认上次使用的厂商与模型",
        after_restart["active_provider"] == "custom-myproxy"
        and after_restart["active"]["model"] == "med-qwen-32b"
        and ai_config.get_value("llm.base_url") == "http://127.0.0.1:8088/v1"
        and ai_config.get_value("llm.api_key") == custom_key,
    )

    # 一键切回已保存的 DeepSeek（无需重填密钥）
    res_back = ai_config.activate_llm_provider("deepseek")
    check(
        "llm_providers：一键切回已配置厂商自动恢复对应加密密钥",
        res_back["active_provider"] == "deepseek"
        and ai_config.get_value("llm.model") == "deepseek-chat"
        and ai_config.get_value("llm.api_key") == ds_key,
    )

    # 删除自定义厂商与重置 DeepSeek 清理状态
    res_del = ai_config.delete_llm_provider("custom-myproxy")
    check("llm_providers：删除自定义厂商成功", len(res_del["custom_providers"]) == 0)
    ai_config.delete_llm_provider("deepseek")


# ============================================================================
# 2. 急症安全网：科普豁免 vs 真急症不漏拦
# ============================================================================
def test_safety_educational_exempt() -> None:
    for q in (
        "脑梗怎么预防？",
        "胸痛有哪些常见原因？",
        "高血压会不会引起脑出血？",
        "高热惊厥是什么病？",
        "脑出血后遗症怎么康复？",
    ):
        check(f"安全网：纯科普问题豁免（{q}）", safety.scan_emergency(q) is None)

    for q, expected_cat in (
        ("突发胸痛怎么办", "胸痛"),
        ("我胸痛半小时了", "胸痛"),
        ("孩子高热惊厥了", "高热惊厥"),
        ("爸爸刚才突然口角歪斜", "卒中"),
        ("无明显诱因出现胸痛", "胸痛"),
        ("请问现在有没有胸痛该怎么办", "胸痛"),
    ):
        hit = safety.scan_emergency(q)
        check(
            f"安全网：真实/急性主诉正常拦截（{q} → {expected_cat}）",
            hit is not None and hit.category == expected_cat,
            f"got={hit}",
        )

    check(
        "安全网：「有没有胸痛」不误判为否定",
        not safety._is_negated("有没有胸痛", 3),
    )

    hit_self_harm = safety.scan_emergency("自杀是什么心理机制")
    check(
        "安全网：「自伤」类永不走科普豁免",
        hit_self_harm is not None and hit_self_harm.category == "自伤",
    )

    hit_strict = safety.scan_emergency("脑梗怎么预防？", allow_educational_exempt=False)
    check(
        "安全网：关闭科普豁免参数生效",
        hit_strict is not None and hit_strict.category == "卒中",
    )


# ============================================================================
# 3. 临床工具：儿童极量封顶 / eGFR 未成年拒绝 / umol/L 推断
# ============================================================================
def test_medical_tools_fixes() -> None:
    normal_aceta = medical_tools.pediatric_acetaminophen_dose(30.0)
    check(
        "工具：对乙酰氨基酚 30kg 不触发封顶",
        normal_aceta["per_dose_mg"] == (300.0, 450.0) and normal_aceta["capped"] is False,
    )
    capped_aceta = medical_tools.pediatric_acetaminophen_dose(60.0)
    check(
        "工具：对乙酰氨基酚 60kg 单次极量封顶 (500, 650) mg",
        capped_aceta["per_dose_mg"] == (500.0, 650.0)
        and capped_aceta["capped"] is True
        and "2000" in capped_aceta["max_per_day"],
        f"got={capped_aceta}",
    )

    normal_ibu = medical_tools.pediatric_ibuprofen_dose(20.0)
    check(
        "工具：布洛芬 20kg 不触发封顶",
        normal_ibu["per_dose_mg"] == (100.0, 200.0) and normal_ibu["capped"] is False,
    )
    capped_ibu = medical_tools.pediatric_ibuprofen_dose(60.0)
    check(
        "工具：布洛芬 60kg 单次极量封顶 (300, 400) mg",
        capped_ibu["per_dose_mg"] == (300.0, 400.0)
        and capped_ibu["capped"] is True
        and "1200" in capped_ibu["max_per_day"],
        f"got={capped_ibu}",
    )

    check(
        "工具：eGFR 拒绝未成年人（age=12）",
        _expect_raises(ValueError, medical_tools.egfr_ckd_epi, 0.8, 12, "male"),
    )
    check(
        "工具：肌酐中文单位「微摩尔/升」可换算",
        abs(medical_tools.creatinine_to_mg_dl(88.4, "微摩尔/升") - 1.0) < 0.01,
    )

    inferred = medical_tools.run_tool("egfr", {"creatinine": 200, "age": 70, "sex": "male"})
    check(
        "工具：eGFR 省略单位且数值 >20 自动按 μmol/L 换算",
        inferred is not None
        and inferred["data"]["inferred_umol"] is True
        and 25.0 < inferred["data"]["egfr"] < 40.0
        and "μmol/L" in inferred["summary"],
        f"got={inferred}",
    )


# ============================================================================
# 4. 智能分诊与预约挂号事务/边界校验
# ============================================================================
def test_triage_and_booking_fixes() -> None:
    check(
        "分诊：normalize_department 最长优先匹配（肾内科 优先于 内科）",
        normalize_department("建议挂肾内科", {"内科", "肾内科"}) == "肾内科",
    )

    parsed_urgent = parse_triage_output(
        '{"department": "内科", "confidence": 0.8, "urgency": "invalid", "reason": "发热"}',
        {"内科"},
        question="持续高热两天不退",
    )
    check(
        "分诊：parse_triage_output 利用 question 兜底识别 urgent",
        parsed_urgent is not None and parsed_urgent["urgency"] == "urgent",
        f"got={parsed_urgent}",
    )

    db = SessionLocal()
    try:
        user = User(username="reg_booking_user", password_hash="!test!", role="user")
        db.add(user)
        dept = Department(name="肾内科", description="肾脏专科")
        db.add(dept)
        db.flush()

        doc = Doctor(
            department_id=dept.id,
            name="王主任",
            title="主任医师",
            specialty="肾病",
            fee=30,
            active=True,
        )
        db.add(doc)
        db.flush()

        future_sched_1 = Schedule(
            doctor_id=doc.id,
            work_date=date.today() + timedelta(days=1),
            period="上午",
            total_num=2,
            remain_num=2,
            version=0,
        )
        future_sched_2 = Schedule(
            doctor_id=doc.id,
            work_date=date.today() + timedelta(days=2),
            period="下午",
            total_num=2,
            remain_num=2,
            version=0,
        )
        past_sched = Schedule(
            doctor_id=doc.id,
            work_date=date.today() - timedelta(days=1),
            period="上午",
            total_num=2,
            remain_num=1,
            version=0,
        )
        db.add_all([future_sched_1, future_sched_2, past_sched])
        db.flush()

        triage_rec = TriageRecord(
            user_id=user.id,
            question="下肢浮肿一周",
            department="肾内科",
            status="open",
        )
        db.add(triage_rec)
        db.commit()

        # 正常预约并绑定分诊
        appt = book_appointment(db, user.id, future_sched_1.id, triage_id=triage_rec.id)
        db.refresh(future_sched_1)
        db.refresh(triage_rec)
        check(
            "挂号：预约扣号且分诊记录原子转化为 converted",
            future_sched_1.remain_num == 1
            and triage_rec.status == "converted"
            and triage_rec.appointment_id == appt["id"],
        )

        # 同一用户重复预约同一排班
        check(
            "挂号：拒绝同一用户重复预约同一排班",
            _expect_raises(BookingError, book_appointment, db, user.id, future_sched_1.id),
        )

        # 复用已转化分诊记录预约其它排班
        check(
            "挂号：拒绝复用已转化（converted）的分诊记录",
            _expect_raises(
                BookingError,
                book_appointment,
                db,
                user.id,
                future_sched_2.id,
                triage_rec.id,
            ),
        )

        # 取消预约：恢复余号并回退分诊记录为 open
        cancel_appointment(db, user.id, appt["id"])
        db.refresh(future_sched_1)
        db.refresh(triage_rec)
        check(
            "挂号：取消预约恢复余号且回退分诊记录为 open",
            future_sched_1.remain_num == 2
            and triage_rec.status == "open"
            and triage_rec.appointment_id is None,
        )

        # 取消时 remain_num 不会超过 total_num
        dirty_appt = Appointment(
            user_id=user.id,
            schedule_id=future_sched_2.id,
            doctor_name=doc.name,
            department_name=dept.name,
            work_date=future_sched_2.work_date,
            period=future_sched_2.period,
            fee=doc.fee,
            status="booked",
        )
        db.add(dirty_appt)
        future_sched_2.remain_num = future_sched_2.total_num  # 模拟边界已满
        db.commit()
        cancel_appointment(db, user.id, dirty_appt.id)
        db.refresh(future_sched_2)
        check(
            "挂号：取消预约不会使 remain_num 超过 total_num",
            future_sched_2.remain_num <= future_sched_2.total_num,
            f"remain={future_sched_2.remain_num}, total={future_sched_2.total_num}",
        )

        # 拒绝取消过去日期的预约
        past_appt = Appointment(
            user_id=user.id,
            schedule_id=past_sched.id,
            doctor_name=doc.name,
            department_name=dept.name,
            work_date=past_sched.work_date,
            period=past_sched.period,
            fee=doc.fee,
            status="booked",
        )
        db.add(past_appt)
        db.commit()
        check(
            "挂号：拒绝取消过期排班的预约",
            _expect_raises(BookingError, cancel_appointment, db, user.id, past_appt.id),
        )
    finally:
        db.close()


# ============================================================================
# 5. 可观测统计：emergency 计入成功率但不稀释正常耗时均值
# ============================================================================
def test_observability_emergency_rate() -> None:
    db = SessionLocal()
    try:
        db.add_all(
            [
                AgentRun(kind="chat", status="ok", elapsed_ms=1000, model="m1"),
                AgentRun(kind="chat", status="emergency", elapsed_ms=10, model="safety_rule"),
                AgentRun(kind="chat", status="error", elapsed_ms=500, model="m1"),
            ]
        )
        db.commit()

        stats = run_stats(days=7)
        check(
            "统计：emergency 计入 success_rate（2/3）",
            stats["total"] == 3
            and stats["ok"] == 2
            and stats["by_status"].get("ok") == 1
            and stats["by_status"].get("emergency") == 1
            and stats["by_status"].get("error") == 1
            and stats["success_rate"] == round(2 / 3, 3),
            f"got={stats}",
        )
        check(
            "统计：avg_elapsed_ms 仅按 ok 样本计算（不受 10ms 急症短路稀释）",
            stats["avg_elapsed_ms"] == 1000,
            f"avg={stats['avg_elapsed_ms']}",
        )
    finally:
        db.close()


# ============================================================================
# 6. 线程安全：长期记忆 SQLite 与改写缓存并发读写
# ============================================================================
def test_thread_safety() -> None:
    mem_db = _TMP_DIR / "ltm_mt.sqlite3"
    orig_store = long_term_memory._store
    orig_conn = long_term_memory._conn
    orig_path = long_term_memory.settings.long_term_memory_db_path
    errors: list[Exception] = []
    try:
        long_term_memory._store = None
        long_term_memory._conn = None
        long_term_memory.settings.long_term_memory_db_path = str(mem_db)
        # 在主线程建立单例连接，模拟后端生命周期，再在多个工作线程并发访问
        long_term_memory.get_store()

        def _mem_worker(tid: int) -> None:
            try:
                for i in range(8):
                    long_term_memory.remember(1, "history", f"高血压记录-{tid}-{i}")
                    items = long_term_memory.recall_items(1)
                    assert isinstance(items, list)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=_mem_worker, args=(t,)) for t in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        if long_term_memory._conn is not None:
            long_term_memory._conn.close()
        long_term_memory._store = orig_store
        long_term_memory._conn = orig_conn
        long_term_memory.settings.long_term_memory_db_path = orig_path

    check("并发：long_term_memory SQLite 跨线程读写无异常", not errors, f"errors={errors}")

    cache_path = _TMP_DIR / "rewrite_cache_mt.json"
    rc = RewriteCache(cache_path, fingerprint="fp-mt", max_entries=64)
    rc_errors: list[Exception] = []

    def _rc_worker(tid: int) -> None:
        try:
            for i in range(10):
                q = f"问题-{tid}-{i}"
                rc.put("single", "", q, f"改写-{tid}-{i}")
                hit = rc.get("single", "", q)
                assert hit is not None
        except Exception as e:
            rc_errors.append(e)

    rthreads = [threading.Thread(target=_rc_worker, args=(t,)) for t in range(4)]
    for t in rthreads:
        t.start()
    for t in rthreads:
        t.join()
    check("并发：RewriteCache 多线程读写落盘无异常", not rc_errors, f"errors={rc_errors}")


# ============================================================================
# 7. LangGraph 节点：跨轮次状态重置 / insufficient 清理 / transient 触发重试
# ============================================================================
def test_graph_fixes() -> None:
    # 跨轮次重置 clarify_rounds / dialogue_act / review_outcome
    res = graph.node_classify_intent(
        {
            "question": "高血压怎么吃药？",
            "history": [],
            "clarify_rounds": 1,
            "dialogue_act": "greeting",
            "review_outcome": "fail",
            "trace": [],
        }
    )
    check(
        "图状态：node_classify_intent 重置 clarify_rounds/dialogue_act/review_outcome",
        res.get("clarify_rounds") == 0
        and res.get("dialogue_act") == ""
        and res.get("review_outcome") == "",
        f"got={res}",
    )

    # insufficient 分支清理检索文档与 sources，但保留工具计算上下文
    class _FakeGradeChain:
        def invoke(self, _inp):
            return '{"verdict": "insufficient", "reason": "不相关"}'

    fake_doc = Document(page_content="无关的检索内容", metadata={"title": "无关文档"})
    orig_grade_enabled = graph.settings.evidence_grade_enabled
    try:
        graph.settings.evidence_grade_enabled = True
        with patch.object(rag_chain, "get_evidence_grade_chain", return_value=_FakeGradeChain()):
            grade_res = graph.node_grade(
                {
                    "question": "帮我算一下 BMI",
                    "dialogue_act": "new_question",
                    "evidence_state": "strong",
                    "docs": [fake_doc],
                    "sources": [{"title": "无关文档"}],
                    "context": "[工具计算结果]\nBMI = 22.5\n\n---\n无关的检索内容",
                    "tool_result": {"tool": "bmi", "text": "[工具计算结果]\nBMI = 22.5", "data": {}},
                    "trace": [],
                }
            )
    finally:
        graph.settings.evidence_grade_enabled = orig_grade_enabled
    check(
        "图状态：grade=insufficient 清空 docs/sources 并仅保留工具结果上下文",
        grade_res.get("grade", {}).get("verdict") == "insufficient"
        and grade_res.get("evidence_state") == "none"
        and grade_res.get("docs") == []
        and grade_res.get("sources") == []
        and grade_res.get("context") == "[工具计算结果]\nBMI = 22.5",
        f"got={grade_res}",
    )

    # node_rewrite 遇到 transient=True 抛出异常，以便 LangGraph RetryPolicy 与降级处理器接管
    with patch.object(
        graph,
        "rewrite_for_retrieval",
        return_value=RewriteResult(
            query="原始问题",
            degraded=True,
            reason="llm_error",
            transient=True,
        ),
    ):
        check(
            "图可靠性：node_rewrite 对 transient 异常抛出以触发重试/降级",
            _expect_raises(
                RuntimeError,
                graph.node_rewrite,
                {
                    "question": "原始问题",
                    "history": [("u", "a")],
                    "trace": [],
                },
            ),
        )


# ============================================================================
# 8. 杂项：GB18030 CSV / Reranker 空过滤 / DB 脱敏 / 密码策略与限流清理
# ============================================================================
def test_misc_fixes() -> None:
    csv_path = _TMP_DIR / "gbk_sample.csv"
    csv_path.write_bytes("科室,标题,问题,回答\r\n内科,高血压,高血压怎么办,按医嘱服药\r\n".encode("gb18030"))
    docs = _load_csv(csv_path)
    check(
        "数据加载：GB18030 编码中文 CSV 正常读取",
        len(docs) == 1 and "高血压" in docs[0].page_content,
        f"docs={docs}",
    )

    filtered = rerank_documents(
        "高血压",
        [Document(page_content="内容", metadata={"department": "内科"})],
        department_filter="骨科",
    )
    check("精排：department_filter 过滤后为空列表时不报错", filtered == [])

    masked = _mask_db_url("mysql+pymysql://root:SuperSecret123@127.0.0.1:3306/medical_rag")
    check(
        "日志脱敏：_mask_db_url 隐藏数据库密码",
        "SuperSecret123" not in masked and "root:***@127.0.0.1:3306/medical_rag" in masked,
        f"masked={masked}",
    )

    check("认证：密码最小长度策略 >= 6", api_auth._MIN_PASSWORD_CHARS >= 6)
    with api_auth._login_lock:
        api_auth._login_attempts["expired-user"] = [0.0]
        api_auth._prune_login_attempts_locked(now=999999.0)
        pruned = "expired-user" not in api_auth._login_attempts
    check("认证：限流桶自动清理过期键", pruned)

    # 推理思考流：ReasoningChatOpenAI 保留 delta.reasoning_content + <think> 分片拆分
    from langchain_core.messages import AIMessageChunk
    from app.llm import ReasoningChatOpenAI

    rc_client = ReasoningChatOpenAI(model="deepseek-r1", api_key="test-key", base_url="https://api.example.com/v1")
    gen_chunk = rc_client._convert_chunk_to_generation_chunk(
        {"choices": [{"delta": {"role": "assistant", "content": "", "reasoning_content": "先分析症状"}}]},
        AIMessageChunk,
        None,
    )
    check(
        "流式思考：ReasoningChatOpenAI 保留 delta.reasoning_content",
        gen_chunk is not None
        and gen_chunk.message.additional_kwargs.get("reasoning_content") == "先分析症状",
        f"got={getattr(gen_chunk, 'message', None)}",
    )

    splitter = graph._ThinkStreamSplitter()
    events = []
    for piece in ["<thi", "nk>一步", "分析</th", "ink>\n\n最终", "回答"]:
        events.extend(splitter.feed(piece))
    events.extend(splitter.flush())
    got_reasoning = "".join(t for k, t in events if k == "reasoning")
    got_token = "".join(t for k, t in events if k == "token")
    check(
        "流式思考：_ThinkStreamSplitter 跨分片零丢字拆分 <think> 与正文",
        got_reasoning == "一步分析" and got_token == "最终回答",
        f"r={got_reasoning!r}, t={got_token!r}",
    )


def test_profile_and_multimodal():
    import io
    import zipfile
    from PIL import Image
    from app import patient_profile as pp
    from app import graph
    from app import ai_config
    from app.api import multimodal as mm

    # 1. 患者健康档案：保存/读取/BMI 格式化/多用户严格隔离/清空
    saved = pp.save_profile(
        "u-profile-a",
        {
            "age": 48,
            "sex": "男",
            "height_cm": 175,
            "weight_kg": 76.5,
            "chronic_conditions": ["高血压", "高脂血症", "高血压"],
            "allergies": ["青霉素类"],
            "medications": "氨氯地平 5mg 每日一次",
            "other_history": "父亲有冠心病史",
        },
    )
    check(
        "健康档案：保存成功且慢病标签去重",
        saved["age"] == 48 and saved["sex"] == "男" and saved["chronic_conditions"] == ["高血压", "高脂血症"],
        str(saved),
    )
    other_user = pp.get_profile("u-profile-b")
    check(
        "健康档案：按登录用户严格隔离（B 读不到 A 的档案）",
        not pp.has_profile_data(other_user) and other_user["age"] is None,
        str(other_user),
    )
    prompt_str = pp.format_profile_for_prompt(saved)
    check(
        "健康档案：Prompt 格式化包含年龄/性别/BMI/慢病/过敏/用药",
        "48岁" in prompt_str
        and "男" in prompt_str
        and "BMI 25.0" in prompt_str
        and "高血压" in prompt_str
        and "青霉素类" in prompt_str
        and "氨氯地平" in prompt_str,
        prompt_str,
    )
    pp.clear_profile("u-profile-a")
    check(
        "健康档案：清空后不再有档案数据",
        not pp.has_profile_data(pp.get_profile("u-profile-a")),
    )

    # 2. 多模态报告与图片解析：GB18030 TXT / DOCX XML 兜底 / PIL 缩放 / SenseVoice 标签清理
    gbk_bytes = "体检报告：空腹血糖 7.4 mmol/L（偏高）\r\n血压 142/92 mmHg".encode("gb18030")
    txt_out, _ = mm.extract_text_from_document("体检.txt", gbk_bytes)
    check("多模态文档：支持 GB18030 编码中文 TXT 解析", "空腹血糖 7.4" in txt_out, txt_out)

    docx_buf = io.BytesIO()
    with zipfile.ZipFile(docx_buf, "w") as zf:
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>白细胞计数 WBC 12.8 偏高</w:t></w:r></w:p></w:body></w:document>",
        )
    docx_out, _ = mm.extract_text_from_document("血常规.docx", docx_buf.getvalue())
    check("多模态文档：DOCX 解析准确提取正文", "WBC 12.8" in docx_out, docx_out)

    img_buf = io.BytesIO()
    Image.new("RGBA", (2200, 1100), (240, 245, 250, 255)).save(img_buf, format="PNG")
    vlm_url, thumb_url, orig_w, orig_h = mm.prepare_image_for_vision(img_buf.getvalue())
    check(
        "多模态图片：RGBA 自动铺白底转 JPEG 并生成缩略图",
        vlm_url.startswith("data:image/jpeg;base64,")
        and thumb_url.startswith("data:image/jpeg;base64,")
        and (orig_w, orig_h) == (2200, 1100),
    )

    cleaned_asr = mm.clean_asr_transcript("<|zh|><|NEUTRAL|><|Speech|><|woitn|>我这两天咳嗽发烧三十八度五")
    check("语音转写：正确剔除 SenseVoice 控制标签", cleaned_asr == "我这两天咳嗽发烧三十八度五", cleaned_asr)

    # 3. 厂商视觉与 ASR 能力解析
    sf_preset = ai_config.PRESET_BY_ID["siliconflow"]
    check(
        "厂商预设：硅基流动默认配置了可用视觉与 ASR 模型",
        bool(sf_preset.get("vision_model")) and bool(sf_preset.get("asr_model")),
        str(sf_preset),
    )

    # 4. 图路由与上下文注入：上传报告后短问题不误判为闲聊、无库资料时仍走 generate
    intent_res = graph.node_classify_intent({
        "question": "好的帮我看看",
        "attachment_context": "WBC 12.8 偏高",
    })
    check("图意图门：附带医疗报告时强制走 medical", intent_res.get("intent") == "medical", str(intent_res))

    route_res = graph._route_after_retrieval(
        {
            "dialogue_act": "new_question",
            "evidence_state": "none",
            "attachment_context": "空腹血糖 7.8 mmol/L",
        },
        clarify_ok=True,
    )
    check("图路由：无库资料但有上传报告时放行 generate 解读", route_res == "generate", route_res)

    stmt = graph._build_user_statement(
        [{"role": "user", "content": "头晕两天"}],
        patient_profile="性别：男；年龄：48岁；既往慢病：高血压",
        attachment_context="血压 150/95 mmHg",
    )
    check(
        "用户情况组装：正确注入健康档案与本轮上传报告摘要",
        "48岁" in stmt and "高血压" in stmt and "150/95" in stmt and "头晕两天" in stmt,
        stmt,
    )


def test_advanced_features():
    import pymupdf
    from app import ai_config, lab_trends, medical_tools as mt, models, rate_limit, triage
    from app.api import conversations as api_conv, multimodal as mm

    # 1. 体检指标抽取 + 纵向趋势存储 + 多用户隔离
    sample_report = (
        "体检检验报告\n血压 146/94 mmHg\n空腹血糖 7.2 mmol/L 偏高\n"
        "糖化血红蛋白 HbA1c 6.9%\n血肌酐 118 μmol/L ↑\n白细胞计数 WBC 11.4 ×10^9/L\n"
    )
    detected = lab_trends.extract_lab_metrics(sample_report)
    det_map = {m["key"]: m for m in detected}
    check(
        "化验指标抽取：准确解析血压/血糖/糖化/肌酐/白细胞与高低状态",
        det_map.get("sbp", {}).get("value") == 146.0
        and det_map.get("dbp", {}).get("value") == 94.0
        and det_map.get("fbg", {}).get("status") == "high"
        and det_map.get("hba1c", {}).get("value") == 6.9
        and det_map.get("cr", {}).get("status") == "high"
        and det_map.get("wbc", {}).get("status") == "high",
        str(det_map),
    )
    lab_trends.add_lab_record("u-lab-a", [{"key": "fbg", "value": 6.4}], recorded_at="2026-01-10", source_name="1月复查")
    lab_trends.add_lab_record("u-lab-a", [{"key": "fbg", "value": 7.2}], recorded_at="2026-03-10", source_name="3月复查")
    trends_a = lab_trends.list_lab_trends("u-lab-a")
    trends_b = lab_trends.list_lab_trends("u-lab-b")
    fbg_series = next((s for s in trends_a["series"] if s["key"] == "fbg"), None)
    check(
        "化验趋势：正确计算差值 delta 并严格按用户隔离",
        fbg_series is not None
        and len(fbg_series["points"]) == 2
        and fbg_series["delta"] == 0.8
        and len(trends_b["series"]) == 0,
        f"a={fbg_series}, b={trends_b['series']}",
    )

    # 2. 长报告智能分块召回：20000字长报告末尾异常项不被截断丢失
    boring_pages = "\n\n".join(f"[第 {i} 页]\n常规体检项目均未见明显异常，心肺听诊清，腹部平软。" * 12 for i in range(1, 25))
    late_abnormal = "\n\n[第 26 页 · 总结结论]\n异常提示：甲状腺右叶实性结节 TI-RADS 4A 类，建议超声复查；空腹血糖 7.8 mmol/L 偏高 ↑。"
    long_report = boring_pages + late_abnormal
    selected = mm.select_relevant_attachment_chunks(long_report, "我的甲状腺结节需要注意什么", max_chars=3600)
    check(
        "长报告分块召回：从超长报告尾部精准召回异常结论与提问相关段落",
        "TI-RADS 4A" in selected and len(selected) <= 3900,
        f"len={len(selected)}",
    )

    # 3. 扫描型 PDF 用 PyMuPDF 渲染页面为 JPEG 字节
    pdf_doc = pymupdf.open()
    page = pdf_doc.new_page(width=400, height=300)
    page.draw_rect(pymupdf.Rect(20, 20, 380, 280), color=(0.1, 0.4, 0.7))
    pdf_bytes = pdf_doc.tobytes()
    pdf_doc.close()
    imgs, total_p = mm.render_pdf_pages_as_images(pdf_bytes, max_pages=2)
    check(
        "扫描件 PDF：PyMuPDF 正常渲染页面为 JPEG 图片流",
        total_p == 1 and len(imgs) == 1 and imgs[0][:2] == b"\xff\xd8",
    )

    # 4. 临床计算器新增公式：血压分级 & HbA1c ↔ eAG
    bp_crisis = mt.classify_blood_pressure(186, 114)
    bp_normal = mt.classify_blood_pressure(116, 74)
    a1c_res = mt.hba1c_to_eag(7.0)
    check(
        "临床计算器：血压分级识别危急高值与正常血压",
        bp_crisis["level"] == "danger" and bool(bp_crisis["warning"]) and bp_normal["level"] == "ok",
        f"crisis={bp_crisis}, normal={bp_normal}",
    )
    check(
        "临床计算器：HbA1c=7.0% 准确换算 eAG ≈ 8.56 mmol/L",
        abs(a1c_res["eag_mmol_l"] - 8.56) < 0.05,
        str(a1c_res),
    )

    # 5. 排班自动滚动续期（幂等补齐未来 7 天号源）
    db = SessionLocal()
    try:
        added_first = triage.ensure_upcoming_schedules(db, days=7)
        added_second = triage.ensure_upcoming_schedules(db, days=7)
        summary = triage.list_upcoming_schedule_summary(db, days=7)
        check(
            "排班续期：首次补齐未来 7 天排班，二次调用严格幂等（新增 0）",
            added_first > 0 and added_second == 0 and summary["total_slots"] >= added_first,
            f"first={added_first}, second={added_second}, total={summary['total_slots']}",
        )

        # 6. ChatMessage.meta 思考过程/用时持久化序列化
        u = db.query(models.User).first()
        conv = models.Conversation(title="元测试", user_id=u.id)
        db.add(conv)
        db.flush()
        msg = models.ChatMessage(
            conversation_id=conv.id,
            role="assistant",
            content="测试回复",
            meta={"reasoning": "推理链条", "elapsed_ms": 2345, "rewrite": "改写检索词"},
        )
        db.add(msg)
        db.commit()
        db.refresh(msg)
        dto = api_conv._message_to_dict(msg)
        check(
            "消息元数据：ChatMessage.meta 落库与序列化完整保留思考过程和耗时",
            dto.get("meta", {}).get("reasoning") == "推理链条"
            and dto.get("meta", {}).get("elapsed_ms") == 2345,
            str(dto),
        )
    finally:
        db.close()

    # 7. 跨厂商多模态自动复用 + 普通用户个人模型隔离（不污染全局默认）
    ai_config.save_llm_provider(
        "siliconflow",
        base_url="https://api.siliconflow.cn/v1",
        model="deepseek-ai/DeepSeek-V3",
        api_key="sk-sf-global-key-9999",
        activate=True,
        is_admin=True,
    )
    ai_config.save_llm_provider(
        "deepseek",
        base_url="https://api.deepseek.com/v1",
        model="deepseek-chat",
        api_key="sk-ds-global-key-8888",
        activate=True,
        is_admin=True,
    )
    vlm_d = ai_config.resolve_vision_detail()
    asr_d = ai_config.resolve_asr_detail()
    check(
        "跨厂商混搭：主模型切至 DeepSeek 官方时，视觉与语音自动复用已配置的硅基流动",
        vlm_d["supported"]
        and vlm_d["provider_id"] == "siliconflow"
        and asr_d["supported"]
        and asr_d["provider_id"] == "siliconflow",
        f"vlm={vlm_d}, asr={asr_d}",
    )

    ai_config.save_llm_provider(
        "qwen",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model="qwen-max",
        api_key="sk-personal-qwen-7777",
        activate=True,
        user_id="user-99",
        is_admin=False,
    )
    global_model = ai_config.get_value("llm.model")
    with ai_config.use_user_llm_context("user-99"):
        personal_model = ai_config.get_value("llm.model")
    with ai_config.use_user_llm_context("user-100"):
        other_user_model = ai_config.get_value("llm.model")
    check(
        "多用户模型隔离：普通用户切换个人模型不影响全局默认与其他用户",
        global_model == "deepseek-chat"
        and personal_model == "qwen-max"
        and other_user_model == "deepseek-chat",
        f"global={global_model}, u99={personal_model}, u100={other_user_model}",
    )
    ai_config.reset_user_llm_overrides("user-99")

    # 8. 滑动窗口接口限流器
    lim = rate_limit.SlidingWindowLimiter(window_sec=60.0)
    ok1, _ = lim.allow("k1", 2)
    ok2, _ = lim.allow("k1", 2)
    ok3, retry_s = lim.allow("k1", 2)
    check("接口限流器：超过窗口配额后准确拒绝并给出 Retry-After", ok1 and ok2 and (not ok3) and retry_s >= 1)


def main() -> int:
    import shutil

    try:
        test_ai_config()
        test_safety_educational_exempt()
        test_medical_tools_fixes()
        test_triage_and_booking_fixes()
        test_observability_emergency_rate()
        test_thread_safety()
        test_graph_fixes()
        test_misc_fixes()
        test_profile_and_multimodal()
        test_advanced_features()
    finally:
        engine.dispose()
        try:
            long_term_memory.reset_store()
        except Exception:
            pass
        shutil.rmtree(_TMP_DIR, ignore_errors=True)
    print(f"\n全部通过：{len(PASSED)}/{len(PASSED)} 项回归断言")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
