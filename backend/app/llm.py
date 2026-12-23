"""LLM 客户端封装

通过硅基流动 (SiliconFlow) 的 OpenAI 兼容接口调用模型。
默认模型由 config.llm_model 指定（.env 里 LLM_MODEL 可覆盖）。
- 当前: deepseek-ai/DeepSeek-V4-Flash
- 其他模型: 可调用 get_llm(model="...") 覆盖
- 温度: 默认 0.3；**查询改写走 0.0**（见 get_llm 的 temperature 参数）

两类客户端，**不要混用**（阶段六 P1）：
- `get_llm()`    生成用：流式、长超时（`llm_timeout_sec`）。
- `get_aux_llm()` 判断/抽取用：非流式、短超时（`llm_aux_timeout_sec`）、不重试。
  改写 / 来源路由 / ④分级 / ⑤工具判定 / ⑦记忆抽取 / L2核查 都走它。
  这六条**全部 fail-open**，所以短超时是纯收益：超时即降级，不会变成新故障。
"""
from functools import lru_cache

from langchain_openai import ChatOpenAI


class ReasoningChatOpenAI(ChatOpenAI):
    """兼容推理模型（DeepSeek-R1/V4、Qwen3、QwQ 等）的 ChatOpenAI 子类。

    langchain-openai 默认的 `_convert_delta_to_message_chunk` 会丢弃 OpenAI 兼容
    扩展字段 `delta.reasoning_content` / `delta.reasoning`，导致推理模型在思考阶段
    产出大量空块，前端长时间空白且无法展示思考过程。这里在流式转换处显式保留它。
    """

    def _convert_chunk_to_generation_chunk(
        self,
        chunk: dict,
        default_chunk_class: type,
        base_generation_info: dict | None,
    ):
        gen_chunk = super()._convert_chunk_to_generation_chunk(
            chunk, default_chunk_class, base_generation_info
        )
        if gen_chunk is None:
            return None
        choices = chunk.get("choices") or chunk.get("chunk", {}).get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            if reasoning:
                gen_chunk.message.additional_kwargs["reasoning_content"] = str(reasoning)
        return gen_chunk

from .ai_config import get_value
from .config import settings

# 默认温度。评估指标不可复现的根因就是这个 0.3 —— 改写每跑一次关键词选择就可能不同
# （同一份代码连跑两次 hit_rate 差 4 题）。需要可复现的调用方应显式传 temperature=0。
DEFAULT_TEMPERATURE = 0.3


def _cfg(key: str, fallback: str) -> str:
    """读取热配置；失败（库没起/表未迁移）一律回退 env 值。

    热配置是"锦上添花"，绝不能让它变成问答链路的故障点 —— 与 ai_config
    内部的 fail-open 同一纪律。
    """
    try:
        return get_value(key, fallback) or fallback
    except Exception:
        return fallback


def _cfg_temperature(fallback: float) -> float:
    raw = _cfg("llm.temperature", "")
    if not raw:
        return fallback
    try:
        return float(raw)
    except (TypeError, ValueError):
        return fallback


@lru_cache(maxsize=32)
def _build_llm(
    model: str,
    temperature: float,
    timeout: float,
    max_retries: int,
    max_tokens: int,
    streaming: bool,
    base_url: str,
    api_key: str,
) -> ChatOpenAI:
    """真正的构造点。**只接受具体值**，默认值补全在外层 get_llm/get_aux_llm 做。

    ⚠️ 缓存键是全部参数。凡是会影响构造结果的值都必须进签名，否则改了配置仍会拿到
    旧客户端，而且**不报错**。两个已经踩过的例子：
    - `timeout`：它是本项目**唯一真正生效的超时**（节点级 `TimeoutPolicy` 在 sync
      节点上会被 langgraph 直接拒绝，见 config 的说明），漏进键就调不动预算。
    - `base_url` / `api_key`：P2 把辅助调用指到另一个 provider（或本地 vLLM）时，
      漏进键会静默拿到主模型的客户端 —— 配置写了、日志也看不出问题。
    """
    if not api_key:
        raise RuntimeError(
            "未配置 LLM_API_KEY，请在 backend/.env 中填入你的 Key"
        )
    return ReasoningChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        streaming=streaming,
        max_tokens=max_tokens,
        timeout=timeout,      # 单次请求上限
        max_retries=max_retries,
    )


def get_llm(
    model: str | None = None,
    temperature: float | None = None,
    *,
    timeout: float | None = None,
    max_retries: int | None = None,
    max_tokens: int | None = None,
    streaming: bool = True,
) -> ChatOpenAI:
    """返回**生成用** LLM 客户端（流式、长超时）

    Args:
        model: 模型名，默认取 settings.llm_model
        temperature: 采样温度，默认 DEFAULT_TEMPERATURE(0.3)。
                     关键词抽取/结构化输出这类任务应传 0.0，否则结果不可复现。
        timeout: 默认 settings.llm_timeout_sec。辅助调用请改用 get_aux_llm。

    ⚠️ 缓存键归一化必须在本函数里做，不能直接把 lru_cache 套在公开签名上 ——
    `get_llm()` 与 `get_llm(None)` 生成的缓存键不同，会白白多造几个客户端实例。
    所以这里先把 None 补成具体值，再交给 _build_llm。
    """
    return _build_llm(
        model or _cfg("llm.model", settings.llm_model),
        _cfg_temperature(DEFAULT_TEMPERATURE) if temperature is None else temperature,
        settings.llm_timeout_sec if timeout is None else timeout,
        1 if max_retries is None else max_retries,  # 生成沿用原来的"失败重试 1 次"
        4096 if max_tokens is None else max_tokens,
        streaming,
        _cfg("llm.base_url", settings.llm_base_url),
        _cfg("llm.api_key", settings.llm_api_key),
    )


def get_aux_llm(temperature: float | None = None, *, timeout: float | None = None) -> ChatOpenAI:
    """返回**辅助判断用** LLM 客户端（非流式、短超时、不重试）

    用于改写 / 来源路由 / ④证据分级 / ⑤工具判定 / ⑦记忆抽取 / L2忠实性核查。
    这些调用的产物都是几十字的 JSON 或一个分类标签，且**失败即降级**，
    所以这里给的是"只等一小会儿"的预算，而不是生成的 180s。

    Args:
        temperature: 默认 DEFAULT_TEMPERATURE。分类/抽取类任务应传 0.0。
        timeout: 覆盖 `llm_aux_timeout_sec`。⑦ 记忆抽取用更短的
                 `llm_memory_timeout_sec`（它挡着 sources 与 message_id）。
    """
    main_base_url = _cfg("llm.base_url", settings.llm_base_url)
    main_api_key = _cfg("llm.api_key", settings.llm_api_key)
    return _build_llm(
        _cfg("llm.aux_model", settings.llm_aux_model) or _cfg("llm.model", settings.llm_model),
        _cfg_temperature(DEFAULT_TEMPERATURE) if temperature is None else temperature,
        settings.llm_aux_timeout_sec if timeout is None else timeout,
        settings.llm_aux_max_retries,
        settings.llm_aux_max_tokens,
        False,  # 辅助调用不需要打字机效果，省掉 SSE 解析开销
        settings.llm_aux_base_url or main_base_url,
        settings.llm_aux_api_key or main_api_key,
    )