<div align="center">

# 🩺 中文医疗知识问答与就医导航助手

**Evidence-Based Clinical RAG · Multimodal Medical Report Analysis · Smart Triage Platform**

基于 **LangGraph + FastAPI + Milvus 2.5 + React 18** 构建的生产级多轮循证医疗问答与智能就医导航工作台。  
依托 **60.5 万+ 清洗后中文医学对话语料**，融合混合检索、交叉编码精排、多模态化验单解读、语音问诊、个人健康档案趋势追踪与智能分诊挂号闭环。

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.2-1C3C3C?logo=langchain&logoColor=white)](https://langchain-ai.github.io/langgraph/)
[![Milvus](https://img.shields.io/badge/Milvus-2.5%20Hybrid-00A1EA?logo=milvus&logoColor=white)](https://milvus.io/)
[![React](https://img.shields.io/badge/React-18%20%2B%20TypeScript-61DAFB?logo=react&logoColor=111)](https://react.dev/)
[![MySQL](https://img.shields.io/badge/MySQL-8.0%20%2B%20Alembic-4479A1?logo=mysql&logoColor=white)](https://www.mysql.com/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)

[核心特性](#-核心特性) · [界面预览](#-界面预览) · [系统架构](#-系统架构) · [工程设计亮点](#-工程设计亮点) · [快速开始](#-快速开始) · [接口总览](#-接口总览) · [测试与评估](#-测试与评估) · [安全与声明](#-医疗安全与免责声明)

</div>

---

## ✨ 核心特性

| 模块 | 核心能力 |
| :--- | :--- |
| **🔍 循证问答与思考透明** | Milvus 服务端 BM25 + BGE 稠密向量双路混合召回 + Cross-Encoder 精排；实时 SSE 流式推送**深度思考过程**（兼容 `reasoning_content` 与 `<think>` 标签）、**本轮回答用时**、**检索轨迹**与 `[1][2]` 可点击溯源角标，并持久化到历史会话。 |
| **🧠 策略驱动多轮对话** | 基于 LangGraph 状态图与对话行为策略矩阵，精准区分新问题 / 指代追问 / 寒暄确认；证据不足时不硬答，通过 `interrupt()` 挂起主动追问补充症状；忠实性校验自动剥除越界引用编号。 |
| **📋 健康档案与指标趋势** | 按账号私有存储年龄、性别、身高体重（自动算 BMI）、既往慢病史、过敏史与长期用药，全链路自动注入问答与分诊；内置 **14 项化验指标自动抽取**与带临床参考色带的 **SVG 趋势曲线**。 |
| **📎 医疗报告与图片解读** | 支持 `.pdf`（含 **PyMuPDF 扫描版 PDF 自动转图 OCR**）、`.docx`、`.txt`/`.csv` 及化验单/患处图片拖拽与 `Ctrl+V` 粘贴上传；超长体检报告按**异常指标密度 + 提问相关性**智能分块召回。 |
| **🎙️ 语音输入与朗读播报** | **双模中文语音输入**：优先 Web Audio 16kHz PCM WAV 调用云端 ASR（如 SenseVoiceSmall / Whisper），无云端 ASR 时自动降级浏览器 Web Speech API；助手回答支持一键**中文语音朗读（TTS）**。 |
| **🏥 智能分诊与就医导航** | 支持从对话一键带入主诉与档案发起科室推荐与紧急度评估；内置乐观锁防超卖预约挂号、**未来 7 天排班自动滚动续期**、**高德/百度附近三甲医院与急诊导航**以及 **SOAP 门诊预问诊小结**导出。 |
| **🧮 确定性临床计算器** | 零 LLM 纯代码循证公式工具箱：中国成人 BMI、CKD-EPI 2021 eGFR 肾功能分期、儿童对乙酰氨基酚/布洛芬按体重安全封顶剂量、中国指南成人血压分级、HbA1c ↔ eAG 平均血糖换算，结果可一键带入问诊。 |
| **🔌 多厂商模型配置中心** | 内置 **8 家主流厂商预设**（硅基流动 / DeepSeek / 阿里通义 / 智谱 / Kimi / 火山方舟 / OpenAI / 本地 Ollama）+ 自定义 OpenAI 兼容接口；支持**跨厂商视觉/语音能力自动复用**、Fernet 密钥加密落库、**管理员全局默认 + 普通用户个人私有覆盖**。 |
| **🛡️ 安全网与运维大屏** | 高危急症（胸痛、卒中、呼吸困难、大出血等）秒级确定性拦截并触发 120 急救指引（含科普问答豁免防误杀）；全路由 Fail-Closed JWT 鉴权、滑动窗口接口限流、运行观测/排班/用户管理控制台与五屏展厅数据大屏（`#/screen`）。 |

---

## 🖼️ 界面预览

### 循证问诊工作台（主界面）

<div align="center">
  <img src="docs/screenshots/02-chat-workspace.png" alt="循证问诊工作台：实时思考过程、本轮用时、可点击溯源角标与右侧证据链" width="100%" />
  <br />
  <sub>实时 SSE 流式思考与本轮用时 · <code>[1]–[5]</code> 可点击出处溯源 · 自动注入个人健康档案与用药禁忌提醒 · 右侧 60.5 万+ 医学语料证据链</sub>
</div>

<br />

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/screenshots/03-profile-trends.png" alt="健康档案与 14 项化验指标 SVG 趋势曲线" width="100%" />
      <br />
      <b>健康档案与化验指标趋势</b><br />
      <sub>账号私有健康档案 + 14 项关键化验指标自动归档与临床参考色带 SVG 趋势图，支持一键带入问诊分析</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/screenshots/04-smart-triage.png" alt="智能分诊、高德百度附近医院导航与排班号源预约" width="100%" />
      <br />
      <b>智能分诊、医院导航与排班预约</b><br />
      <sub>融合主诉与既往病史输出推荐科室、紧急度与置信度，联动高德/百度附近医院导航与 7 天滚动号源预约</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/screenshots/05-llm-config.png" alt="多厂商大模型配置中心与跨厂商多模态能力混搭" width="100%" />
      <br />
      <b>多厂商模型中心与跨厂商多模态混搭</b><br />
      <sub>内置 8 家主流云端/本地模型预设与 Fernet 密钥加密；支持纯文本主模型跨厂商复用视觉 OCR 与云端语音</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/screenshots/06-calculator.png" alt="零大模型误差确定性临床计算工具箱" width="100%" />
      <br />
      <b>确定性临床计算工具箱</b><br />
      <sub>纯代码循证计算 BMI / CKD-EPI 2021 eGFR / 儿童退热剂量 / 血压分级 / HbA1c，结果一键带入问诊</sub>
    </td>
  </tr>
</table>

<details>
<summary><b>📸 展开查看：登录与项目能力展示门户</b></summary>
<br />
<div align="center">
  <img src="docs/screenshots/01-login.png" alt="登录与项目能力展示门户" width="92%" />
  <br />
  <sub>实时探测后端 Milvus 知识库在线条数（605,268 条），内置账号注册/登录与核心能力导览</sub>
</div>
</details>

---

## 🏗 系统架构

<div align="center">
  <img src="docs/architecture.png" alt="中文医疗知识问答与就医导航助手 · 系统架构图" width="100%" />
  <br />
  <sub>架构图源文件：<a href="docs/architecture.drawio">docs/architecture.drawio</a>（可使用 draw.io 直接打开二次编辑）</sub>
</div>

---

## 🧠 工程设计亮点

### 1. 对话行为策略矩阵

在查询改写同一次 LLM 调用中零延迟产出 `dialogue_act` 与跨轮 `focus_entity`，由 [dialogue_policy.py](backend/app/dialogue_policy.py) 统一裁决检索与回复路径：

| 行为类型 | 是否检索 | 检索与精排用词 | 证据充足 | 证据不足 | 焦点实体 |
| :--- | :---: | :--- | :--- | :--- | :---: |
| `new_question` | ✅ | **原始问题**（弃用改写） | `MEDICAL`（溯源 + 声明） | `interrupt()` 追问 → `INSUFFICIENT` | 更新 |
| `followup` | ✅ | **改写问题**（补全指代） | `MEDICAL`（溯源 + 声明） | `interrupt()` 追问 → `INSUFFICIENT` | 更新 |
| `ack` / `chitchat` | ❌ | 跳过检索 | `CHAT`（简短自然回应） | 同左 | 保持 |

> [!TIP]
> **为什么故意“不对称”？** 离线评测实测表明：自足问题改写后召回反而下降（无改写 `Hit@5 = 0.92 / MRR = 0.9067` vs 改写后 `0.70 ~ 0.82`）；而指代追问（「它有什么副作用」）必须依赖改写补全才能命中精排。策略矩阵由此兼顾了两类场景精度。

<br />

### 2. 多模态医疗报告与长文本异常召回

面向扫描版体检报告、化验单截图与超长病历，构建三段式解析与召回管线：

| 处理阶段 | 核心机制 | 解决痛点 |
| :--- | :--- | :--- |
| **扫描件自动 OCR** | 先由 `pypdf` 抽文本；有效字数 `< 25` 时自动用 `PyMuPDF`（~144 DPI）转图并交视觉模型逐页识别 | 避免纯图片扫描 PDF 解析为空白 |
| **长报告异常优先** | 支持最高 40,000 字提取；注入前按异常信号（`偏高/偏低/↑/↓/阳性/结节/结论`）+ 提问相关性分块召回 | 防止数十页体检报告尾部关键异常被截断 |
| **指标自动沉淀** | 确定性正则抽取血压、血糖、HbA1c、血脂、肝肾功等 **14 项指标**，一键归档至私有 SVG 趋势图 | 化验单一次性对话升级为长期健康追踪 |

<br />

### 3. 节点级容错、忠实性校验与防卡死防线

把检索、精排、流式生成和离线加载全部纳入确定性防护，避免单点抖动拖垮整轮问诊：

| 防线模块 | 实现方式 | 保障效果 |
| :--- | :--- | :--- |
| **节点重试与降级** | 辅助节点按 `RetryPolicy` 重试，耗尽后由 `error_handler` 返回 `Command(goto=...)` 平滑降级；流式节点禁重试并走 `correction` 整段替换 | 改写/检索异常不断链，生成异常不拼残句 |
| **L1 引用防伪造** | `node_ground_check` 确定性剥除越界引用 `[n]`；回答自陈「资料未提供」时自动剥除全部引用角标 | 杜绝幻觉编号与“答不上来却挂出处” |
| **双端 SSE 看门狗** | 后端 90s（`_watchdog_iter`）+ 前端 105s 空闲断流检测 | 精准掐断假死连接，不误杀慢速正常输出 |
| **离线模型加载** | [app/\_\_init\_\_.py](backend/app/__init__.py) 在最早期注入 `HF_HUB_OFFLINE=1` 并映射本地快照路径 | 国内无代理环境零 `SSLEOFError` 启动 |

<br />

### 4. 多厂商模型中心与多用户权限治理

- **8 家内置厂商 + 自定义接口**：覆盖硅基流动、DeepSeek、通义千问、智谱、Kimi、火山方舟、OpenAI、Ollama，支持草稿直测连通性与 Fernet 加密落库。
- **跨厂商多模态混搭**：主问诊切到纯文本模型（如 DeepSeek 官方）时，图片解读与云端语音可自动或指定复用另一已配置厂商（如硅基流动 `Qwen3-VL` + `SenseVoiceSmall`）。
- **租户级配置隔离**：管理员维护全局默认配置（MySQL `ai_settings`），普通用户通过请求级 `ContextVar` 与作用域链缓存拥有独立模型覆盖，互不干扰。

---

## 🛠 技术栈

| 层级 | 核心技术与选型 |
| :--- | :--- |
| **前端** | React 18 · TypeScript · Vite 5 · Web Audio API（16kHz PCM WAV）· Web Speech API（ASR/TTS）· 原生 SVG 趋势图 |
| **后端 API** | FastAPI · Uvicorn · Pydantic v2 · `sse-starlette` · SQLAlchemy 2 · Alembic |
| **Agent 编排** | LangGraph 1.2（状态图、子图契约、Checkpointer、SqliteStore）· LangChain OpenAI |
| **检索与模型** | Milvus 2.5（服务端 BM25 Function + 稠密向量 `hybrid_search`）· `BAAI/bge-large-zh-v1.5` · `BAAI/bge-reranker-v2-m3` |
| **文档与多模态** | `pypdf` · `docx2txt` · `PyMuPDF` · `Pillow` · OpenAI 兼容 Vision & Audio Transcription API |
| **安全与存储** | MySQL 8 · SQLite · `bcrypt` · `PyJWT (HS256)` · `cryptography.fernet` · 滑动窗口限流 |
| **工程化** | GitHub Actions CI · Ruff · Docker & Docker Compose · Nginx（SSE 无缓冲反向代理） |

---

## 📁 项目结构

```text
.
├── .github/workflows/ci.yml        # GitHub Actions：离线测试矩阵 + Ruff 静态检查 + 前端构建
├── docker-compose.yml              # 一键容器化编排（MySQL + Milvus + Backend + Frontend）
├── docs/
│   ├── architecture.drawio         # 系统架构图 draw.io 可编辑源文件
│   ├── architecture.png            # 2x 高清架构图（README 渲染用）
│   └── screenshots/                # 界面预览高清截图（6 张 16:10 宽屏实拍）
├── pyproject.toml                  # 统一项目元数据与依赖声明
├── backend/
│   ├── Dockerfile
│   ├── .env.example                # 完整环境变量配置模板
│   ├── requirements.txt            # 后端精确依赖清单
│   ├── alembic/versions/           # MySQL Schema 唯一真源迁移历史
│   ├── data/                       # 冻结评估测试集、对抗集与基线（原始语料已 .gitignore）
│   ├── app/
│   │   ├── __init__.py             # HuggingFace 离线环境变量最早注入点
│   │   ├── main.py                 # FastAPI 主入口、SSE 流式问答、看门狗与路由挂载
│   │   ├── config.py               # Pydantic 配置与本地 HF 快照路径解析
│   │   ├── graph.py                # LangGraph 状态图、检索子图、澄清中断与节点降级
│   │   ├── dialogue_policy.py      # 对话行为 × 证据状态策略决策表
│   │   ├── vectorstore.py          # Milvus 2.5 原生混合检索与向量写入
│   │   ├── reranker.py             # Cross-Encoder 精排、去重与科室过滤
│   │   ├── rag_chain.py            # 三条生成链、热配置缓存与引用校验
│   │   ├── llm.py                  # ReasoningChatOpenAI（保留推理流）与主/辅客户端预算
│   │   ├── ai_config.py            # 多厂商配置、Fernet 加密、跨厂商混搭与个人覆盖隔离
│   │   ├── safety.py               # 急症 120 安全网（含科普豁免）
│   │   ├── triage.py               # 智能分诊、乐观锁预约挂号与 7 天排班自动续期
│   │   ├── medical_tools.py        # 确定性临床公式（BMI/eGFR/儿童剂量/血压/HbA1c）
│   │   ├── patient_profile.py      # 按用户隔离的结构化健康档案
│   │   ├── lab_trends.py           # 14 项化验指标抽取与纵向趋势存储
│   │   ├── rate_limit.py           # 滑动窗口接口限流器
│   │   ├── auth.py                 # Fail-Closed JWT 鉴权与管理员守卫
│   │   ├── observability.py        # Agent 运行观测与转化率统计
│   │   ├── agents/source_router.py # 知识来源路由（公共医学库 / 上传文档）
│   │   └── api/                    # auth / conversations / feedback / triage / llm_config /
│   │                               # multimodal / patient_profile / lab_trends / tools /
│   │                               # documents / stats / ai_admin
│   └── scripts/                    # 数据清洗、Milvus 入库、分诊初始化、评测与全套自动化测试
└── frontend/
    ├── Dockerfile
    ├── nginx.conf                  # 生产 SPA 与 SSE 无缓冲代理配置
    └── src/
        ├── main.tsx                # 顶层鉴权门户与 #/screen 数据大屏分流
        ├── App.tsx                 # 工作台外壳与跨模块联动状态管理
        ├── api/                    # client / chat / triage / stats 统一请求封装
        ├── hooks/useVoiceInput.ts  # 16kHz WAV 云端 ASR + 浏览器 Web Speech 双模 Hook
        └── components/             # Login / Rail / Chat / EvidencePanel / Triage /
                                    # PatientProfileSheet / CalculatorSheet / CaseSummaryModal /
                                    # AiConfigPanel / RunsPanel / DocumentPanel / FeedbackPanel /
                                    # ChangePasswordModal / Screen
```

---

## 🚀 快速开始

> [!IMPORTANT]
> **首次部署必看（知识库语料与本地模型）**
> 1. **拉取语料并导入 Milvus**：本仓库不包含原始 358 MB 语料，全新 Milvus 实例默认为空库（0 条医学资料）。请从公开仓库 [Toyhom/Chinese-medical-dialogue-data](https://github.com/Toyhom/Chinese-medical-dialogue-data) 拉取数据集至仓库根目录：
>    ```bash
>    git clone https://github.com/Toyhom/Chinese-medical-dialogue-data.git Chinese-medical-dialogue-data-master
>    ```
>    （也可在 GitHub 页面点击 **Code → Download ZIP** 解压至仓库根目录的 `Chinese-medical-dialogue-data-master/`），然后执行下方入库步骤写入 Milvus。
> 2. **本地检索模型**：系统默认开启 `HF_HUB_OFFLINE=1` 避免国内直连 HuggingFace 超时。**首次运行/入库前**需临时设置 `HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0`（国内可附加 `HF_ENDPOINT=https://hf-mirror.com`）自动缓存一次 `BAAI/bge-large-zh-v1.5` 与 `BAAI/bge-reranker-v2-m3`；若机器无独立 GPU，请在 `backend/.env` 中设置 `RERANKER_DEVICE=cpu`。

### 方式一：Docker Compose 一键部署（推荐）

```bash
# 1. 复制并配置环境变量（务必填写 LLM_API_KEY、至少 16 位的 AUTH_JWT_SECRET；无 GPU 设 RERANKER_DEVICE=cpu）
cp backend/.env.example backend/.env
python -c "import secrets; print('AUTH_JWT_SECRET=' + secrets.token_urlsafe(48))"

# 2. 启动 MySQL + Milvus + 后端（自动执行 Alembic 迁移）+ 前端 Nginx
docker compose up -d --build

# 3. 初始化分诊科室/医生排班并创建管理员账号
docker compose exec backend python scripts/seed_triage.py
docker compose exec backend python scripts/create_user.py --username admin --role admin

# 4. 拉取医学语料并导入 Milvus（必填，否则知识库为 0 条）
git clone https://github.com/Toyhom/Chinese-medical-dialogue-data.git Chinese-medical-dialogue-data-master
# 将 Data_数据/ 下各科室 .csv 复制到 backend/uploads/ 后执行清洗与入库
docker compose exec backend python scripts/clean_data.py --split-by-dept
# 首次入库需允许下载 BGE 模型；--limit 500 为每科室 500 条快速体验，去掉即全量 ~60.5 万条
docker compose exec -e HF_HUB_OFFLINE=0 -e TRANSFORMERS_OFFLINE=0 -e HF_ENDPOINT=https://hf-mirror.com \
  backend python scripts/ingest.py --cleaned --limit 500
```

> 提示：`docker-compose.yml` 已将 Milvus 端口 `19530` 暴露到宿主机，也可以直接在宿主机（尤其是配备独立 GPU 的环境）按下方「本地开发环境 -> 导入医学知识库」命令向容器内 Milvus 写入数据。

启动完成后访问：
- 前端工作台：`http://localhost:8080`
- 后端 Swagger API 文档：`http://localhost:8000/docs`
- 展厅数据大屏：`http://localhost:8080/#/screen`

---

### 方式二：本地开发环境启动

#### 环境要求
- Python `3.11+` · Node.js `18+` · MySQL `8.0+` · Milvus `2.5+`（需支持服务端 BM25 Function）

#### 1. 配置后端环境与数据库

```bash
cd backend
pip install -r requirements.txt
cp .env.example .env
# 编辑 backend/.env：填写 DATABASE_URL、LLM_API_KEY、AUTH_JWT_SECRET（无 GPU 设 RERANKER_DEVICE=cpu）
```

初始化数据库、分诊基础数据与管理员账号：

```bash
# 建表并同步 Alembic 迁移到最新版本
python -m alembic upgrade head

# 初始化科室、医生及未来 7 天排班（服务启动后也会自动滚动续期）
python scripts/seed_triage.py

# 创建管理员账号（普通用户可直接在前端登录页注册）
python scripts/create_user.py --username admin --role admin
```

#### 2. 拉取语料并导入医学知识库（Milvus）

在**仓库根目录**从 [Toyhom/Chinese-medical-dialogue-data](https://github.com/Toyhom/Chinese-medical-dialogue-data) 拉取公开中文医疗对话数据集（默认路径为 `Chinese-medical-dialogue-data-master/Data_数据`，与 `backend/app/config.py` 中 `MEDICAL_DATA_DIR` 一致）：

```bash
# 在仓库根目录拉取数据集（或在 GitHub 页面 Download ZIP 解压到同名目录）
git clone https://github.com/Toyhom/Chinese-medical-dialogue-data.git Chinese-medical-dialogue-data-master
```

然后任选以下一种方式写入 Milvus（首次运行若本地未缓存 BGE 模型，请先设置 `HF_HUB_OFFLINE=0` 与 `TRANSFORMERS_OFFLINE=0`，国内可加 `HF_ENDPOINT=https://hf-mirror.com`）：

```bash
cd backend

# 方式 A：快速体验 — 直接读取 ../Chinese-medical-dialogue-data-master/Data_数据 入库（每科室 500 条）
python scripts/ingest.py --limit 500

# 方式 B：生产推荐 — 将 Data_数据 下各科室 .csv 放入 backend/uploads/，先清洗去重再按科室入库
python scripts/clean_data.py --split-by-dept
python scripts/ingest.py --cleaned --limit 500   # 去掉 --limit 即全量 ~60.5 万条入库
```

#### 3. 启动前后端服务

```bash
# 终端 1：启动后端（http://127.0.0.1:8000）
cd backend
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

# 终端 2：启动前端（http://localhost:5173）
cd frontend
npm install
npm run dev
```

---

## 📡 接口总览

除 `/api/health`、`/api/auth/register`、`/api/auth/login` 与 OpenAPI 文档外，其余 **51 条业务路由全部采用路由器级 Fail-Closed 鉴权守卫**（未登录统一返回 `401`，越权访问他人资源统一返回 `404` 防枚举）。

| 分组 | 代表端点 | 权限 | 说明 |
| :--- | :--- | :---: | :--- |
| **健康探活** | `GET /api/health` | 公开 | 实时探测后端与 Milvus 集合状态及向量总条数 |
| **账号鉴权** | `POST /api/auth/register` · `login` · `GET /me` · `POST /change-password` | 公开 / 登录 | bcrypt 哈希、JWT Bearer、登录防爆破限流、修改密码 |
| **流式问诊** | `POST /api/chat` · `GET/POST/PUT/DELETE /api/conversations` | 登录 | SSE 流式思考/正文/溯源/追问、历史 `meta` 持久化、会话管理 |
| **多模态能力** | `POST /api/chat/attachments` · `POST /api/chat/transcribe` | 登录 | 报告解析、扫描 PDF OCR、图片视觉识别、指标提取、语音转文字 |
| **档案与趋势** | `GET/PUT/DELETE /api/profile` · `GET/POST/DELETE /api/labs/metrics` | 登录 | 个人健康档案（含 BMI）与 14 项化验指标纵向趋势 |
| **临床计算器** | `POST /api/tools/calculate` | 登录 | BMI / eGFR / 儿童退烧药剂量 / 血压分级 / HbA1c 换算 |
| **分诊与挂号** | `GET /api/triage/options` · `POST /api/triage` · `GET/POST/DELETE /api/appointments` | 登录 | 智能分诊、乐观锁预约挂号、取消释放号源 |
| **模型中心** | `GET/POST/PUT/DELETE /api/llm/providers` · `PUT /multimodal` · `POST /test` | 登录 | 8 家内置与自定义厂商、跨厂商多模态绑定、连通性测试、个人隔离 |
| **反馈闭环** | `POST/DELETE /api/feedback` · `GET /api/feedback/stats` | 登录 / 管理员 | 回答赞踩与纠错提交、管理员差评看板 |
| **运维管理** | `GET/PUT /api/admin/ai-config` · `runs` · `users` · `schedules` · `/api/stats/overview` | 管理员 | Prompt 热配置、运行观测、排班滚动续期、用户角色管理、数据大屏 |

---

## ⚙️ 关键配置项速查

完整模板见 [backend/.env.example](backend/.env.example)：

| 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL` | 硅基流动 / `DeepSeek-V4-Flash` | 默认大模型网关与模型（亦可在前端在线切换） |
| `AUTH_JWT_SECRET` | **必填（≥16 字符）** | JWT 签名与库中大模型 API Key 对称加密主密钥 |
| `DATABASE_URL` | MySQL 8 连接串 | 业务库连接地址（支持 Alembic 迁移管理） |
| `MILVUS_HOST` / `MILVUS_PORT` | `localhost` / `19530` | Milvus 2.5 混合检索引擎地址 |
| `BM25_WEIGHT` / `VECTOR_WEIGHT` | `0.3` / `0.7` | 混合召回权重（`tuned_weights.json` 优先） |
| `RERANK_SCORE_THRESHOLD` | `0.30` | 相关性闸门阈值，低于此值触发追问或兜底 |
| `EMERGENCY_GATE_ENABLED` | `true` | 急症 120 安全网开关（含科普语义豁免） |
| `API_RATE_LIMIT_PER_MIN` | `40` | 单账号每分钟大模型/多模态接口限流配额（`0` 关闭） |
| `EVIDENCE_GRADE_ENABLED` / `TOOL_NODE_ENABLED` / `LONG_TERM_MEMORY_ENABLED` | `false` | 可选图增强节点开关（按需启用，均遵循 fail-open） |

---

## 🧪 测试与评估

项目通过 GitHub Actions CI（[.github/workflows/ci.yml](.github/workflows/ci.yml)）在每次 Push / PR 自动运行离线测试、Ruff 缺陷检查与前端构建。

### 离线测试与回归验证（零外部依赖，无需 Milvus / MySQL / LLM Key）

```bash
cd backend

# 核心回归套件（87 项断言：热配置加密、安全网豁免、临床公式、多模态解析、长报告分块、跨厂商隔离等）
python scripts/test_fixes_regression.py

# LangGraph 可靠性、子图契约、人工澄清、忠实性校验与焦点实体
python scripts/test_node_reliability.py
python scripts/test_clarify_flow.py
python scripts/test_groundedness.py
python scripts/test_focus_entity.py
python scripts/test_safety_triage.py
python scripts/test_sse_idle.py
```

### 全栈鉴权与代码质量检查

```bash
# 51 条路由鉴权守卫、401/403/404 越权隔离与 bcrypt 边界校验（需 MySQL）
cd backend && python scripts/test_auth.py

# 后端静态缺陷检查（语法与未定义/未使用导入）
ruff check --select E9,F backend/app

# 前端 TypeScript 类型检查与生产构建
cd frontend && npm run build
```

### RAG 检索质量离线评估

```bash
cd backend
python scripts/eval_rag.py --mode hybrid_rerank
python scripts/eval_dialogue.py
```

---

## ⚠️ 医疗安全与免责声明

1. 本项目定位为**循证医学知识检索与预问诊辅助导航工具**，所有回答、报告解读、临床公式计算与分诊建议均基于公开医学资料与大语言模型辅助生成，**仅供参考，不能替代执业医师的面对面诊断、检查与处方**。
2. 涉及突发胸痛、呼吸困难、意识障碍、卒中先兆、大出血等危急重症时，请立即拨打 **120** 或前往就近医院急诊科，切勿因在线咨询延误救治。
3. 严禁将包含真实密钥的 `backend/.env` 或患者隐私数据提交至公开仓库；生产环境公网部署建议配合 HTTPS、反代网关与定期数据库备份。

---

<div align="center">
<sub>如果这个项目对你有帮助，欢迎点亮 ⭐ Star 支持！</sub>
</div>
