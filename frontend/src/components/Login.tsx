import { useEffect, useState } from 'react'
import Icon, { type IconName } from './Icon'
import { checkHealth, type HealthResponse } from '../api/chat'
import { login, register, type AuthUser } from '../api/client'

interface FeatureCard {
  icon: IconName
  title: string
  desc: string
}

const CAPABILITIES: FeatureCard[] = [
  {
    icon: 'link',
    title: '循证回答与思考透明',
    desc: 'BM25 + 向量混合召回与精排，逐条标注 [1][2] 出处，实时展示思考过程与原文依据。',
  },
  {
    icon: 'clipboard',
    title: '健康档案与病史联动',
    desc: '按账号保存年龄、性别、BMI、慢病史、过敏史与长期用药，问答与用药建议自动避忌。',
  },
  {
    icon: 'image',
    title: '医疗报告与图片解读',
    desc: '支持 PDF / Word / TXT 及化验单截图拖拽、粘贴上传，视觉大模型提取关键异常指标。',
  },
  {
    icon: 'mic',
    title: '双模中文语音问诊',
    desc: '支持云端中文语音转写与浏览器实时语音自动兜底，说话即可描述症状与发起分诊。',
  },
  {
    icon: 'stethoscope',
    title: '智能分诊与门诊小结',
    desc: '结合主诉评估紧急度、推荐科室并匹配医生排班，一键导出 SOAP 门诊预问诊小结。',
  },
  {
    icon: 'shield',
    title: '急症安全网与多模型切换',
    desc: '高危急症秒级触发 120 预警；证据不足先追问不硬答，内置 8+ 主流与自定义模型厂商。',
  },
]

const WORKFLOW_STEPS = [
  { num: '01', label: '建档 · 语音 / 上传报告' },
  { num: '02', label: '混合检索与精排' },
  { num: '03', label: '流式思考 · 逐条溯源' },
  { num: '04', label: '门诊小结 · 智能分诊' },
]

const THEME_KEY = 'medical-rag.theme'

/**
 * 登录 / 注册门户页（左侧项目介绍展示 + 右侧账号登录/注册）。
 *
 * 保留完整的账号隔离与鉴权体系，同时在登录前清晰呈现系统的医学知识库规模、
 * 核心能力矩阵与循证流程，让首次访问即可直观了解项目定位。
 */
export default function Login({ onAuthed }: { onAuthed: (user: AuthUser) => void }) {
  const [mode, setMode] = useState<'login' | 'register'>('login')
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [busy, setBusy] = useState(false)
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [theme, setTheme] = useState<'light' | 'dark'>(() =>
    document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light',
  )

  useEffect(() => {
    let alive = true
    checkHealth()
      .then((res) => {
        if (alive) setHealth(res)
      })
      .catch(() => {
        /* 介绍页状态徽章为锦上添花，离线时静默回退静态文案 */
      })
    return () => {
      alive = false
    }
  }, [])

  function toggleTheme() {
    const next = theme === 'light' ? 'dark' : 'light'
    setTheme(next)
    document.documentElement.dataset.theme = next
    localStorage.setItem(THEME_KEY, next)
  }

  function switchMode(next: 'login' | 'register') {
    setMode(next)
    setError('')
    setNotice('')
  }

  async function onSubmit(e: React.FormEvent) {
    e.preventDefault()
    if (busy) return
    setError('')
    setNotice('')
    setBusy(true)
    try {
      if (mode === 'login') {
        const user = await login(username.trim(), password)
        onAuthed(user)
      } else {
        const created = await register(username.trim(), password)
        setMode('login')
        setPassword('')
        setNotice(`账号「${created.username}」已创建，请登录。`)
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : '请求失败，请稍后重试')
    } finally {
      setBusy(false)
    }
  }

  const liveRows =
    health?.milvus_ok && typeof health.milvus_rows === 'number' && health.milvus_rows > 0
      ? health.milvus_rows
      : null

  return (
    <div className="gate gate-portal">
      <button
        type="button"
        className="btn btn-icon gate-theme-btn"
        title={theme === 'light' ? '切换到深色主题' : '切换到浅色主题'}
        aria-label={theme === 'light' ? '切换到深色主题' : '切换到浅色主题'}
        onClick={toggleTheme}
      >
        <Icon name={theme === 'light' ? 'moon' : 'sun'} size="sm" />
      </button>

      <div className="gate-shell">
        {/* 左侧：项目介绍与核心能力展示 */}
        <section className="gate-showcase" aria-label="项目介绍">
          <div className="gate-showcase-top">
            <div className="gate-brand">
              <span className="gate-mark">
                <Icon name="pulse" />
              </span>
              <span className="gate-brand-text">
                <strong>中文医疗知识问答与就医导航助手</strong>
                <span>Evidence-Based Clinical RAG & Smart Triage</span>
              </span>
            </div>

            <span className={`gate-status-pill${liveRows ? ' is-live' : ''}`}>
              <span className="gate-status-dot" />
              {liveRows
                ? `知识库在线 · ${liveRows.toLocaleString('zh-CN')} 条医学资料`
                : '循证医学知识引擎 · LangGraph'}
            </span>
          </div>

          <div className="gate-hero">
            <h1>
              有据可查的<span>中文医疗问答</span>
              <br />
              与智能就医导航工作台
            </h1>
            <p>
              面向个人健康咨询与门诊预问诊场景，融合混合检索、精排溯源与多模态大模型，
              支持文字、语音、医疗报告及化验单图片输入，让每一条医学参考都有出处、不硬答。
            </p>
          </div>

          <div className="gate-metrics">
            <div className="gate-metric">
              <strong>{liveRows ? `${Math.floor(liveRows / 10000)}万+` : '60万+'}</strong>
              <span>公开医学问答知识库</span>
            </div>
            <div className="gate-metric">
              <strong>多模态</strong>
              <span>报告 · 化验单 · 语音输入</span>
            </div>
            <div className="gate-metric">
              <strong>8+ 厂商</strong>
              <span>主流云端与本地模型自由切换</span>
            </div>
          </div>

          <div className="gate-cap-grid">
            {CAPABILITIES.map((cap) => (
              <div className="gate-cap-card" key={cap.title}>
                <span className="gate-cap-icon">
                  <Icon name={cap.icon} size="sm" />
                </span>
                <div className="gate-cap-body">
                  <h3>{cap.title}</h3>
                  <p>{cap.desc}</p>
                </div>
              </div>
            ))}
          </div>

          <div className="gate-flow" aria-label="核心问诊流程">
            {WORKFLOW_STEPS.map((step, idx) => (
              <div className="gate-flow-item" key={step.num}>
                <span className="gate-flow-num">{step.num}</span>
                <span className="gate-flow-label">{step.label}</span>
                {idx < WORKFLOW_STEPS.length - 1 && (
                  <Icon name="arrowRight" size="sm" className="gate-flow-arrow" />
                )}
              </div>
            ))}
          </div>
        </section>

        {/* 右侧：账号登录 / 注册表单 */}
        <form className="gate-card" onSubmit={onSubmit}>
          <div className="gate-card-head">
            <h2>{mode === 'login' ? '欢迎登录' : '注册新账号'}</h2>
            <p>
              {mode === 'login'
                ? '登录后即可使用个人健康档案、历史问诊与分诊预约'
                : '创建专属账号，独立保存您的问诊记录与健康档案'}
            </p>
          </div>

          <div className="gate-tabs" role="tablist">
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'login'}
              className={`gate-tab${mode === 'login' ? ' is-on' : ''}`}
              onClick={() => switchMode('login')}
            >
              登录
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'register'}
              className={`gate-tab${mode === 'register' ? ' is-on' : ''}`}
              onClick={() => switchMode('register')}
            >
              注册
            </button>
          </div>

          <label className="gate-field">
            <span className="gate-label">用户名</span>
            <input
              className="gate-input"
              type="text"
              value={username}
              autoComplete="username"
              autoFocus
              required
              placeholder="3-32 位字母、数字或下划线"
              onChange={(e) => setUsername(e.target.value)}
            />
          </label>

          <label className="gate-field">
            <span className="gate-label">密码</span>
            <input
              className="gate-input"
              type="password"
              value={password}
              autoComplete={mode === 'register' ? 'new-password' : 'current-password'}
              required
              placeholder={mode === 'register' ? '6 位以上，不超过 72 字节（约 24 个汉字）' : '请输入密码'}
              onChange={(e) => setPassword(e.target.value)}
            />
          </label>

          {error && (
            <p className="gate-msg gate-msg-error" role="alert">
              <Icon name="alert" size="sm" />
              {error}
            </p>
          )}
          {notice && (
            <p className="gate-msg gate-msg-ok" role="status">
              <Icon name="check" size="sm" />
              {notice}
            </p>
          )}

          <button className="btn btn-accent gate-submit" type="submit" disabled={busy}>
            {busy ? '处理中…' : mode === 'login' ? '登录并进入工作台' : '创建账号'}
          </button>

          <div className="gate-trust-row">
            <span>
              <Icon name="shield" size="sm" />
              会话、档案与预约按账号私有隔离
            </span>
            <span>
              <Icon name="check" size="sm" />
              大模型密钥对称加密存储
            </span>
          </div>

          <p className="gate-note">
            回答仅基于公开医学资料与大模型辅助生成，仅供参考，
            <b>不能替代执业医师诊断与处方</b>；突发胸痛、呼吸困难等急症请立即拨打 120。
          </p>
        </form>
      </div>
    </div>
  )
}
