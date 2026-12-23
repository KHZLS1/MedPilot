import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import CopyButton from './CopyButton'
import Icon from './Icon'
import EvidencePanel, {
  type EvidenceBlockKey,
  type EvidencePayload,
} from './EvidencePanel'
import CaseSummaryModal from './CaseSummaryModal'
import PatientProfileSheet from './PatientProfileSheet'
import { useVoiceInput } from '../hooks/useVoiceInput'
import { formatDuration, formatElapsedMs, formatFullStamp, formatStamp } from '../utils/time'
import {
  streamChat,
  submitFeedback,
  withdrawFeedback,
  uploadChatAttachment,
  addLabMetrics,
  hasPatientProfile,
  formatPatientProfileSummary,
  type Source,
  type TraceStep,
  type NodeTiming,
  type ChatMessageData,
  type ClarificationRequest,
  type EmergencyEvent,
  type PatientProfile,
  type ParsedAttachment,
  type ChatAttachmentPayload,
  type DetectedLabMetric,
} from '../api/chat'
import type { ActiveLlmInfo } from '../api/triage'

interface PendingAttachment {
  id: string
  filename: string
  kind: 'document' | 'image'
  status: 'uploading' | 'ready' | 'error'
  error?: string
  parsed?: ParsedAttachment
}

interface Message {
  role: 'user' | 'assistant'
  content: string
  sources?: Source[]
  streaming?: boolean
  error?: boolean
  retryQuestion?: string
  retryAttachments?: ChatAttachmentPayload[]
  messageId?: number
  rewrite?: string
  trace?: TraceStep[]
  /**
   * 本轮各节点的墙钟耗时（阶段六 Step 0）。与 trace 分开存：
   * trace 是"做了什么"的语义，timings 是"花了多久"的度量，证据栏各渲染一块。
   * 只在内存里（后端不落库），刷新后不回填 —— 它用于现场排查，不是会话内容。
   */
  timings?: NodeTiming[]
  feedbackSent?: boolean
  /** 证据不足时后端中断追问（阶段二）：本条气泡是追问话术，下一条输入作为补充 */
  clarify?: ClarificationRequest
  /** 后端急症安全网显式命中的标记（避免按 120 子串误判血压/超时文案） */
  emergency?: EmergencyEvent
  /** 推理模型原始思考过程流（reasoning_content / <think>） */
  reasoning?: string
  /** 当前所处的实时思考/检索阶段文案（仅流式生成中展示） */
  stage?: string
  /** 思考阶段耗时（毫秒） */
  thinkingMs?: number
  /** 本轮回答总用时（毫秒，优先使用后端单调时钟，流式期间前端实时计时） */
  elapsedMs?: number
  /** 前端本轮发起时刻（performance.now()），用于实时跳动计时 */
  startedAtPerf?: number
  /**
   * 本条消息的产生时间（ISO 串），用来显示"提问时间 / 回复时间"。
   *
   * 口径刻意分成两条来源：
   * - 用户消息用**本地发送时刻** —— "用户提问的时间"就是按下发送那一刻，
   *   这才是用户视角的语义；它和后端落库时间只差一次请求的网络耗时，
   *   在"到分钟"的显示粒度下不可见。
   * - 助手消息用**服务端落库时间**（由 message_id 事件带回）。不能用本地时间：
   *   刷新页面后时间改从数据库读，本地时钟与服务端有偏差就会让同一个回答的
   *   时间在刷新前后跳变 —— 同一个东西显示两个值是最容易让人怀疑数据的形态。
   */
  createdAt?: string
}

/** 👎 展开的纠错表单内容（按 messageId 定位） */
interface FeedbackForm {
  messageId: number
  corrected: string
  comment: string
}

const SUGGESTIONS = [
  { tag: '慢病调理', text: '高血压患者能吃党参吗？' },
  { tag: '儿科发热', text: '小孩发烧39度怎么办？' },
  { tag: '消化症状', text: '胃食管反流有哪些症状？' },
  { tag: '慢病饮食', text: '糖尿病患者饮食注意事项？' },
]

/** 追问选项预设库（按常见病程、伴随症状、部位与基础状况分类） */
const CLARIFY_PRESETS = [
  {
    category: '持续时间',
    chips: ['发病持续1-2天', '持续约1周', '反复发作超1个月'],
  },
  {
    category: '伴随症状',
    chips: ['伴发热/寒战', '伴恶心/呕吐', '伴剧烈疼痛', '无明显伴随症状'],
  },
  {
    category: '部位/既往',
    chips: ['部位在腹部/胃区', '部位在胸部/背部', '有高血压/慢病', '无基础病'],
  },
]

/**
 * 判定是否为需要展示「危急重症预警 / 一键呼叫 120」卡片的急症回复。
 *
 * 仅信任后端安全网显式信号（SSE `emergency` 事件或 `build_emergency_answer` 的
 * 固定开头 `⚠️ 急症警报：`），绝不对普通回答做 `'120'` / `'急诊'` 子串匹配 ——
 * 否则正常血压 120/80、心率 120 以及服务端超时/降级文案全都会误弹红色急救警报。
 */
function isEmergencyMessage(m: Message): boolean {
  if (m.role !== 'assistant' || m.error || m.clarify) return false
  if (m.emergency) return true
  return (m.content || '').trimStart().startsWith('⚠️ 急症警报：')
}

const CITE_RE = /\[(\d{1,2})\]/g
const BOLD_RE = /\*\*([^*]+)\*\*/g
const BULLET_RE = /^\s*(?:[-*•·]|\d{1,2}[.、)])\s+(.*)$/

/* ============================================================
   正文解析
   后端给的是纯文本（模型自由发挥 + 代码确定性追加的免责声明），
   没有结构化字段可用，所以这里做一次**保守**的轻解析：
   认得出列表/小标题/加粗就排版，认不出就原样当段落 —— 最差情况
   只是"看起来普通"，绝不会丢内容或把句子切碎。
   ============================================================ */
type Block =
  | { kind: 'p'; text: string }
  | { kind: 'h'; text: string }
  | { kind: 'ul'; items: string[] }

function isHeading(line: string): boolean {
  if (/^#{1,6}\s+/.test(line)) return true
  // 短句 + 冒号结尾 = 小节标题（如"可能的病因："）。
  // 带句号的整句排除掉，避免把正常句子认成标题。
  return line.length <= 20 && /[：:]$/.test(line) && !/[。！？]/.test(line)
}

function parseAnswer(content: string): Block[] {
  const lines = content.replace(/\r\n?/g, '\n').split('\n')
  const blocks: Block[] = []
  let para: string[] = []

  const flushPara = () => {
    const text = para.join('\n').trim()
    if (text) blocks.push({ kind: 'p', text })
    para = []
  }

  for (const raw of lines) {
    const line = raw.trim()
    if (!line) {
      flushPara()
      continue
    }
    const bullet = BULLET_RE.exec(line)
    if (bullet) {
      const last = blocks[blocks.length - 1]
      if (last && last.kind === 'ul') last.items.push(bullet[1])
      else {
        flushPara()
        blocks.push({ kind: 'ul', items: [bullet[1]] })
      }
      continue
    }
    if (isHeading(line)) {
      flushPara()
      blocks.push({ kind: 'h', text: line.replace(/^#{1,6}\s+/, '').replace(/[：:]$/, '') })
      continue
    }
    para.push(line)
  }
  flushPara()
  return blocks
}

/** 把 `**加粗**` 还原成 <strong>，避免模型输出的 Markdown 记号裸露在正文里 */
function renderPlain(text: string, keyBase: string): ReactNode[] {
  if (!text.includes('**')) return [text]
  const out: ReactNode[] = []
  let last = 0
  let m: RegExpExecArray | null
  BOLD_RE.lastIndex = 0
  while ((m = BOLD_RE.exec(text)) !== null) {
    if (m.index > last) out.push(text.slice(last, m.index))
    out.push(<strong key={`${keyBase}-b${m.index}`}>{m[1]}</strong>)
    last = m.index + m[0].length
  }
  if (last < text.length) out.push(text.slice(last))
  return out
}

/**
 * 把正文里的 [n] 渲染成可点击的引用角标（点击定位到右侧证据卡并高亮）。
 *
 * 只对 sources 里**真实存在**的编号生效，其余原样留作纯文本。
 * 这一点是刻意的：无资料路径（insufficient / chat）的回答本就不该带编号，
 * 万一模型硬编了一个 [7]，宁可让它素着，也不能做成一个点不出东西的假链接——
 * 假链接比没有链接更糟，它会把"我编了个引用"伪装成"引用可溯源"。
 */
function renderInline(
  text: string,
  msgIndex: number,
  known: Set<number>,
  onCite: (msgIndex: number, n: number) => void,
  flash: { i: number; n: number } | null,
): ReactNode {
  if (known.size === 0 || !text.includes('[')) return renderPlain(text, `m${msgIndex}`)
  const out: ReactNode[] = []
  const re = new RegExp(CITE_RE.source, 'g')
  let last = 0
  let hit = false
  let m: RegExpExecArray | null
  while ((m = re.exec(text)) !== null) {
    const n = Number(m[1])
    if (!known.has(n)) continue
    hit = true
    if (m.index > last) {
      out.push(...renderPlain(text.slice(last, m.index), `m${msgIndex}-${m.index}`))
    }
    const flashing = flash !== null && flash.i === msgIndex && flash.n === n
    out.push(
      <button
        key={`m${msgIndex}-c${m.index}`}
        type="button"
        className={`cite${flashing ? ' is-flash' : ''}`}
        title={`定位到证据 [${n}]`}
        onClick={() => onCite(msgIndex, n)}
      >
        [{n}]
      </button>,
    )
    last = m.index + m[0].length
  }
  if (!hit) return renderPlain(text, `m${msgIndex}`)
  if (last < text.length) {
    out.push(...renderPlain(text.slice(last), `m${msgIndex}-tail`))
  }
  return out
}

/** 报告式正文：结论先行 → 小节（带色标）→ 条目；⚠️ 开头的段落收成提示条 */
function renderAnswer(
  content: string,
  msgIndex: number,
  sources: Source[] | undefined,
  onCite: (msgIndex: number, n: number) => void,
  flash: { i: number; n: number } | null,
): ReactNode {
  const known = new Set((sources || []).map((s) => s.index))
  const inline = (t: string) => renderInline(t, msgIndex, known, onCite, flash)

  const blocks = parseAnswer(content)
  let lead: string | null = null
  const rest: Block[] = []
  for (const b of blocks) {
    if (lead === null && b.kind === 'p') {
      lead = b.text
      continue
    }
    rest.push(b)
  }

  const groups: { title?: string; items: Block[] }[] = []
  for (const b of rest) {
    if (b.kind === 'h') groups.push({ title: b.text, items: [] })
    else {
      if (groups.length === 0) groups.push({ items: [] })
      groups[groups.length - 1].items.push(b)
    }
  }

  return (
    <div className="answer">
      {lead !== null && <p className="answer-lead">{inline(lead)}</p>}
      {groups.map((g, gi) => (
        <div className="answer-section" key={gi}>
          {g.title && <div className="answer-section-title">{g.title}</div>}
          {g.items.map((b, bi) => {
            if (b.kind === 'ul') {
              return (
                <ul className="answer-list" key={bi}>
                  {b.items.map((it, ii) => (
                    <li key={ii}>{inline(it)}</li>
                  ))}
                </ul>
              )
            }
            if (b.kind !== 'p') return null
            // 免责声明/忠实性提示由后端代码确定性追加，固定以 ⚠️ 开头，
            // 单独收成提示条比混在正文里更清楚它是"声明"而不是"结论"。
            if (b.text.startsWith('⚠️')) {
              return (
                <div className="answer-note" key={bi}>
                  <Icon name="alert" size="sm" />
                  <span>{b.text.replace(/^⚠️\s*/, '')}</span>
                </div>
              )
            }
            return <p key={bi}>{inline(b.text)}</p>
          })}
        </div>
      ))}
    </div>
  )
}

/** 解析用户气泡开头的 [已上传报告/图片：xxx] 标签，展示为精致的附件胶囊。 */
function renderUserContent(content: string): ReactNode {
  const re = /\[已上传(图片|报告)：([^\]]+)\]/g
  const tags: Array<{ kind: string; name: string }> = []
  let m: RegExpExecArray | null
  while ((m = re.exec(content)) !== null) {
    tags.push({ kind: m[1], name: m[2] })
  }
  const body = content.replace(re, '').trim()
  if (tags.length === 0) return content
  return (
    <div className="user-msg-rich">
      <div className="user-attach-tags">
        {tags.map((t, idx) => (
          <span key={idx} className="user-attach-pill">
            <Icon name={t.kind === '图片' ? 'image' : 'file'} size="sm" />
            <span>{t.name}</span>
          </span>
        ))}
      </div>
      {body && <div className="user-msg-text">{body}</div>}
    </div>
  )
}

/** 提取检索/推理步骤的精简可读摘要，用于在「思考过程」面板内紧凑呈现。 */
function formatTraceBrief(t: TraceStep): string {
  if (t.step === '查询改写' && t.query) return String(t.query).slice(0, 36)
  if (t.step === '混合检索' && t.recalled != null) return `召回 ${t.recalled} 条`
  if (t.step === '精排' && t.top_k != null) {
    const score = t.top_score != null ? ` · 最高分 ${t.top_score}` : ''
    return `精选 ${t.top_k} 条${score}`
  }
  if (t.step === '意图判定' && t.intent) return String(t.intent)
  if (t.step === '来源路由' && t.source) return String(t.source)
  if (t.step === '忠实性校验' && t.verdict) return String(t.verdict)
  if (t.step === '证据分级' && t.verdict) return String(t.verdict)
  return ''
}

export default function Chat({
  conversationId,
  conversationTitle,
  initialMessages,
  loadingMsgs,
  onConversationCreated,
  healthOk,
  healthLabel,
  healthText,
  healthAt,
  healthChecking,
  onRefreshHealth,
  evidenceOpen,
  onSetEvidenceOpen,
  onOpenRail,
  activeModel,
  patientProfile,
  onProfileChange,
  onStartTriage,
  onOpenCalculator,
  externalPrompt,
  onOpenConfig,
}: {
  conversationId: number | null
  conversationTitle: string
  initialMessages: ChatMessageData[]
  loadingMsgs: boolean
  onConversationCreated: (id: number) => void
  healthOk: boolean
  healthLabel?: string
  healthText: string
  healthAt: string
  healthChecking: boolean
  onRefreshHealth: () => void
  evidenceOpen: boolean
  onSetEvidenceOpen: (open: boolean) => void
  onOpenRail: () => void
  activeModel?: ActiveLlmInfo | null
  patientProfile?: PatientProfile | null
  onProfileChange?: (p: PatientProfile) => void
  onStartTriage?: (chiefComplaint: string) => void
  onOpenCalculator?: () => void
  externalPrompt?: { text: string; nonce: number } | null
  onOpenConfig?: () => void
}) {
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [activeIdx, setActiveIdx] = useState<number | null>(null)
  const [activeCite, setActiveCite] = useState<number | null>(null)
  const [flash, setFlash] = useState<{ i: number; n: number } | null>(null)
  const [openBlocks, setOpenBlocks] = useState<Record<EvidenceBlockKey, boolean>>({
    rewrite: false,
    trace: false,
    timings: false,
    sources: true,
  })
  const [fbForm, setFbForm] = useState<FeedbackForm | null>(null)
  // 错误挂在具体那条消息上：反馈按钮是每条消息各自的，报错也得让用户知道是哪条的失败
  const [fbErr, setFbErr] = useState<{ messageId: number; text: string } | null>(null)
  // 交互式追问选项胶囊所选内容
  const [selectedClarifyChips, setSelectedClarifyChips] = useState<string[]>([])
  // 急症自救指引展开状态 (按消息下标记录)
  const [openGuideMap, setOpenGuideMap] = useState<Record<number, boolean>>({})
  // 思考过程折叠/展开用户手动覆盖状态（未手动操作时：思考阶段自动展开，正文输出/完成后自动收起）
  const [thinkingOpenMap, setThinkingOpenMap] = useState<Record<number, boolean>>({})
  // 流式期间每 100ms 跳动一次的实时计时时钟
  const [liveNowPerf, setLiveNowPerf] = useState<number>(() => performance.now())
  // 门诊预问诊小结抽屉状态
  const [showSummaryModal, setShowSummaryModal] = useState(false)
  // 个人健康档案与临床病史抽屉状态
  const [showProfileSheet, setShowProfileSheet] = useState(false)
  const [profileInitialTab, setProfileInitialTab] = useState<'profile' | 'trends'>('profile')
  // 待发送的医疗报告/检查图片附件列表
  const [attachments, setAttachments] = useState<PendingAttachment[]>([])
  const [previewAttachId, setPreviewAttachId] = useState<string | null>(null)
  const [attachErr, setAttachErr] = useState('')
  const [importingMetrics, setImportingMetrics] = useState(false)
  const [importedMetricsCount, setImportedMetricsCount] = useState<number | null>(null)
  const [dragOver, setDragOver] = useState(false)
  // 语音朗读（TTS）当前播放的消息下标
  const [speakingIdx, setSpeakingIdx] = useState<number | null>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const abortRef = useRef<AbortController | null>(null)
  const abortReasonRef = useRef<'manual' | 'timeout' | 'unmount' | null>(null)
  const idleTimerRef = useRef<number | undefined>(undefined)
  const endRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)

  const voice = useVoiceInput({
    preferServerAsr: Boolean(activeModel?.asr_supported),
    onTranscript: (text) => {
      setInput((prev) => {
        const next = prev.trim() ? `${prev.trim()} ${text}` : text
        window.requestAnimationFrame(() => {
          if (inputRef.current) {
            inputRef.current.style.height = 'auto'
            inputRef.current.style.height = `${Math.min(inputRef.current.scrollHeight, 160)}px`
            inputRef.current.focus()
          }
        })
        return next
      })
    },
  })

  const profileSummary = useMemo(
    () => formatPatientProfileSummary(patientProfile),
    [patientProfile],
  )
  const hasProfile = hasPatientProfile(patientProfile)
  const uploadingCount = attachments.filter((a) => a.status === 'uploading').length
  const readyAttachments = attachments.filter((a) => a.status === 'ready' && a.parsed)
  const previewAttachment = attachments.find((a) => a.id === previewAttachId && a.parsed) || null

  async function handleFilesSelected(fileList: FileList | File[]) {
    const incoming = Array.from(fileList || [])
    if (incoming.length === 0) return
    setAttachErr('')

    const remaining = Math.max(0, 5 - attachments.length)
    if (remaining === 0) {
      setAttachErr('单轮最多附加 5 份医疗报告或检查图片')
      return
    }
    const batch = incoming.slice(0, remaining)
    if (incoming.length > remaining) {
      setAttachErr(`单轮最多附加 5 份文件，已取前 ${remaining} 份`)
    }

    const placeholders: PendingAttachment[] = batch.map((f) => {
      const ext = f.name.toLowerCase().split('.').pop() || ''
      const isImg = f.type.startsWith('image/') || ['jpg', 'jpeg', 'png', 'webp', 'bmp'].includes(ext)
      return {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
        filename: f.name || (isImg ? '粘贴图片.png' : '医疗报告'),
        kind: isImg ? 'image' : 'document',
        status: 'uploading',
      }
    })
    setAttachments((prev) => [...prev, ...placeholders])

    await Promise.all(
      batch.map(async (file, idx) => {
        const pid = placeholders[idx].id
        try {
          const parsed = await uploadChatAttachment(file)
          setAttachments((prev) =>
            prev.map((item) =>
              item.id === pid
                ? {
                    ...item,
                    filename: parsed.filename,
                    kind: parsed.kind,
                    status: 'ready',
                    parsed,
                  }
                : item,
            ),
          )
        } catch (err) {
          const msg = err instanceof Error ? err.message : '解析失败'
          setAttachments((prev) =>
            prev.map((item) =>
              item.id === pid ? { ...item, status: 'error', error: msg } : item,
            ),
          )
        }
      }),
    )
  }

  function removeAttachment(id: string) {
    setAttachments((prev) => prev.filter((a) => a.id !== id))
    if (previewAttachId === id) setPreviewAttachId(null)
  }

  function updateAttachmentText(id: string, nextText: string) {
    setAttachments((prev) =>
      prev.map((item) =>
        item.id === id && item.parsed
          ? {
              ...item,
              parsed: { ...item.parsed, extracted_text: nextText, char_count: nextText.length },
            }
          : item,
      ),
    )
  }

  // 组件卸载（例如切换到分诊/配置页）时中止进行中的 SSE、停止语音朗读并清理定时器
  useEffect(() => {
    return () => {
      if (idleTimerRef.current) window.clearTimeout(idleTimerRef.current)
      if (abortRef.current) {
        abortReasonRef.current = 'unmount'
        abortRef.current.abort()
      }
      if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
        window.speechSynthesis.cancel()
      }
    }
  }, [])

  // 接收来自临床计算器或指标趋势的外部提问内容，自动填入输入框并聚焦
  useEffect(() => {
    if (!externalPrompt?.text) return
    setInput(externalPrompt.text)
    window.requestAnimationFrame(() => {
      if (inputRef.current) {
        inputRef.current.style.height = 'auto'
        inputRef.current.style.height = `${Math.min(inputRef.current.scrollHeight, 160)}px`
        inputRef.current.focus()
      }
    })
  }, [externalPrompt?.nonce])

  function toggleSpeak(index: number, rawContent: string) {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) return
    const synth = window.speechSynthesis
    if (speakingIdx === index) {
      synth.cancel()
      setSpeakingIdx(null)
      return
    }
    synth.cancel()
    const plain = rawContent
      .replace(/\[\d{1,2}\]/g, '')
      .replace(/[*#>`~_⚠️]/g, '')
      .replace(/\s+/g, ' ')
      .trim()
    if (!plain) return
    const utter = new SpeechSynthesisUtterance(plain)
    utter.lang = 'zh-CN'
    utter.rate = 1.02
    utter.onend = () => setSpeakingIdx((cur) => (cur === index ? null : cur))
    utter.onerror = () => setSpeakingIdx((cur) => (cur === index ? null : cur))
    setSpeakingIdx(index)
    synth.speak(utter)
  }

  function buildChiefComplaintForTriage(): string {
    const userLines = messages
      .filter((m) => m.role === 'user')
      .map((m) => m.content.replace(/\[已上传(?:图片|报告)：[^\]]+\]/g, '').trim())
      .filter((t) => t.length >= 2)
    return userLines.slice(-3).join('；').slice(0, 600) || conversationTitle
  }

  const detectedLabMetrics = useMemo<Array<DetectedLabMetric & { sourceName: string }>>(() => {
    const map = new Map<string, DetectedLabMetric & { sourceName: string }>()
    for (const att of readyAttachments) {
      for (const m of att.parsed?.detected_metrics || []) {
        if (!map.has(m.key)) {
          map.set(m.key, { ...m, sourceName: att.filename })
        }
      }
    }
    return Array.from(map.values())
  }, [readyAttachments])

  async function handleImportDetectedMetrics() {
    if (detectedLabMetrics.length === 0 || importingMetrics) return
    setImportingMetrics(true)
    setAttachErr('')
    try {
      const res = await addLabMetrics({
        source_name: detectedLabMetrics[0].sourceName || '上传报告提取',
        items: detectedLabMetrics.map((m) => ({ key: m.key, value: m.value })),
      })
      setImportedMetricsCount(res.added ?? detectedLabMetrics.length)
    } catch (err) {
      setAttachErr(err instanceof Error ? err.message : '收录指标失败')
    } finally {
      setImportingMetrics(false)
    }
  }

  function toggleClarifyChip(chip: string) {
    setSelectedClarifyChips((prev) =>
      prev.includes(chip) ? prev.filter((c) => c !== chip) : [...prev, chip],
    )
  }

  function sendClarifyChips(chips: string[]) {
    if (chips.length === 0) return
    const text = chips.join('，')
    setSelectedClarifyChips([])
    send(text)
  }

  function appendChipsToInput(chips: string[]) {
    if (chips.length === 0) return
    const text = chips.join('，')
    setInput((prev) => (prev.trim() ? `${prev.trim()}，${text}` : text))
    setSelectedClarifyChips([])
    inputRef.current?.focus()
  }
  /**
   * 消息数组的实时镜像。
   * 为什么需要：send() 里要算出"这一轮助手消息会落在哪个下标"，
   * 好在来源/追问事件到达时把证据栏切过去；而闭包里的 messages 是旧的。
   * 用 setMessages 的更新函数里再 setState 来偷这个下标是不行的 ——
   * 更新函数必须是纯函数，StrictMode 下会被调用两次。
   */
  const messagesRef = useRef<Message[]>([])
  useEffect(() => {
    messagesRef.current = messages
  }, [messages])

  /**
   * 点正文角标 / 点「证据栏查看」的统一入口。
   * citeN 有值时才闪烁角标并让证据栏滚到对应卡片；证据栏关着就先打开，
   * 否则"点了没反应"。
   */
  function focusMessage(i: number, citeN: number | null) {
    setActiveIdx(i)
    setActiveCite(citeN)
    if (citeN != null) {
      setFlash({ i, n: citeN })
      window.setTimeout(() => setFlash((cur) => (cur && cur.i === i && cur.n === citeN ? null : cur)), 1900)
    }
    if (!evidenceOpen) onSetEvidenceOpen(true)
  }

  // 切换会话时加载历史消息（流式生成中跳过，避免清空正在显示的消息）
  useEffect(() => {
    if (loading) return
    if (initialMessages && initialMessages.length > 0) {
      const mapped: Message[] = initialMessages.map((m) => ({
        role: m.role,
        content: m.content,
        sources: m.sources || undefined,
        messageId: m.id,
        // 历史消息的时间直接来自库（后端 /messages 已返回 created_at），
        // 刷新后与刚生成时显示的必须是同一个值
        createdAt: m.created_at || undefined,
        // 后端持久化的思考过程、本轮用时、改写词、检索链路与耗时
        reasoning: m.meta?.reasoning || undefined,
        elapsedMs: typeof m.meta?.elapsed_ms === 'number' ? m.meta.elapsed_ms : undefined,
        rewrite: m.meta?.rewrite || undefined,
        trace: Array.isArray(m.meta?.trace) ? m.meta.trace : undefined,
        timings: Array.isArray(m.meta?.timings) ? m.meta.timings : undefined,
        emergency: m.meta?.emergency || undefined,
        // 后端消息里带回了该条是否已反馈（幂等），刷新后按钮状态不丢
        feedbackSent: m.feedback?.thumbs === 'up' || m.feedback?.thumbs === 'down',
        // 追问话术：后端带回了 is_clarification，据此重建 clarify 对象，
        // 刷新后「请补充信息」徽章才不会退化成普通回答。
        clarify: m.is_clarification
          ? { type: 'clarification_request' as const, message: m.content }
          : undefined,
      }))
      setMessages(mapped)
      // 默认把证据栏绑到最后一条有来源的回答上（用户最可能想看的那轮）
      let last = -1
      mapped.forEach((m, i) => {
        if (m.role === 'assistant' && (m.sources || []).length > 0) last = i
      })
      setActiveIdx(last >= 0 ? last : null)
      setActiveCite(null)
    } else {
      setMessages([])
      setActiveIdx(null)
      setActiveCite(null)
    }
  }, [conversationId, initialMessages])

  // 流式生成中每 100ms 更新一次前端实时计时，空闲时不启动定时器（零额外开销）
  useEffect(() => {
    if (!loading) return
    setLiveNowPerf(performance.now())
    const timer = window.setInterval(() => {
      setLiveNowPerf(performance.now())
    }, 100)
    return () => window.clearInterval(timer)
  }, [loading])

  useEffect(() => {
    // 流式高频吐字时用 auto 避免平滑滚动动画互相打断造成卡顿
    endRef.current?.scrollIntoView({ behavior: loading ? 'auto' : 'smooth' })
  }, [messages, loading])

  async function send(question: string, overrideAttachments?: ChatAttachmentPayload[]) {
    const q = question.trim()
    const payloadAttachments: ChatAttachmentPayload[] =
      overrideAttachments ??
      readyAttachments.map((a) => ({
        filename: a.parsed!.filename,
        kind: a.parsed!.kind,
        extracted_text: a.parsed!.extracted_text,
      }))

    if ((!q && payloadAttachments.length === 0) || loading || uploadingCount > 0) return

    if (voice.recording) {
      await voice.stop()
    }

    setInput('')
    if (!overrideAttachments) {
      setAttachments([])
      setPreviewAttachId(null)
      setAttachErr('')
      setImportedMetricsCount(null)
    }
    if (inputRef.current) inputRef.current.style.height = 'auto'
    setLoading(true)

    const displayUserText =
      payloadAttachments.length > 0
        ? [
            payloadAttachments
              .map((a) => `[已上传${a.kind === 'image' ? '图片' : '报告'}：${a.filename}]`)
              .join(' '),
            q || '请帮我解读上传的医疗报告/检查图片，指出关键异常项并给出建议',
          ]
            .filter(Boolean)
            .join('\n')
        : q

    const controller = new AbortController()
    abortRef.current = controller
    abortReasonRef.current = null

    const IDLE_MS = 105_000
    const touchIdle = () => {
      if (idleTimerRef.current) window.clearTimeout(idleTimerRef.current)
      idleTimerRef.current = window.setTimeout(() => {
        abortReasonRef.current = 'timeout'
        controller.abort()
      }, IDLE_MS)
    }
    touchIdle()

    // 添加用户消息 + 占位的助手消息。
    // 用户消息当场盖上本地发送时间；助手消息的时间要等服务端落库后回传
    // （见 onMessageId），此刻留空 —— 先用本地时间打底会与刷新后的值不一致。
    const startedAtPerf = performance.now()
    let reasoningStartPerf: number | null = null
    let thinkingLockedMs: number | undefined
    const assistantIdx = messagesRef.current.length + 1
    setThinkingOpenMap((prev) => {
      const next = { ...prev }
      delete next[assistantIdx]
      return next
    })
    setMessages((m) => [
      ...m,
      { role: 'user', content: displayUserText, createdAt: new Date().toISOString() },
      {
        role: 'assistant',
        content: '',
        reasoning: '',
        stage:
          payloadAttachments.length > 0
            ? '正在结合上传的医疗报告/图片分析问题…'
            : '正在连接并分析问题…',
        streaming: true,
        retryQuestion: q,
        retryAttachments: payloadAttachments.length > 0 ? payloadAttachments : undefined,
        startedAtPerf,
      },
    ])
    setActiveIdx(null)
    setActiveCite(null)

    let gotSources = false
    let gotError = false
    let gotClarify = false

    /** 改写最后一条助手消息。流式期间每条 token 都会走这里，所以必须只做最小拷贝。 */
    const patchLast = (patch: Partial<Message>) => {
      touchIdle()   // 见到事件就说明流还活着，重置空闲计时
      setMessages((m) => {
        const copy = [...m]
        const last = copy[copy.length - 1]
        if (last && last.role === 'assistant') copy[copy.length - 1] = { ...last, ...patch }
        return copy
      })
    }

    /**
     * 只在还没有时间时补一个本地时间。
     * 报错 / 超时 / 客户端中断这几条路，后端根本不会回传 created_at（那条消息
     * 没落库），留空会和相邻气泡不一致；但服务端已经给过值时**不能覆盖**，
     * 否则又变成"刷新前后两个值"。
     */
    const patchTimeIfEmpty = () => {
      setMessages((m) => {
        const copy = [...m]
        const last = copy[copy.length - 1]
        if (last && last.role === 'assistant' && !last.createdAt) {
          copy[copy.length - 1] = { ...last, createdAt: new Date().toISOString() }
        }
        return copy
      })
    }

    await streamChat(
      q,
      conversationId,
      // onToken
      (text) => {
        touchIdle()   // token 是最频繁的事件，也是"流还活着"的最强证据
        if (reasoningStartPerf !== null && thinkingLockedMs === undefined) {
          thinkingLockedMs = Math.max(100, Math.round(performance.now() - reasoningStartPerf))
        }
        setMessages((m) => {
          const copy = [...m]
          const last = copy[copy.length - 1]
          if (last && last.role === 'assistant') {
            copy[copy.length - 1] = {
              ...last,
              content: last.content + text,
              stage: undefined,
              ...(thinkingLockedMs !== undefined && last.thinkingMs === undefined
                ? { thinkingMs: thinkingLockedMs }
                : {}),
            }
          }
          return copy
        })
      },
      // onSources —— 来源到达即视为"这一轮有证据"，顺手把证据栏切到这条回答
      (sources) => {
        gotSources = true
        const fallbackElapsed = Math.round(performance.now() - startedAtPerf)
        setMessages((m) => {
          const copy = [...m]
          const last = copy[copy.length - 1]
          if (last && last.role === 'assistant') {
            copy[copy.length - 1] = {
              ...last,
              sources,
              streaming: false,
              stage: undefined,
              elapsedMs: last.elapsedMs ?? fallbackElapsed,
              thinkingMs:
                last.thinkingMs ??
                (reasoningStartPerf !== null
                  ? Math.max(100, Math.round(performance.now() - reasoningStartPerf))
                  : undefined),
            }
          }
          return copy
        })
        setActiveIdx(assistantIdx)
        setActiveCite(null)
      },
      // onConversationId
      (id) => {
        onConversationCreated(id)
      },
      // onError
      (msg) => {
        gotError = true
        setMessages((m) => {
          const copy = [...m]
          const last = copy[copy.length - 1]
          if (last && last.role === 'assistant') {
            copy[copy.length - 1] = {
              ...last,
              content: last.content ? `${last.content}\n\n❌ ${msg}` : `❌ ${msg}`,
              streaming: false,
              error: true,
            }
          }
          return copy
        })
      },
      // onRewrite — 记录改写后的检索词
      (rewrite) => patchLast({ rewrite }),
      // onClarification —— 证据不足，后端中断追问（阶段二）。
      // content 直接用追问话术：这轮没有 token 流，气泡本体就是这句话。
      (c) => {
        gotClarify = true
        patchLast({ content: c.message, clarify: c, streaming: false })
        setActiveIdx(assistantIdx)
        setActiveCite(null)
      },
      // onTrace — 记录检索链路各步（后端推的是累计数组，直接整体替换）
      (steps) => patchLast({ trace: steps }),
      // onMessageId — 后端落库后回传的 {id, created_at, elapsed_ms}。
      (meta) =>
        patchLast({
          messageId: meta.id,
          ...(meta.created_at ? { createdAt: meta.created_at } : {}),
          ...(meta.elapsed_ms != null ? { elapsedMs: meta.elapsed_ms } : {}),
        }),
      // onStreamEnd — 检测流中断。
      // gotClarify 必须一并排除：澄清流恰好就是「没有 sources 就结束」的流，
      // 漏了它每次追问都会被误报成"响应流已中断"。
      () => {
        if (!gotSources && !gotError && !gotClarify) {
          setMessages((m) => {
            const copy = [...m]
            const last = copy[copy.length - 1]
            if (last && last.role === 'assistant' && last.streaming) {
              copy[copy.length - 1] = {
                ...last,
                content: last.content
                  ? `${last.content}\n\n⚠️ 响应流已中断，请点击重试。`
                  : '⚠️ 响应流已中断，未收到任何内容，请点击重试。',
                streaming: false,
                error: true,
              }
            }
            return copy
          })
        }
      },
      // onCorrection —— 忠实性校验修正（阶段四）：整段替换已显示的回答。
      // token 事件只能追加，所以这是前端**唯一**能反映"剥除越界引用编号"的入口。
      (c) => patchLast({ content: c.answer }),
      // onTimings — 各节点墙钟耗时（阶段六 Step 0）。后端只在 sources 前推一次，
      // 推的是累计数组，整体替换即可。
      (timings) => patchLast({ timings }),
      controller.signal,
      // onEmergency — 后端急症安全网显式事件
      (em) => patchLast({ emergency: em }),
      // onReasoning — 推理模型思考过程增量流（reasoning_content / <think>）
      (text) => {
        touchIdle()
        if (reasoningStartPerf === null) {
          reasoningStartPerf = performance.now()
        }
        setMessages((m) => {
          const copy = [...m]
          const last = copy[copy.length - 1]
          if (last && last.role === 'assistant') {
            copy[copy.length - 1] = {
              ...last,
              reasoning: (last.reasoning || '') + text,
              stage: '模型正在深度思考…',
            }
          }
          return copy
        })
      },
      // onStage — 后端检索/推理阶段进度提示
      (stage) => patchLast({ stage }),
      // onElapsed — 后端单调时钟测得的本轮准确总耗时（毫秒）
      (ms) => patchLast({ elapsedMs: ms }),
      payloadAttachments.length > 0 ? payloadAttachments : undefined,
    ).catch((e) => {
      const reason = abortReasonRef.current
      if (e?.name === 'AbortError') {
        if (reason === 'unmount') return
        const isManual = reason === 'manual'
        setMessages((m) => {
          const copy = [...m]
          const last = copy[copy.length - 1]
          if (last && last.role === 'assistant' && last.streaming) {
            copy[copy.length - 1] = {
              ...last,
              content: isManual
                ? last.content
                  ? `${last.content}\n\n⏹ 已停止生成。`
                  : '⏹ 已停止生成。'
                : last.content
                  ? `${last.content}\n\n⚠️ 请求超时（超过 105 秒没有任何新内容），请点击重试。`
                  : '⚠️ 请求超时（超过 105 秒没有任何新内容），请点击重试。',
              streaming: false,
              error: !isManual,
            }
          }
          return copy
        })
      } else {
        // 非 AbortError（断网、连接重置、反向代理 502 等）同样必须收口，避免气泡永久转圈
        const msg = e instanceof Error && e.message ? e.message : '网络连接中断'
        setMessages((m) => {
          const copy = [...m]
          const last = copy[copy.length - 1]
          if (last && last.role === 'assistant' && last.streaming) {
            copy[copy.length - 1] = {
              ...last,
              content: last.content
                ? `${last.content}\n\n❌ 连接异常（${msg}），请点击重试。`
                : `❌ 连接异常（${msg}），请点击重试。`,
              streaming: false,
              error: true,
            }
          }
          return copy
        })
      }
    }).finally(() => {
      if (idleTimerRef.current) {
        window.clearTimeout(idleTimerRef.current)
        idleTimerRef.current = undefined
      }
      abortRef.current = null
      abortReasonRef.current = null
      // 兜底补时间与耗时：异常/中止路径上也保留本轮用时
      const finalElapsed = Math.round(performance.now() - startedAtPerf)
      setMessages((m) => {
        const copy = [...m]
        const last = copy[copy.length - 1]
        if (last && last.role === 'assistant') {
          copy[copy.length - 1] = {
            ...last,
            createdAt: last.createdAt || new Date().toISOString(),
            elapsedMs: last.elapsedMs ?? finalElapsed,
            stage: undefined,
          }
        }
        return copy
      })
      patchTimeIfEmpty()
    })

    setLoading(false)
  }

  function stopGeneration() {
    abortReasonRef.current = 'manual'
    abortRef.current?.abort()
  }

  function retry(index: number) {
    const msg = messages[index]
    if ((!msg?.retryQuestion && !msg?.retryAttachments?.length) || loading) return
    const next = messages.filter((_, i) => i !== index && i !== index - 1)
    messagesRef.current = next
    setMessages(next)
    send(msg.retryQuestion || '', msg.retryAttachments)
  }

  function markFeedbackDone(messageId: number) {
    setMessages((m) =>
      m.map((msg) => (msg.messageId === messageId ? { ...msg, feedbackSent: true } : msg)),
    )
  }

  // 👍 直接提交；👎 不直接提交，先展开纠错表单，让用户可选填「正确回答/备注」——
  // corrected_answer 是看板最看重的标注数据，但要有采集入口它才可能被填进来。
  function openDownForm(messageId: number) {
    setFbErr(null)
    setFbForm({ messageId, corrected: '', comment: '' })
  }

  function submitUp(messageId: number) {
    setFbErr(null)
    submitFeedback(messageId, 'up')
      .then(() => markFeedbackDone(messageId))
      .catch((e) => setFbErr({ messageId, text: `反馈提交失败：${e.message}` }))
  }

  function submitDownForm() {
    if (!fbForm) return
    const { messageId } = fbForm
    setFbErr(null)
    submitFeedback(messageId, 'down', fbForm.corrected, fbForm.comment)
      .then(() => {
        markFeedbackDone(messageId)
        setFbForm(null)
      })
      .catch((e) => setFbErr({ messageId, text: `反馈提交失败：${e.message}` }))
  }

  // 点错反悔：撤回已提交的反馈，按钮重新出现
  function withdraw(messageId: number) {
    setFbErr(null)
    withdrawFeedback(messageId)
      .then(() => {
        setMessages((m) =>
          m.map((msg) => (msg.messageId === messageId ? { ...msg, feedbackSent: false } : msg)),
        )
      })
      .catch((e) => setFbErr({ messageId, text: `撤回反馈失败：${e.message}` }))
  }

  // 证据栏要的那一轮材料。只依赖 activeIdx + messages，不额外存一份副本，
  // 免得流式更新时两处状态不同步。
  const evidencePayload = useMemo<EvidencePayload | null>(() => {
    if (activeIdx === null) return null
    const m = messages[activeIdx]
    if (!m || m.role !== 'assistant') return null
    const sources = m.sources || []
    let round = 0
    for (let i = 0; i <= activeIdx; i++) if (messages[i].role === 'assistant') round++
    let emptyKind: EvidencePayload['emptyKind'] = undefined
    if (!m.streaming && sources.length === 0) {
      if (m.clarify) emptyKind = 'clarify'
      else if (isEmergencyMessage(m)) emptyKind = 'emergency'
      else if (m.trace?.some((t) => t.step === '对话式回答')) emptyKind = 'chat'
      else emptyKind = 'insufficient'
    }
    return {
      msgIndex: activeIdx,
      scope: `关联第 ${round} 轮回答 · 点击角标可定位`,
      sources,
      rewrite: m.rewrite,
      trace: m.trace,
      timings: m.timings,
      streaming: !!m.streaming,
      noEvidence: !m.streaming && sources.length === 0,
      emptyKind,
    }
  }, [activeIdx, messages])

  return (
    <>
      <main className="workspace">
        <header className="topbar">
          <div className="topbar-title">
            <h1 title={conversationTitle}>{conversationTitle}</h1>
            <div
              className={`topbar-sub ${healthOk ? 'is-ok' : 'is-off'}`}
              title={healthAt ? `${healthText}（检测于 ${healthAt}）` : healthText}
            >
              <span className={`dot${healthOk ? '' : ' is-off'}`} />
              <span className="status-text">
                {healthChecking ? '检测中…' : healthLabel || (healthOk ? '知识库已连接' : '服务未连接')}
              </span>
            </div>
          </div>
          <div className="topbar-actions">
            <button
              className={`btn profile-pill${hasProfile ? ' is-filled' : ''}`}
              type="button"
              title={
                hasProfile
                  ? `已关联健康档案：${profileSummary}（点击编辑或查看指标趋势）`
                  : '填写年龄、性别与既往临床病史，让问答更精准'
              }
              onClick={() => {
                setProfileInitialTab('profile')
                setShowProfileSheet(true)
              }}
            >
              <Icon name="clipboard" size="sm" />
              <span>
                {hasProfile && patientProfile?.age != null
                  ? `健康档案 · ${patientProfile.sex ? `${patientProfile.sex} ` : ''}${patientProfile.age}岁`
                  : '健康档案'}
              </span>
            </button>
            {onOpenCalculator && (
              <button
                className="btn btn-icon"
                type="button"
                title="临床计算器（BMI / eGFR / 儿童退烧药剂量 / 血压 / 糖化）"
                aria-label="打开临床计算器"
                onClick={onOpenCalculator}
              >
                <Icon name="calculator" size="sm" />
              </button>
            )}
            {onOpenConfig && (
              <button
                className={`btn model-pill${activeModel && !activeModel.api_key_set ? ' is-warn' : ''}`}
                type="button"
                title={
                  activeModel
                    ? `当前模型：${activeModel.provider_name} · ${activeModel.model}（点击切换或配置）`
                    : '配置大模型厂商与 API'
                }
                onClick={onOpenConfig}
              >
                <Icon name="sliders" size="sm" />
                <span className="model-pill-text">
                  {activeModel
                    ? `${activeModel.provider_name} · ${activeModel.model.split('/').pop()}`
                    : '配置模型'}
                </span>
              </button>
            )}
            <button
              className="btn only-narrow"
              type="button"
              aria-label="展开会话列表"
              onClick={onOpenRail}
            >
              <Icon name="chat" size="sm" />
            </button>
            <button
              className="btn btn-icon"
              type="button"
              aria-label="刷新检索服务状态"
              title="刷新检索服务状态"
              disabled={healthChecking}
              onClick={onRefreshHealth}
            >
              <Icon name="refresh" size="sm" className={healthChecking ? 'spin' : ''} />
            </button>
            {messages.length > 0 && onStartTriage && (
              <button
                className="btn"
                type="button"
                title="将本轮症状与健康档案一键带入智能分诊挂号"
                onClick={() => onStartTriage(buildChiefComplaintForTriage())}
              >
                <Icon name="stethoscope" size="sm" />
                <span>一键分诊</span>
              </button>
            )}
            {messages.length > 0 && (
              <button
                className="btn"
                type="button"
                title="生成并导出本轮门诊就医病历小结"
                onClick={() => setShowSummaryModal(true)}
              >
                <Icon name="file" size="sm" />
                <span>问诊小结</span>
              </button>
            )}
            <button
              className={`btn${evidenceOpen ? ' is-on' : ''}`}
              type="button"
              aria-pressed={evidenceOpen}
              onClick={() => onSetEvidenceOpen(!evidenceOpen)}
            >
              <Icon name="panel" size="sm" />
              <span>证据栏</span>
            </button>
          </div>
        </header>

        <div className="disclaimer">
          <Icon name="shield" size="sm" />
          <span>
            回答仅基于公开医学资料与大模型生成，仅供参考，
            <b>不能替代执业医师诊断</b>；涉及急症请立即拨打 120。
          </span>
        </div>

        <div className="thread">
          <div className="thread-inner">
            {loadingMsgs && messages.length === 0 && (
              <div className="empty">
                <span className="empty-mark">
                  <Icon name="pulse" size="lg" className="spin" />
                </span>
                <p>正在载入这段对话…</p>
              </div>
            )}

            {!loadingMsgs && messages.length === 0 && (
              <div className="empty">
                <span className="empty-mark">
                  <Icon name="pulse" size="lg" />
                </span>
                <h2>有什么健康问题，我可以帮您？</h2>
                <p>
                  基于公开医学知识库与混合检索引擎，每条医学回答均可溯源核对原文；
                  证据不足时会先向您追问，不凭空编造结论。
                </p>
                <div className="empty-pills" aria-hidden="true">
                  <span className="empty-pill">
                    <Icon name="clipboard" size="sm" />
                    病史档案与多模态报告
                  </span>
                  <span className="empty-pill">
                    <Icon name="mic" size="sm" />
                    语音输入问诊
                  </span>
                  <span className="empty-pill">
                    <Icon name="shield" size="sm" />
                    急症 120 安全网
                  </span>
                </div>
                <div className="suggestions">
                  {SUGGESTIONS.map((s) => (
                    <button
                      key={s.text}
                      className="suggestion"
                      type="button"
                      onClick={() => send(s.text)}
                      disabled={loading}
                    >
                      <span className="suggestion-head">
                        <span className="suggestion-tag">{s.tag}</span>
                        <Icon name="arrowRight" size="sm" className="suggestion-arrow" />
                      </span>
                      <span className="suggestion-q">{s.text}</span>
                    </button>
                  ))}
                </div>
              </div>
            )}

            {messages.map((m, i) => {
              const isActive = activeIdx === i
              const cls = [
                'msg',
                m.role,
                isActive ? 'is-active' : '',
                m.clarify ? 'is-clarify' : '',
                m.error ? 'is-error' : '',
              ]
                .filter(Boolean)
                .join(' ')
              // 助手消息的"耗时"= 本条回复时间 − 紧邻上一条用户消息的提问时间。
              // 消息严格 user/assistant 交替，所以 i-1 就是它回答的那个问题。
              const prevUserCreatedAt =
                i > 0 && messages[i - 1]?.role === 'user' ? messages[i - 1].createdAt : undefined
              const liveMs =
                m.streaming && m.startedAtPerf != null
                  ? Math.max(0, liveNowPerf - m.startedAtPerf)
                  : m.elapsedMs
              const elapsedText =
                m.role === 'assistant'
                  ? liveMs != null
                    ? formatElapsedMs(liveMs)
                    : formatDuration(prevUserCreatedAt, m.createdAt)
                  : ''
              const stamp = formatStamp(m.createdAt)
              const hasThinking =
                m.role === 'assistant' &&
                !isEmergencyMessage(m) &&
                Boolean(m.streaming || m.reasoning || (m.trace && m.trace.length > 0))
              const thinkingOpen =
                thinkingOpenMap[i] !== undefined
                  ? thinkingOpenMap[i]
                  : Boolean(m.streaming && !m.content)
              const thinkingTitle = m.streaming
                ? m.content
                  ? '思考完成 · 正在流式输出'
                  : m.reasoning
                    ? '深度思考中…'
                    : m.stage || '正在检索与思考…'
                : '思考过程'
              return (
                <article key={i} className={cls}>
                  <div className="msg-role">
                    <span className="who">
                      <span className={`msg-avatar ${m.role === 'user' ? 'is-user' : 'is-assistant'}`}>
                        <Icon name={m.role === 'user' ? 'user' : 'stethoscope'} size="sm" />
                      </span>
                      {m.role === 'user' ? '你' : '医疗助手'}
                    </span>
                    {stamp && (
                      <span
                        className="msg-time"
                        title={
                          m.role === 'user'
                            ? `提问时间：${formatFullStamp(m.createdAt)}`
                            : `回复时间：${formatFullStamp(m.createdAt)}`
                        }
                      >
                        {m.role === 'user' ? '提问' : '回复'} {stamp}
                      </span>
                    )}
                    {m.role === 'assistant' && elapsedText && (
                      <span
                        className={`elapsed-pill${m.streaming ? ' is-live' : ''}`}
                        title={m.streaming ? '本轮实时已用时间' : `本轮完整回答用时：${elapsedText}`}
                      >
                        <Icon name="clock" size="sm" />
                        本轮用时 {elapsedText}
                      </span>
                    )}
                    {m.clarify && (
                      <span className="clarify-badge">
                        <Icon name="search" size="sm" />
                        请补充信息
                      </span>
                    )}
                  </div>

                  <div className="msg-body">
                    {m.role === 'user' ? (
                      renderUserContent(m.content)
                    ) : (
                      <>
                        {hasThinking && (
                          <div className={`thinking-box${m.streaming && !m.content ? ' is-running' : ''}`}>
                            <button
                              type="button"
                              className="thinking-head"
                              aria-expanded={thinkingOpen}
                              onClick={() =>
                                setThinkingOpenMap((prev) => ({
                                  ...prev,
                                  [i]: !thinkingOpen,
                                }))
                              }
                            >
                              {m.streaming && !m.content ? (
                                <span className="thinking-dot" aria-hidden="true" />
                              ) : (
                                <Icon name="sparkles" size="sm" className="thinking-icon" />
                              )}
                              <span className="thinking-title">{thinkingTitle}</span>
                              <span className="thinking-summary">
                                {m.thinkingMs ? `深度思考 ${formatElapsedMs(m.thinkingMs)}` : ''}
                                {m.thinkingMs && (m.sources?.length || m.trace?.length) ? ' · ' : ''}
                                {!m.streaming && (m.sources?.length ?? 0) > 0
                                  ? `引用 ${m.sources!.length} 条依据`
                                  : m.trace && m.trace.length > 0
                                    ? `${m.trace.length} 步链路`
                                    : ''}
                              </span>
                              <Icon
                                name="chev"
                                size="sm"
                                className={`thinking-chev${thinkingOpen ? ' is-open' : ''}`}
                              />
                            </button>

                            {thinkingOpen && (
                              <div className="thinking-body">
                                {m.trace && m.trace.length > 0 && (
                                  <div className="thinking-steps">
                                    {m.trace.map((t, ti) => {
                                      const brief = formatTraceBrief(t)
                                      return (
                                        <span key={ti} className="thinking-step-pill">
                                          <strong>{t.step}</strong>
                                          {brief && <span>{brief}</span>}
                                        </span>
                                      )
                                    })}
                                  </div>
                                )}
                                {m.reasoning ? (
                                  <div className="thinking-content">
                                    {m.reasoning}
                                    {m.streaming && !m.content && <span className="cursor" />}
                                  </div>
                                ) : m.streaming && !m.content ? (
                                  <div className="thinking-placeholder">
                                    {m.stage || '正在检索医学知识库并整合临床依据…'}
                                  </div>
                                ) : null}
                              </div>
                            )}
                          </div>
                        )}

                        {m.streaming ? (
                          m.content ? (
                            <div className="answer">
                              <p className="answer-lead answer-stream">
                                {m.content}
                                <span className="cursor" />
                              </p>
                            </div>
                          ) : null
                        ) : (
                          <>
                            {isEmergencyMessage(m) && (
                              <aside className="emergency-triage-card" aria-label="急症紧急就医提醒">
                                <div className="emergency-triage-head">
                                  <div className="emergency-triage-title">
                                    <span className="emergency-pulse-dot" />
                                    <Icon name="alert" size="sm" />
                                    <span>危急重症预警 / 紧急就医提醒</span>
                                  </div>
                                </div>
                                <div className="emergency-triage-body">
                                  检测到您咨询的情况可能涉及急性重症或突发险情。如伴有剧烈胸痛、呼吸急促困难、神志不清抽搐或大出血等，<strong>切勿延误时间，请立即采取应急措施就医！</strong>
                                </div>
                                <div className="emergency-triage-actions">
                                  <a
                                    href="tel:120"
                                    className="btn-emergency-call"
                                    title="点击直接拨打120急救电话"
                                  >
                                    <Icon name="pulse" size="sm" />
                                    一键呼叫 120 急救
                                  </a>
                                  <a
                                    className="btn btn-sm map-nav-btn"
                                    href={`https://ditu.amap.com/search?query=${encodeURIComponent('附近医院急诊科')}`}
                                    target="_blank"
                                    rel="noreferrer"
                                  >
                                    <Icon name="mapPin" size="sm" />
                                    高德附近急诊
                                  </a>
                                  <a
                                    className="btn btn-sm map-nav-btn"
                                    href={`https://map.baidu.com/search/${encodeURIComponent('附近医院急诊科')}`}
                                    target="_blank"
                                    rel="noreferrer"
                                  >
                                    <Icon name="mapPin" size="sm" />
                                    百度附近急诊
                                  </a>
                                  <button
                                    type="button"
                                    className="emergency-guide-toggle"
                                    onClick={() =>
                                      setOpenGuideMap((prev) => ({ ...prev, [i]: !prev[i] }))
                                    }
                                  >
                                    {openGuideMap[i] ? '收起急救指引 ▲' : '急诊就医与自救指引 ▼'}
                                  </button>
                                </div>
                                {openGuideMap[i] && (
                                  <div className="emergency-triage-guide">
                                    <strong>现场紧急应对与自救原则：</strong>
                                    <ul>
                                      <li>
                                        <strong>保持呼吸道通畅</strong>：解开患者衣领，若有呕吐偏头防误吸窒息，切勿强行搬动。
                                      </li>
                                      <li>
                                        <strong>就地平卧静息</strong>：胸痛、心慌发作时严禁盲目走动或做剧烈运动，保持安静坐卧。
                                      </li>
                                      <li>
                                        <strong>切勿盲目喂药</strong>：在未经急诊执业医师确诊前，避免盲目喂水、喂止痛药或降压药。
                                      </li>
                                      <li>
                                        <strong>备齐急救资料</strong>：备好患者身份证、医保卡及正在服用的药物包装盒，方便急救医护交接。
                                      </li>
                                    </ul>
                                  </div>
                                )}
                              </aside>
                            )}
                            {renderAnswer(m.content, i, m.sources, focusMessage, flash)}
                          </>
                        )}
                      </>
                    )}

                    {m.clarify && (
                      <div className="clarify-chips-container">
                        {i === messages.length - 1 && !loading ? (
                          <div className="clarify-chips-panel">
                            <div className="clarify-chips-title">
                              <Icon name="search" size="sm" />
                              <span>点击快捷填选补充信息（可多选组合）：</span>
                            </div>
                            {CLARIFY_PRESETS.map((group) => (
                              <div key={group.category} className="clarify-chips-group">
                                <span className="clarify-group-label">{group.category}：</span>
                                {group.chips.map((chip) => {
                                  const isSel = selectedClarifyChips.includes(chip)
                                  return (
                                    <button
                                      key={chip}
                                      type="button"
                                      className={`clarify-chip-btn${isSel ? ' is-selected' : ''}`}
                                      onClick={() => toggleClarifyChip(chip)}
                                    >
                                      {isSel && <Icon name="check" size="sm" />}
                                      {chip}
                                    </button>
                                  )
                                })}
                              </div>
                            ))}
                            <div className="clarify-chips-actions">
                              {selectedClarifyChips.length > 0 && (
                                <>
                                  <button
                                    type="button"
                                    className="btn btn-accent btn-sm"
                                    onClick={() => sendClarifyChips(selectedClarifyChips)}
                                  >
                                    <Icon name="send" size="sm" />
                                    发送所选（{selectedClarifyChips.length} 项）
                                  </button>
                                  <button
                                    type="button"
                                    className="btn btn-sm"
                                    onClick={() => appendChipsToInput(selectedClarifyChips)}
                                  >
                                    填入输入框
                                  </button>
                                </>
                              )}
                              <button
                                type="button"
                                className="btn btn-sm"
                                onClick={() => {
                                  setSelectedClarifyChips([])
                                  send('算了，先不用了')
                                }}
                              >
                                算了，不补充
                              </button>
                            </div>
                          </div>
                        ) : (
                          <div className="clarify-chips-done">
                            <Icon name="check" size="sm" />
                            已完成该轮补充
                          </div>
                        )}
                      </div>
                    )}
                  </div>

                  {/* 复制按钮紧跟正文：客户读完就想复制，放底部会被来源/反馈区隔开。
                      流式生成中不显示（内容还在变，复制到半截没有意义）。 */}
                  {!m.streaming && m.content && (
                    <div className="msg-tools">
                      <CopyButton
                        text={m.content}
                        label={m.role === 'user' ? '复制提问' : '复制回答'}
                        className="copy-mini"
                      />
                      {m.role === 'assistant' && (
                        <>
                          {typeof window !== 'undefined' && 'speechSynthesis' in window && (
                            <button
                              className={`chip${speakingIdx === i ? ' is-on' : ''}`}
                              type="button"
                              title={speakingIdx === i ? '停止语音朗读' : '朗读这段回答'}
                              onClick={() => toggleSpeak(i, m.content)}
                            >
                              <Icon name={speakingIdx === i ? 'stop' : 'volume'} size="sm" />
                              {speakingIdx === i ? '停止朗读' : '朗读'}
                            </button>
                          )}
                          <span className="chip-sep" />
                          <button
                            className={`chip${isActive ? ' is-on' : ''}`}
                            type="button"
                            onClick={() => focusMessage(i, null)}
                          >
                            <Icon name="link" size="sm" />
                            证据栏查看
                            {(m.sources?.length ?? 0) > 0 && (
                              <span className="chip-num">{m.sources!.length}</span>
                            )}
                          </button>
                          {onStartTriage && (
                            <button
                              className="chip"
                              type="button"
                              title="携带当前症状前往智能分诊挂号"
                              onClick={() => onStartTriage(buildChiefComplaintForTriage())}
                            >
                              <Icon name="stethoscope" size="sm" />
                              去分诊挂号
                            </button>
                          )}
                          {m.rewrite && (
                            <button
                              className="chip"
                              type="button"
                              onClick={() => {
                                setOpenBlocks((b) => ({ ...b, rewrite: true }))
                                focusMessage(i, null)
                              }}
                            >
                              <Icon name="search" size="sm" />
                              实际检索词
                            </button>
                          )}
                          {m.trace && m.trace.length > 0 && (
                            <button
                              className="chip"
                              type="button"
                              onClick={() => {
                                setOpenBlocks((b) => ({ ...b, trace: true }))
                                focusMessage(i, null)
                              }}
                            >
                              <Icon name="route" size="sm" />
                              检索过程
                            </button>
                          )}
                        </>
                      )}
                      {m.error && m.retryQuestion && (
                        <button className="chip chip-danger" type="button" onClick={() => retry(i)}>
                          <Icon name="refresh" size="sm" />
                          重试
                        </button>
                      )}
                    </div>
                  )}

                  {m.role === 'assistant' &&
                    m.messageId &&
                    m.messageId > 0 &&
                    !m.streaming && (
                      <>
                        {m.feedbackSent ? (
                          <div className="fb-done">
                            <Icon name="check" size="sm" />
                            已收到反馈，感谢你的帮助
                            <button type="button" onClick={() => withdraw(m.messageId!)}>
                              撤回
                            </button>
                          </div>
                        ) : (
                          <>
                            <div className="fb-bar">
                              <button className="chip" type="button" onClick={() => submitUp(m.messageId!)}>
                                <Icon name="up" size="sm" />
                                有用
                              </button>
                              <button
                                className="chip"
                                type="button"
                                onClick={() => openDownForm(m.messageId!)}
                                disabled={fbForm?.messageId === m.messageId}
                              >
                                <Icon name="down" size="sm" />
                                不准确
                              </button>
                            </div>
                            {fbForm && fbForm.messageId === m.messageId && (
                              <div className="fb-form">
                                <label htmlFor={`corr-${m.messageId}`}>
                                  如果能给出你认为更准确的回答，将帮助改进模型
                                </label>
                                <textarea
                                  id={`corr-${m.messageId}`}
                                  rows={3}
                                  autoFocus
                                  placeholder="（可选）更准确的回答"
                                  value={fbForm.corrected}
                                  onChange={(e) => setFbForm({ ...fbForm, corrected: e.target.value })}
                                />
                                <label htmlFor={`cmt-${m.messageId}`}>备注</label>
                                <textarea
                                  id={`cmt-${m.messageId}`}
                                  rows={2}
                                  placeholder="（可选）备注"
                                  value={fbForm.comment}
                                  onChange={(e) => setFbForm({ ...fbForm, comment: e.target.value })}
                                />
                                <div className="fb-form-actions">
                                  <button className="btn" type="button" onClick={() => setFbForm(null)}>
                                    取消
                                  </button>
                                  <button className="btn btn-accent" type="button" onClick={submitDownForm}>
                                    提交差评
                                  </button>
                                </div>
                              </div>
                            )}
                          </>
                        )}
                        {fbErr && fbErr.messageId === m.messageId && (
                          <div className="fb-err">
                            <Icon name="alert" size="sm" />
                            {fbErr.text}
                          </div>
                        )}
                      </>
                    )}
                </article>
              )
            })}
            <div ref={endRef} />
          </div>
        </div>

        <form
          className={`composer${dragOver ? ' is-dragover' : ''}`}
          onDragOver={(e) => {
            e.preventDefault()
            if (!dragOver) setDragOver(true)
          }}
          onDragLeave={(e) => {
            if (e.currentTarget === e.target || !e.currentTarget.contains(e.relatedTarget as Node)) {
              setDragOver(false)
            }
          }}
          onDrop={(e) => {
            e.preventDefault()
            setDragOver(false)
            if (e.dataTransfer.files?.length) {
              void handleFilesSelected(e.dataTransfer.files)
            }
          }}
          onSubmit={(e) => {
            e.preventDefault()
            send(input)
          }}
        >
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".pdf,.docx,.txt,.md,.csv,.jpg,.jpeg,.png,.webp,.bmp,image/*"
            className="sr-only"
            onChange={(e) => {
              if (e.target.files?.length) {
                void handleFilesSelected(e.target.files)
              }
              e.currentTarget.value = ''
            }}
          />

          <div className="composer-meta-row">
            {hasProfile ? (
              <div className="profile-bar">
                <Icon name="clipboard" size="sm" />
                <span className="profile-bar-text" title={profileSummary}>
                  已自动关联健康档案：{profileSummary}
                </span>
                <button
                  type="button"
                  className="link-btn"
                  onClick={() => setShowProfileSheet(true)}
                >
                  修改
                </button>
              </div>
            ) : (
              <div className="profile-bar is-empty">
                <Icon name="clipboard" size="sm" />
                <span>未填写年龄与临床病史</span>
                <button
                  type="button"
                  className="link-btn"
                  onClick={() => setShowProfileSheet(true)}
                >
                  补充健康档案
                </button>
              </div>
            )}
          </div>

          {(attachErr || voice.error) && (
            <div className="composer-alert" role="alert">
              <Icon name="alert" size="sm" />
              <span>{attachErr || voice.error}</span>
              <button
                type="button"
                className="composer-alert-close"
                aria-label="关闭提示"
                onClick={() => {
                  setAttachErr('')
                  voice.clearError()
                }}
              >
                <Icon name="x" size="sm" />
              </button>
            </div>
          )}

          {(voice.recording || voice.transcribing) && (
            <div className="voice-status-bar" role="status">
              <span className="voice-pulse-dot" />
              {voice.recording ? (
                <span>
                  正在录音（{String(Math.floor(voice.seconds / 60)).padStart(2, '0')}:
                  {String(voice.seconds % 60).padStart(2, '0')} ·{' '}
                  {voice.mode === 'server' ? '云端中文识别' : '浏览器识别'}）
                  {voice.interimText ? `：${voice.interimText}` : '，说完请再次点击麦克风结束'}
                </span>
              ) : (
                <span>正在将语音转写为文字…</span>
              )}
              {voice.recording && (
                <button type="button" className="btn btn-sm" onClick={() => void voice.stop()}>
                  完成录音
                </button>
              )}
            </div>
          )}

          <div className="composer-box">
            {dragOver && (
              <div className="composer-drop-mask">
                <Icon name="upload" size="md" />
                <span>松开即可上传医疗报告（PDF / Word / TXT）或化验单 / 患处图片</span>
              </div>
            )}

            {attachments.length > 0 && (
              <div className="attach-list">
                {attachments.map((att) => (
                  <div
                    key={att.id}
                    className={`attach-chip${att.status === 'error' ? ' is-error' : ''}${previewAttachId === att.id ? ' is-previewing' : ''}`}
                  >
                    {att.parsed?.preview_url ? (
                      <img
                        className="attach-thumb"
                        src={att.parsed.preview_url}
                        alt={att.filename}
                      />
                    ) : (
                      <span className="attach-icon">
                        <Icon name={att.kind === 'image' ? 'image' : 'file'} size="sm" />
                      </span>
                    )}
                    <div className="attach-info">
                      <span className="attach-name" title={att.filename}>
                        {att.filename}
                      </span>
                      <span className="attach-sub">
                        {att.status === 'uploading'
                          ? att.kind === 'image'
                            ? '视觉模型识别中…'
                            : '报告解析中…'
                          : att.status === 'error'
                            ? att.error || '解析失败'
                            : att.parsed
                              ? `${att.parsed.ocr_used && att.kind === 'document' ? '扫描件OCR · ' : ''}${att.parsed.pages ? `${att.parsed.pages}页 · ` : ''}已提取 ${att.parsed.char_count} 字`
                              : ''}
                      </span>
                    </div>
                    {att.status === 'ready' && att.parsed && (
                      <button
                        type="button"
                        className="attach-act"
                        title="查看或校对提取内容"
                        onClick={() =>
                          setPreviewAttachId((cur) => (cur === att.id ? null : att.id))
                        }
                      >
                        <Icon name="eye" size="sm" />
                      </button>
                    )}
                    <button
                      type="button"
                      className="attach-act"
                      title="移除附件"
                      onClick={() => removeAttachment(att.id)}
                    >
                      <Icon name="x" size="sm" />
                    </button>
                  </div>
                ))}
              </div>
            )}

            {detectedLabMetrics.length > 0 && (
              <div className="attach-metrics-bar">
                <Icon name="trending" size="sm" />
                <span className="attach-metrics-text">
                  自动识别到 {detectedLabMetrics.length} 项化验指标：
                  {detectedLabMetrics
                    .slice(0, 3)
                    .map((m) => `${m.label} ${m.value}${m.unit}`)
                    .join(' · ')}
                  {detectedLabMetrics.length > 3 ? ' 等' : ''}
                </span>
                {importedMetricsCount != null ? (
                  <button
                    type="button"
                    className="link-btn"
                    onClick={() => {
                      setProfileInitialTab('trends')
                      setShowProfileSheet(true)
                    }}
                  >
                    已收录 {importedMetricsCount} 项 · 查看趋势
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={importingMetrics}
                    onClick={() => void handleImportDetectedMetrics()}
                  >
                    {importingMetrics ? '收录中…' : '一键收录到健康趋势'}
                  </button>
                )}
              </div>
            )}

            {previewAttachment && previewAttachment.parsed && (
              <div className="attach-preview-box">
                <div className="attach-preview-head">
                  <span>
                    已提取内容预览（{previewAttachment.filename}
                    {previewAttachment.parsed.model
                      ? ` · ${previewAttachment.parsed.model.split('/').pop()}`
                      : ''}
                    ，可直接校对修改）：
                  </span>
                  <button
                    type="button"
                    className="link-btn"
                    onClick={() => setPreviewAttachId(null)}
                  >
                    收起
                  </button>
                </div>
                <textarea
                  rows={4}
                  value={previewAttachment.parsed.extracted_text}
                  onChange={(e) => updateAttachmentText(previewAttachment.id, e.target.value)}
                />
              </div>
            )}

            <div className="composer-inner">
              <div className="composer-tools">
                <button
                  type="button"
                  className="btn btn-icon composer-tool-btn"
                  title="上传医疗报告（PDF/Word/TXT）或检查图片（支持拖拽与 Ctrl+V 粘贴图片）"
                  aria-label="上传医疗报告或图片"
                  disabled={loading || attachments.length >= 5}
                  onClick={() => fileInputRef.current?.click()}
                >
                  <Icon name="paperclip" size="sm" />
                </button>
                <button
                  type="button"
                  className={`btn btn-icon composer-tool-btn voice-btn${voice.recording ? ' is-recording' : ''}`}
                  title={
                    voice.recording
                      ? '点击停止录音并识别'
                      : activeModel?.asr_supported
                        ? '语音输入（云端中文语音识别）'
                        : '语音输入（浏览器语音识别）'
                  }
                  aria-label={voice.recording ? '停止录音' : '语音输入'}
                  disabled={loading || voice.transcribing}
                  onClick={voice.toggle}
                >
                  <Icon
                    name={voice.transcribing ? 'refresh' : 'mic'}
                    size="sm"
                    className={voice.transcribing ? 'spin' : ''}
                  />
                </button>
              </div>
              <label className="sr-only" htmlFor="chat-input">
                请输入你的医疗问题
              </label>
              <textarea
                id="chat-input"
                ref={inputRef}
                rows={1}
                value={input}
                placeholder={
                  readyAttachments.length > 0
                    ? '可补充提问（留空发送将自动为您解读已上传的报告/图片）…'
                    : '描述症状、粘贴化验单图片、上传报告，或点击麦克风语音提问…'
                }
                onChange={(e) => setInput(e.target.value)}
                onPaste={(e) => {
                  const items = Array.from(e.clipboardData?.items || [])
                  const imgFiles: File[] = []
                  for (const item of items) {
                    if (item.kind === 'file' && item.type.startsWith('image/')) {
                      const f = item.getAsFile()
                      if (f) {
                        const ext = (f.type.split('/')[1] || 'png').replace('jpeg', 'jpg')
                        imgFiles.push(
                          new File([f], `剪贴板图片-${new Date().toTimeString().slice(0, 8).replace(/:/g, '')}.${ext}`, {
                            type: f.type,
                          }),
                        )
                      }
                    }
                  }
                  if (imgFiles.length > 0) {
                    e.preventDefault()
                    void handleFilesSelected(imgFiles)
                  }
                }}
                onInput={(e) => {
                  const el = e.currentTarget
                  el.style.height = 'auto'
                  el.style.height = `${Math.min(el.scrollHeight, 160)}px`
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                    e.preventDefault()
                    send(input)
                  }
                }}
              />
              {loading ? (
                <button className="btn" type="button" onClick={stopGeneration}>
                  <Icon name="stop" size="sm" />
                  停止
                </button>
              ) : (
                <button
                  className="btn btn-accent"
                  type="submit"
                  disabled={
                    uploadingCount > 0 ||
                    voice.transcribing ||
                    (!input.trim() && readyAttachments.length === 0)
                  }
                >
                  <Icon name="send" size="sm" />
                  发送
                </button>
              )}
            </div>
          </div>
          <p className="composer-hint">
            支持语音输入、拖拽/粘贴化验单图片与 PDF/Word 医疗报告；证据不足时系统会先追问，不会硬答。
          </p>
        </form>
      </main>

      <EvidencePanel
        payload={evidencePayload}
        activeCite={activeCite}
        openBlocks={openBlocks}
        onToggleBlock={(k) => {
          setOpenBlocks((b) => ({ ...b, [k]: !b[k] }))
          // 清掉角标定位：否则每次折叠都会被强制滚回那张证据卡
          setActiveCite(null)
        }}
        onSelectCite={(n) => {
          if (activeIdx !== null) focusMessage(activeIdx, n)
        }}
        onClose={() => onSetEvidenceOpen(false)}
      />

      {showSummaryModal && (
        <>
          <div className="backdrop" onClick={() => setShowSummaryModal(false)} />
          <CaseSummaryModal
            conversationTitle={conversationTitle}
            messages={messages}
            patientProfile={patientProfile}
            onClose={() => setShowSummaryModal(false)}
          />
        </>
      )}

      {showProfileSheet && (
        <>
          <div className="backdrop" onClick={() => setShowProfileSheet(false)} />
          <PatientProfileSheet
            profile={patientProfile ?? null}
            initialTab={profileInitialTab}
            onSaved={(next) => onProfileChange?.(next)}
            onAskTrends={(promptText) => {
              setInput(promptText)
              window.requestAnimationFrame(() => inputRef.current?.focus())
            }}
            onClose={() => setShowProfileSheet(false)}
          />
        </>
      )}
    </>
  )
}