import { useEffect, useRef, useState } from 'react'
import Chat from './components/Chat'
import Rail from './components/Rail'
import DocumentPanel from './components/DocumentPanel'
import FeedbackPanel from './components/FeedbackPanel'
import Triage from './components/Triage'
import AiConfigPanel from './components/AiConfigPanel'
import RunsPanel from './components/RunsPanel'
import CalculatorSheet from './components/CalculatorSheet'
import ChangePasswordModal from './components/ChangePasswordModal'
import {
  getConversations,
  deleteConversation,
  updateConversation,
  getConversationMessages,
  checkHealth,
  getPatientProfile,
  type Conversation,
  type ChatMessageData,
  type PatientProfile,
} from './api/chat'
import { ACTIVE_CONV_KEY, type AuthUser } from './api/client'
import { fetchLlmProviders, type ActiveLlmInfo } from './api/triage'

const THEME_KEY = 'medical-rag.theme'

function readStoredConvId(): number | null {
  const raw = localStorage.getItem(ACTIVE_CONV_KEY)
  if (raw === null) return null
  const n = Number(raw)
  return Number.isInteger(n) && n > 0 ? n : null
}

function readStoredTheme(): 'light' | 'dark' {
  return localStorage.getItem(THEME_KEY) === 'dark' ? 'dark' : 'light'
}

// 在模块作用域就把主题写到 <html> 上：放到 useEffect 里的话，
// 首帧会先按浅色画一遍再跳成深色，深色用户每次刷新都要闪一下白。
document.documentElement.dataset.theme = readStoredTheme()

type View = 'chat' | 'triage' | 'config' | 'runs'

export default function App({ user, onLogout }: { user: AuthUser; onLogout: () => void }) {
  const [conversations, setConversations] = useState<Conversation[]>([])
  const [activeConvId, setActiveConvId] = useState<number | null>(readStoredConvId)
  const [messages, setMessages] = useState<ChatMessageData[]>([])
  const [loadingMsgs, setLoadingMsgs] = useState(false)
  // 阶段七：工作台与分诊/配置/观测共用同一套外壳，只在这里切换主区内容。
  const [view, setView] = useState<View>('chat')

  const [healthText, setHealthText] = useState('检测中…')
  const [healthLabel, setHealthLabel] = useState('检测中…')
  const [healthOk, setHealthOk] = useState(true)
  const [healthChecking, setHealthChecking] = useState(false)
  const [healthAt, setHealthAt] = useState('')
  const [activeModel, setActiveModel] = useState<ActiveLlmInfo | null>(null)
  const [patientProfile, setPatientProfile] = useState<PatientProfile | null>(null)

  const [theme, setTheme] = useState<'light' | 'dark'>(readStoredTheme)
  const [navExpanded, setNavExpanded] = useState(false)
  const [evidenceOpen, setEvidenceOpen] = useState(true)
  const [showDocPanel, setShowDocPanel] = useState(false)
  const [showFbPanel, setShowFbPanel] = useState(false)
  const [showCalcSheet, setShowCalcSheet] = useState(false)
  const [showPwdModal, setShowPwdModal] = useState(false)
  const [triagePrefill, setTriagePrefill] = useState<{
    question: string
    autoSubmit?: boolean
    nonce: number
  } | null>(null)
  const [chatExternalPrompt, setChatExternalPrompt] = useState<{
    text: string
    nonce: number
  } | null>(null)

  async function refreshHealth() {
    setHealthChecking(true)
    try {
      const r = await checkHealth()
      const milvusOk = r.milvus_ok !== false
      if (!milvusOk) {
        setHealthLabel('向量库未连接')
        setHealthText(r.milvus_error || `Milvus 不可用（${r.milvus_uri}），请先启动 Docker 与 Milvus`)
        setHealthOk(false)
      } else if (typeof r.milvus_rows === 'number' && r.milvus_rows === 0) {
        setHealthLabel('知识库暂无数据')
        setHealthText(`Milvus 已连接（${r.milvus_uri}），但集合 ${r.collection} 当前为 0 条，请先执行入库`)
        setHealthOk(false)
      } else {
        const rowsHint =
          typeof r.milvus_rows === 'number' ? ` · 共 ${r.milvus_rows.toLocaleString('zh-CN')} 条` : ''
        setHealthLabel('知识库已连接')
        setHealthText(`Milvus: ${r.milvus_uri} · collection: ${r.collection}${rowsHint}`)
        setHealthOk(true)
      }
    } catch {
      setHealthLabel('后端未连接')
      setHealthText('后端未响应，请先启动 backend')
      setHealthOk(false)
    } finally {
      setHealthChecking(false)
      // 状态串成功/失败时都可能一字不变（Milvus 地址和 collection 不会变），
      // 只改文本的话点按钮等于没反应。记一个检查时刻，让每次刷新都有可见结果。
      setHealthAt(new Date().toLocaleTimeString('zh-CN', { hour12: false }))
    }
  }

  async function loadConversations(keepActive = false) {
    try {
      const list = await getConversations()
      setConversations(list)
      // 仅在需要开新对话时重置选中状态；刷新列表时保留当前会话，以免破坏多轮上下文
      if (!keepActive) {
        setActiveConvId(null)
        setMessages([])
      }
    } catch (e) {
      console.error('加载会话列表失败:', e)
    }
  }

  const selectSeqRef = useRef(0)

  async function selectConversation(id: number): Promise<boolean> {
    const seq = ++selectSeqRef.current
    setActiveConvId(id)
    setLoadingMsgs(true)
    try {
      const msgs = await getConversationMessages(id)
      if (seq !== selectSeqRef.current) return true
      setMessages(msgs)
      return true
    } catch (e) {
      if (seq !== selectSeqRef.current) return false
      console.error('加载消息失败:', e)
      setMessages([])
      return false
    } finally {
      if (seq === selectSeqRef.current) setLoadingMsgs(false)
    }
  }

  function handleCreate() {
    selectSeqRef.current++
    setActiveConvId(null)
    setMessages([])
    setNavExpanded(false)
  }

  async function handleDelete(id: number) {
    try {
      await deleteConversation(id)
      setConversations((prev) => prev.filter((c) => c.id !== id))
      if (activeConvId === id) {
        setActiveConvId(null)
        setMessages([])
      }
    } catch (e) {
      console.error('删除会话失败:', e)
    }
  }

  async function handleRename(id: number, newTitle: string) {
    try {
      const updated = await updateConversation(id, newTitle)
      setConversations((prev) => prev.map((c) => (c.id === id ? updated : c)))
    } catch (e) {
      console.error('重命名会话失败:', e)
    }
  }

  function handleStartTriageFromChat(chiefComplaint: string) {
    setTriagePrefill({
      question: chiefComplaint,
      autoSubmit: true,
      nonce: Date.now(),
    })
    setView('triage')
    setNavExpanded(false)
  }

  function handleInsertToChat(promptText: string) {
    setView('chat')
    setChatExternalPrompt({ text: promptText, nonce: Date.now() })
  }

  function handleConversationCreated(id: number) {
    setActiveConvId(id)
    loadConversations(true)   // 保留刚创建的会话，避免被清空成新对话
  }

  // 选中态落盘：新建/切换/删除会话都会经过这里，不用在每个 handler 里各写一遍。
  useEffect(() => {
    if (activeConvId === null) localStorage.removeItem(ACTIVE_CONV_KEY)
    else localStorage.setItem(ACTIVE_CONV_KEY, String(activeConvId))
  }, [activeConvId])

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    localStorage.setItem(THEME_KEY, theme)
  }, [theme])

  useEffect(() => {
    refreshHealth()
    fetchLlmProviders()
      .then((res) => setActiveModel(res.active))
      .catch(() => {
        /* 仅顶栏展示用，不阻塞主流程 */
      })
    getPatientProfile()
      .then(setPatientProfile)
      .catch(() => {
        /* 档案读取失败不阻塞主流程 */
      })
    // 必须 keepActive=true：默认的 loadConversations() 会把 activeConvId 清成 null，
    // 那正是"刷新后回到欢迎页"的成因。
    loadConversations(true)

    const stored = readStoredConvId()
    if (stored === null) return
    selectConversation(stored).then((ok) => {
      // 会话可能已被删除（或换了后端库）：恢复失败就退回新对话，
      // 否则会留一个发不出去的 stale id，之后每条消息都 404。
      if (!ok) setActiveConvId(null)
    })
  }, [])

  const activeConv = conversations.find((c) => c.id === activeConvId)
  const title = activeConv?.title || '新对话'

  return (
    <div
      className="app"
      data-nav={navExpanded ? 'expanded' : 'collapsed'}
      // 只有工作台需要证据栏；分诊/配置/观测都是整页内容，收起右栏让主区更宽
      data-evidence={view === 'chat' && evidenceOpen ? 'open' : 'closed'}
    >
      <Rail
        conversations={conversations}
        activeId={activeConvId}
        expanded={navExpanded}
        onToggleExpanded={() => setNavExpanded((v) => !v)}
        onSelect={(id) => {
          setView('chat')
          selectConversation(id)
          setNavExpanded(false)
        }}
        onCreate={() => {
          setView('chat')
          handleCreate()
        }}
        onDelete={handleDelete}
        onRename={handleRename}
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === 'light' ? 'dark' : 'light'))}
        onOpenDocs={() => setShowDocPanel(true)}
        onOpenFeedback={() => setShowFbPanel(true)}
        onOpenScreen={() => {
          window.location.hash = '#/screen'
        }}
        onOpenCalculator={() => {
          setShowCalcSheet(true)
          setNavExpanded(false)
        }}
        onOpenPassword={() => setShowPwdModal(true)}
        view={view}
        onOpenTriage={() => {
          setView('triage')
          setNavExpanded(false)
        }}
        onOpenConfig={() => {
          setView('config')
          setNavExpanded(false)
        }}
        onOpenRuns={() => {
          setView('runs')
          setNavExpanded(false)
        }}
        user={user}
        onLogout={onLogout}
      />

      {view === 'chat' ? (
        <Chat
          conversationId={activeConvId}
          conversationTitle={title}
          initialMessages={messages}
          loadingMsgs={loadingMsgs}
          onConversationCreated={handleConversationCreated}
          healthOk={healthOk}
          healthLabel={healthLabel}
          healthText={healthText}
          healthAt={healthAt}
          healthChecking={healthChecking}
          onRefreshHealth={refreshHealth}
          evidenceOpen={evidenceOpen}
          onSetEvidenceOpen={setEvidenceOpen}
          onOpenRail={() => setNavExpanded((v) => !v)}
          activeModel={activeModel}
          patientProfile={patientProfile}
          onProfileChange={setPatientProfile}
          onStartTriage={handleStartTriageFromChat}
          onOpenCalculator={() => setShowCalcSheet(true)}
          externalPrompt={chatExternalPrompt}
          onOpenConfig={() => {
            setView('config')
            setNavExpanded(false)
          }}
        />
      ) : view === 'triage' ? (
        <Triage
          patientProfile={patientProfile}
          asrSupported={Boolean(activeModel?.asr_supported)}
          prefill={triagePrefill}
        />
      ) : view === 'config' ? (
        <AiConfigPanel user={user} onActiveChange={setActiveModel} />
      ) : (
        <RunsPanel currentUserId={user.id} />
      )}

      {showDocPanel && (
        <>
          <div className="backdrop" onClick={() => setShowDocPanel(false)} />
          <DocumentPanel onClose={() => setShowDocPanel(false)} />
        </>
      )}
      {showFbPanel && (
        <>
          <div className="backdrop" onClick={() => setShowFbPanel(false)} />
          <FeedbackPanel onClose={() => setShowFbPanel(false)} />
        </>
      )}
      {showCalcSheet && (
        <>
          <div className="backdrop" onClick={() => setShowCalcSheet(false)} />
          <CalculatorSheet
            patientProfile={patientProfile}
            onInsertToChat={handleInsertToChat}
            onClose={() => setShowCalcSheet(false)}
          />
        </>
      )}
      {showPwdModal && (
        <ChangePasswordModal
          username={user.username}
          onClose={() => setShowPwdModal(false)}
        />
      )}
    </div>
  )
}