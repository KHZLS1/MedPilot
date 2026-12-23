// SSE 流式问答客户端 + 会话管理 API
// 后端 /api/chat 用 POST + SSE 返回，前端用 fetch + ReadableStream 解析
//
// ⚠️ 全部请求走 `apiFetch`（见 ./client.ts）而不是裸 fetch：阶段五之后除
// `/api/health` 外的接口都要 Bearer token，散落的 fetch 迟早漏带一个。
// 它对 SSE 同样适用 —— 决策 A 的前提正是「fetch 可以自定义 header」。
import { apiFetch, readErrorDetail } from './client'

export interface Source {
  index: number
  department: string
  title: string
  source: string
  snippet: string
  full_text?: string
}

/** 检索链路单步记录（后端 trace 事件推送，字段随节点不同而变） */
export interface TraceStep {
  step: string
  [key: string]: unknown   // query / recalled / top_k / source / confidence / reason ...
}

/**
 * 单节点墙钟耗时（阶段六 Step 0，后端 timings 事件推送）。
 *
 * 与 TraceStep 分开：trace 是"做了什么"的语义，timings 是"花了多久"的度量。
 * 混在一起会让 eval_dialogue 的 trace 断言变脆，所以后端走独立事件、前端也独立存。
 */
export interface NodeTiming {
  /** 节点名（rewrite / route / retrieve / rerank / grade / generate ...） */
  node: string
  /** 墙钟毫秒 */
  ms: number
}

/** 证据不足时后端中断追问（阶段二）。后端 interrupt() 的 value 原样透传。 */
export interface ClarificationRequest {
  type: 'clarification_request'
  message: string
  top_score?: number
}

/** 忠实性校验对回答的修正（阶段四）：剥除越界引用编号 / 追加提示后的完整文本 */
export interface CorrectionPayload {
  answer: string
  invalid_citations: number[]
  verdict: string
}

export interface Conversation {
  id: number
  title: string
  created_at: string
  updated_at: string
}

export interface ChatMessageMeta {
  reasoning?: string
  elapsed_ms?: number
  rewrite?: string
  trace?: TraceStep[]
  timings?: NodeTiming[]
  emergency?: EmergencyEvent
}

export interface ChatMessageData {
  id: number
  conversation_id: number
  role: 'user' | 'assistant'
  content: string
  sources?: Source[] | null
  meta?: ChatMessageMeta | null
  created_at: string
  /** 本条消息是否已有反馈（后端返回 {id, thumbs}），assistant 消息可为 null */
  feedback?: { id: number; thumbs: 'up' | 'down' } | null
  /** 本条是否为证据不足的追问话术（阶段二）：刷新后据此恢复「🔎 请补充信息」徽章 */
  is_clarification?: boolean
}

/** 后端急症安全网显式事件（替代前端正则/120 子串猜测） */
export interface EmergencyEvent {
  category: string
  matched: string
}

/** 患者结构化健康档案（年龄、性别、身高体重、既往临床病史） */
export interface PatientProfile {
  age: number | null
  sex: string
  height_cm: number | null
  weight_kg: number | null
  chronic_conditions: string[]
  allergies: string[]
  medications: string
  other_history: string
  updated_at?: string | null
  has_data?: boolean
}

export function hasPatientProfile(p: PatientProfile | null | undefined): boolean {
  if (!p) return false
  return Boolean(
    p.age != null ||
      (p.sex && p.sex.trim()) ||
      p.height_cm != null ||
      p.weight_kg != null ||
      (p.chronic_conditions && p.chronic_conditions.length > 0) ||
      (p.allergies && p.allergies.length > 0) ||
      (p.medications && p.medications.trim()) ||
      (p.other_history && p.other_history.trim()),
  )
}

export function formatPatientProfileSummary(p: PatientProfile | null | undefined): string {
  if (!p) return ''
  const parts: string[] = []
  if (p.sex) parts.push(p.sex)
  if (p.age != null) parts.push(`${p.age}岁`)
  if (p.height_cm && p.weight_kg) {
    const bmi = p.weight_kg / Math.pow(p.height_cm / 100, 2)
    parts.push(`BMI ${bmi.toFixed(1)}`)
  }
  if (p.chronic_conditions.length > 0) parts.push(`既往：${p.chronic_conditions.slice(0, 3).join('、')}`)
  if (p.allergies.length > 0) parts.push(`过敏：${p.allergies.slice(0, 2).join('、')}`)
  if (p.medications.trim()) parts.push(`用药：${p.medications.trim().slice(0, 24)}`)
  return parts.join(' · ')
}

/** 传给 POST /api/chat 的已解析附件结构 */
export interface ChatAttachmentPayload {
  filename: string
  kind: 'document' | 'image'
  extracted_text: string
}

export interface DetectedLabMetric {
  key: string
  label: string
  value: number
  unit: string
  ref_low: number
  ref_high: number
  status: 'low' | 'normal' | 'high'
  category: string
}

/** POST /api/chat/attachments 解析返回 */
export interface ParsedAttachment {
  kind: 'document' | 'image'
  filename: string
  size_bytes: number
  extracted_text: string
  char_count: number
  truncated: boolean
  pages?: number | null
  ocr_used?: boolean
  width?: number | null
  height?: number | null
  preview_url?: string | null
  model?: string | null
  detected_metrics?: DetectedLabMetric[]
  elapsed_ms: number
}

/** 助手消息落库后回传的元信息（message_id 事件） */
export interface PersistedMessageMeta {
  id: number
  /** 落库时间（服务端）。显示"系统回复时间"以它为准，见后端 main.py 的说明 */
  created_at: string | null
  /** 本轮回答总耗时（毫秒，后端单调时钟测得） */
  elapsed_ms?: number
}

interface SSEEvent {
  type:
    | 'token'
    | 'reasoning'
    | 'stage'
    | 'elapsed'
    | 'sources'
    | 'error'
    | 'conversation_id'
    | 'message_id'
    | 'rewrite'
    | 'trace'
    | 'timings'
    | 'clarification_request'
    | 'correction'
    | 'emergency'
  data:
    | string
    | Source[]
    | number
    | TraceStep[]
    | NodeTiming[]
    | ClarificationRequest
    | CorrectionPayload
    | PersistedMessageMeta
    | EmergencyEvent
}

/**
 * 流式问答（支持多轮上下文）
 * @param question 用户问题
 * @param conversationId 会话ID（可选，不传则后端自动新建会话）
 * @param onToken  每收到一段文本时的回调
 * @param onSources 收到引用来源时的回调
 * @param onConversationId 收到会话ID时的回调（新建会话时触发）
 * @param onError  出错回调
 * @param onRewrite 收到改写后检索词时的回调（可选）
 * @param onClarification 证据不足时后端中断追问的回调（可选）。
 *        收到它即本轮结束（无 token / sources），用户下一条输入会作为补充恢复对话
 * @param onTrace  收到检索链路各步（累计数组）时的回调（可选）
 * @param onMessageId 收到本条助手消息落库元信息时的回调（可选）
 *        —— 没有它，刚生成完的回答拿不到 message_id，👍/👎 按钮就不渲染；
 *        也拿不到服务端落库时间，"系统回复时间"就只能用客户端本地时钟，
 *        刷新后同一个回答的时间会跳变
 * @param onStreamEnd 流结束回调（可选）
 * @param onCorrection 忠实性校验改了回答文本时的回调（可选，阶段四）。
 *        收到即**整段替换**已显示的回答（token 事件只能追加，这是唯一能反映
 *        "剥除越界引用编号"的入口）。不传时行为与之前完全一致
 * @param onTimings 收到各节点墙钟耗时时的回调（可选，阶段六 Step 0）。
 *        后端只在 sources 之前推**一次**（累计数组），前端整体替换即可
 * @param signal  用于中止请求（可选）
 */
export async function streamChat(
  question: string,
  conversationId: number | null,
  onToken: (text: string) => void,
  onSources: (sources: Source[]) => void,
  onConversationId: (id: number) => void,
  onError: (msg: string) => void,
  onRewrite?: (q: string) => void,
  onClarification?: (c: ClarificationRequest) => void,
  onTrace?: (steps: TraceStep[]) => void,
  onMessageId?: (meta: PersistedMessageMeta) => void,
  onStreamEnd?: () => void,
  onCorrection?: (c: CorrectionPayload) => void,
  onTimings?: (timings: NodeTiming[]) => void,
  signal?: AbortSignal,
  onEmergency?: (e: EmergencyEvent) => void,
  onReasoning?: (text: string) => void,
  onStage?: (stage: string) => void,
  onElapsed?: (ms: number) => void,
  attachments?: ChatAttachmentPayload[],
) {
  const res = await apiFetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      question,
      conversation_id: conversationId,
      ...(attachments && attachments.length > 0 ? { attachments } : {}),
    }),
    cache: 'no-store',
    signal,
  })

  if (!res.ok) {
    onError(await readErrorDetail(res, `请求失败: ${res.status} ${res.statusText}`))
    return
  }
  if (!res.body) {
    onError('响应流为空')
    return
  }

  const dispatchRawEvent = (rawEvent: string) => {
    const lines = rawEvent.split('\n')
    const dataLines = lines
      .filter((l) => l.startsWith('data:'))
      .map((l) => l.slice(5).trimStart())
    if (dataLines.length === 0) return

    const payload = dataLines.join('\n')
    try {
      const evt: SSEEvent = JSON.parse(payload)
      if (evt.type === 'token' && typeof evt.data === 'string') {
        onToken(evt.data)
      } else if (evt.type === 'reasoning' && typeof evt.data === 'string') {
        onReasoning?.(evt.data)
      } else if (evt.type === 'stage' && typeof evt.data === 'string') {
        onStage?.(evt.data)
      } else if (evt.type === 'elapsed' && typeof evt.data === 'number') {
        onElapsed?.(evt.data)
      } else if (evt.type === 'emergency' && evt.data && typeof evt.data === 'object') {
        onEmergency?.(evt.data as EmergencyEvent)
      } else if (evt.type === 'rewrite' && typeof evt.data === 'string') {
        onRewrite?.(evt.data)
      } else if (evt.type === 'clarification_request' && evt.data && typeof evt.data === 'object') {
        onClarification?.(evt.data as ClarificationRequest)
      } else if (evt.type === 'trace' && Array.isArray(evt.data)) {
        onTrace?.(evt.data as TraceStep[])
      } else if (evt.type === 'timings' && Array.isArray(evt.data)) {
        onTimings?.(evt.data as NodeTiming[])
      } else if (evt.type === 'correction' && evt.data && typeof evt.data === 'object') {
        onCorrection?.(evt.data as CorrectionPayload)
      } else if (evt.type === 'sources' && Array.isArray(evt.data)) {
        onSources(evt.data as Source[])
      } else if (evt.type === 'conversation_id' && typeof evt.data === 'number') {
        onConversationId(evt.data)
      } else if (evt.type === 'message_id' && evt.data && typeof evt.data === 'object') {
        const meta = evt.data as PersistedMessageMeta
        if (typeof meta.id === 'number') {
          onMessageId?.({
            id: meta.id,
            created_at: meta.created_at ?? null,
            elapsed_ms: typeof meta.elapsed_ms === 'number' ? meta.elapsed_ms : undefined,
          })
        }
      } else if (evt.type === 'message_id' && typeof evt.data === 'number') {
        onMessageId?.({ id: evt.data, created_at: null })
      } else if (evt.type === 'error' && typeof evt.data === 'string') {
        onError(evt.data)
      }
    } catch (e) {
      console.error('SSE 解析失败:', e, payload)
    }
  }

  const reader = res.body.getReader()
  const decoder = new TextDecoder('utf-8')
  let buffer = ''

  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      buffer = buffer.replace(/\r\n|\r/g, '\n')

      let sep: number
      while ((sep = buffer.indexOf('\n\n')) !== -1) {
        const rawEvent = buffer.slice(0, sep)
        buffer = buffer.slice(sep + 2)
        dispatchRawEvent(rawEvent)
      }
    }
    // 冲刷流末尾残余字节与缺少尾 \n\n 的最后一条事件
    buffer += decoder.decode()
    buffer = buffer.replace(/\r\n|\r/g, '\n')
    if (buffer.trim()) {
      for (const rawEvent of buffer.split('\n\n')) {
        if (rawEvent.trim()) dispatchRawEvent(rawEvent)
      }
    }
  } finally {
    reader.releaseLock()
  }

  // 流正常结束，通知调用方
  onStreamEnd?.()
}

/**
 * 触发数据入库 (POST /api/ingest)
 */
export async function ingestData(limitPerFile: number = 500) {
  const res = await apiFetch('/api/ingest', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ limit_per_file: limitPerFile }),
  })
  if (!res.ok) {
    throw new Error(`入库失败: ${res.status}`)
  }
  return res.json()
}

export interface HealthResponse {
  status: 'ok' | 'degraded'
  backend_ok?: boolean
  milvus_ok?: boolean
  milvus_rows?: number | null
  milvus_error?: string | null
  milvus_uri: string
  collection: string
  data_dir?: string
}

/**
 * 健康检查
 *
 * 必须 no-store：这个接口的唯一用途就是"点一下看后端和向量库还活着没"，
 * 任何形式的缓存命中都会让按钮变成假动作。
 */
export async function checkHealth(): Promise<HealthResponse> {
  const res = await apiFetch('/api/health', { cache: 'no-store' })
  if (!res.ok) throw new Error(`健康检查失败: ${res.status}`)
  return res.json()
}

// ===== 会话管理 API =====

/** 获取会话列表 */
export async function getConversations(): Promise<Conversation[]> {
  const res = await apiFetch('/api/conversations')
  if (!res.ok) throw new Error(`获取会话列表失败: ${res.status}`)
  const data = await res.json()
  return data.conversations
}

/** 创建新会话 */
export async function createConversation(title?: string): Promise<Conversation> {
  const res = await apiFetch('/api/conversations', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ title }),
  })
  if (!res.ok) throw new Error(`创建会话失败: ${res.status}`)
  return res.json()
}

/** 删除会话 */
export async function deleteConversation(id: number): Promise<void> {
  const res = await apiFetch(`/api/conversations/${id}`, {
    method: 'DELETE',
  })
  if (!res.ok) throw new Error(`删除会话失败: ${res.status}`)
}

/** 更新会话标题 */
export async function updateConversation(id: number, title: string): Promise<Conversation> {
  const res = await apiFetch(`/api/conversations/${id}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ title }),
  })
  if (!res.ok) throw new Error(`更新会话失败: ${res.status}`)
  return res.json()
}

/** 获取会话消息列表 */
export async function getConversationMessages(id: number): Promise<ChatMessageData[]> {
  const res = await apiFetch(`/api/conversations/${id}/messages`)
  if (!res.ok) throw new Error(`获取消息失败: ${res.status}`)
  const data = await res.json()
  return data.messages
}

/** 提交回答反馈（顶/踩 + 可选纠错文本）。后端幂等：同一消息重复提交视为更新。 */
export async function submitFeedback(
  messageId: number,
  thumbs: 'up' | 'down',
  correctedAnswer?: string,
  comment?: string,
): Promise<{ feedback_id: number; thumbs: string }> {
  const res = await apiFetch('/api/feedback', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      message_id: messageId,
      thumbs,
      corrected_answer: correctedAnswer || null,
      comment: comment || null,
    }),
    cache: 'no-store',
  })
  if (!res.ok) throw new Error(await readErrorDetail(res, `反馈提交失败: ${res.status}`))
  return res.json()
}

/** 撤回反馈（撤销对某条助手消息的评价，供点错时反悔） */
export async function withdrawFeedback(messageId: number): Promise<void> {
  const res = await apiFetch(`/api/feedback/${messageId}`, {
    method: 'DELETE',
    cache: 'no-store',
  })
  if (!res.ok) throw new Error(await readErrorDetail(res, `撤回反馈失败: ${res.status}`))
}

/** 单条差评（含反查出的原始问题与用户纠错） */
export interface FeedbackItem {
  feedback_id: number
  message_id: number
  question: string | null
  answer_head: string | null
  answer_full?: string | null
  corrected_answer: string | null
  comment: string | null
  created_at: string | null
}

/** 反馈汇总 —— 人工介入的入口，见后端 GET /api/feedback/stats */
export interface FeedbackStats {
  total: number
  up: number
  down: number
  down_rate: number
  with_correction: number
  down_items: FeedbackItem[]
  /** 分页：当前页起点、是否还有下一页 */
  offset: number
  has_more: boolean
}

/**
 * 拉取差评汇总（分页）。
 *
 * 为什么需要它：`POST /api/feedback` 只把评价收进库，原来没有任何出口 ——
 * 用户点了 👎、甚至写了纠错，也从来没人读过。这个接口把差评连同
 * 「用户当时问的是什么」一起捞出来，反馈闭环才合上。
 */
export async function getFeedbackStats(
  limit = 50,
  offset = 0,
): Promise<FeedbackStats> {
  const res = await apiFetch(
    `/api/feedback/stats?limit=${limit}&offset=${offset}`,
    { cache: 'no-store' },
  )
  if (!res.ok) throw new Error(`获取反馈统计失败: ${res.status}`)
  return res.json()
}

// ===== 文档管理 API =====

export interface UploadedFile {
  id: number
  filename: string
  size_bytes: number
  size_mb: number
  extension: string
  file_path?: string
  uploaded_at: string | null
}

export async function listUploads(): Promise<UploadedFile[]> {
  const res = await apiFetch('/api/uploads')
  if (!res.ok) throw new Error(await readErrorDetail(res, `获取文档列表失败: ${res.status}`))
  const data = await res.json()
  return data.files
}

export async function uploadDocument(file: File): Promise<any> {
  const formData = new FormData()
  formData.append('file', file)
  const res = await apiFetch('/api/upload', {
    method: 'POST',
    body: formData,
  })
  if (!res.ok) throw new Error(await readErrorDetail(res, `上传失败: ${res.status}`))
  return res.json()
}

/** 删除已上传文档（按 id 精确删除，后端会同时清理磁盘文件与已入库向量） */
export async function deleteUpload(id: number): Promise<void> {
  const res = await apiFetch(`/api/uploads/${id}`, {
    method: 'DELETE',
  })
  if (!res.ok) throw new Error(await readErrorDetail(res, `删除失败: ${res.status}`))
}

// ===== 患者健康档案 API =====

export async function getPatientProfile(): Promise<PatientProfile> {
  const res = await apiFetch('/api/profile', { cache: 'no-store' })
  if (!res.ok) throw new Error(await readErrorDetail(res, `获取健康档案失败: ${res.status}`))
  return res.json()
}

export async function savePatientProfile(
  payload: Omit<PatientProfile, 'updated_at' | 'has_data'>,
): Promise<PatientProfile> {
  const res = await apiFetch('/api/profile', {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  if (!res.ok) throw new Error(await readErrorDetail(res, `保存健康档案失败: ${res.status}`))
  return res.json()
}

export async function clearPatientProfile(): Promise<PatientProfile> {
  const res = await apiFetch('/api/profile', { method: 'DELETE' })
  if (!res.ok) throw new Error(await readErrorDetail(res, `清空健康档案失败: ${res.status}`))
  return res.json()
}

// ===== 对话多模态（医疗报告/检查图片解析 + 语音转文字） =====

export async function uploadChatAttachment(file: File): Promise<ParsedAttachment> {
  const formData = new FormData()
  formData.append('file', file)
  const res = await apiFetch('/api/chat/attachments', {
    method: 'POST',
    body: formData,
  })
  if (!res.ok) throw new Error(await readErrorDetail(res, `附件解析失败: ${res.status}`))
  return res.json()
}

export async function transcribeAudio(
  blob: Blob,
  filename = 'voice.wav',
): Promise<{ text: string; model: string; elapsed_ms: number }> {
  const formData = new FormData()
  formData.append('file', blob, filename)
  const res = await apiFetch('/api/chat/transcribe', {
    method: 'POST',
    body: formData,
  })
  if (!res.ok) throw new Error(await readErrorDetail(res, `语音识别失败: ${res.status}`))
  return res.json()
}

// ===== 体检/化验指标趋势 API =====

export interface LabMetricCatalogItem {
  key: string
  label: string
  unit: string
  ref_low: number
  ref_high: number
  min_val: number
  max_val: number
  category: string
}

export interface LabTrendPoint {
  id: string
  recorded_at: string
  value: number
  status: 'low' | 'normal' | 'high'
  source_name: string
}

export interface LabTrendSeries {
  key: string
  label: string
  unit: string
  category: string
  ref_low: number
  ref_high: number
  latest_value: number
  latest_status: 'low' | 'normal' | 'high'
  latest_date: string
  delta: number | null
  points: LabTrendPoint[]
}

export interface LabTrendRecord {
  id: string
  key: string
  label: string
  value: number
  unit: string
  status: 'low' | 'normal' | 'high'
  recorded_at: string
  source_name: string
}

export interface LabTrendsResponse {
  catalog: LabMetricCatalogItem[]
  series: LabTrendSeries[]
  records: LabTrendRecord[]
  added?: number
}

export async function fetchLabTrends(): Promise<LabTrendsResponse> {
  const res = await apiFetch('/api/labs/metrics', { cache: 'no-store' })
  if (!res.ok) throw new Error(await readErrorDetail(res, `获取化验指标趋势失败: ${res.status}`))
  return res.json()
}

export async function addLabMetrics(payload: {
  recorded_at?: string
  source_name?: string
  items: Array<{ key: string; value: number }>
}): Promise<LabTrendsResponse> {
  const res = await apiFetch('/api/labs/metrics', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  if (!res.ok) throw new Error(await readErrorDetail(res, `保存化验指标失败: ${res.status}`))
  return res.json()
}

export async function deleteLabMetric(recordId: string): Promise<LabTrendsResponse> {
  const res = await apiFetch(`/api/labs/metrics/${encodeURIComponent(recordId)}`, {
    method: 'DELETE',
  })
  if (!res.ok) throw new Error(await readErrorDetail(res, `删除化验记录失败: ${res.status}`))
  return res.json()
}

// ===== 临床计算器 API =====

export type ClinicalToolId = 'bmi' | 'egfr' | 'pediatric_dose' | 'bp' | 'hba1c'

export interface ClinicalCalcResult {
  tool: ClinicalToolId
  title: string
  value_display: string
  category: string
  level: 'ok' | 'info' | 'warn' | 'danger'
  summary: string
  details: string[]
  warning: string
  disclaimer: string
}

export async function calculateClinicalTool(
  tool: ClinicalToolId,
  params: Record<string, string | number>,
): Promise<ClinicalCalcResult> {
  const res = await apiFetch('/api/tools/calculate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ tool, params }),
  })
  if (!res.ok) throw new Error(await readErrorDetail(res, `计算失败: ${res.status}`))
  return res.json()
}

// ===== SSE 流式入库 =====

export interface IngestProgress {
  type: 'start' | 'progress' | 'done' | 'error'
  total?: number
  done?: number
  progress?: number
  department?: string
  by_department?: Record<string, number>
  data?: string
}

export async function streamIngest(
  limitPerFile: number = 500,
  useCleaned: boolean = true,
  onProgress: (p: IngestProgress) => void,
  onError: (msg: string) => void,
  onDone: (total: number, byDept: Record<string, number>) => void,
) {
  const res = await apiFetch('/api/ingest-stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ limit_per_file: limitPerFile, use_cleaned: useCleaned }),
    cache: 'no-store',
  })

  if (!res.ok) {
    onError(await readErrorDetail(res, `请求失败: ${res.status}`))
    return
  }
  if (!res.body) {
    onError('响应流为空')
    return
  }

  const dispatchRaw = (rawEvent: string) => {
    const lines = rawEvent.split('\n')
    const dataLines = lines
      .filter((l) => l.startsWith('data:'))
      .map((l) => l.slice(5).trimStart())
    if (dataLines.length === 0) return

    try {
      const evt: IngestProgress = JSON.parse(dataLines.join('\n'))
      if (evt.type === 'progress' || evt.type === 'start') {
        onProgress(evt)
      } else if (evt.type === 'done') {
        onDone(evt.total || 0, evt.by_department || {})
      } else if (evt.type === 'error' && evt.data) {
        onError(evt.data)
      }
    } catch (e) {
      console.error('SSE 解析失败:', e)
    }
  }

  const reader = res.body.getReader()
  const decoder = new TextDecoder('utf-8')
  let buffer = ''

  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      buffer = buffer.replace(/\r\n|\r/g, '\n')

      let sep: number
      while ((sep = buffer.indexOf('\n\n')) !== -1) {
        const rawEvent = buffer.slice(0, sep)
        buffer = buffer.slice(sep + 2)
        dispatchRaw(rawEvent)
      }
    }
    buffer += decoder.decode()
    buffer = buffer.replace(/\r\n|\r/g, '\n')
    if (buffer.trim()) {
      for (const rawEvent of buffer.split('\n\n')) {
        if (rawEvent.trim()) dispatchRaw(rawEvent)
      }
    }
  } finally {
    reader.releaseLock()
  }
}
