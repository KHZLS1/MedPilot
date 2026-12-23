/**
 * 智能分诊 / 预约挂号 / AI 配置 / 运行观测 的 API 封装（阶段七）。
 *
 * 所有请求都走 `apiFetch`（见 ./client.ts）：除登录/注册外一律需要 Bearer token，
 * 管理员接口（/api/admin/*）还要求 role=admin，否则后端返回 403。
 */
import { apiFetch } from './client'

export interface DepartmentOption {
  id: number
  name: string
  description: string
  doctor_count: number
}

export interface TriageDoctor {
  id: number
  name: string
  title: string
  specialty: string
  fee: number
}

export interface TriageSlot {
  id: number
  doctor_id: number
  doctor_name: string
  work_date: string
  period: string
  remain_num: number
  total_num: number
}

export interface TriageSource {
  index: number
  department: string
  title: string
  source: string
  snippet: string
}

export interface EmergencyInfo {
  category: string
  matched: string
  answer: string
}

export interface TriageResult {
  record_id: number | null
  department: string
  confidence: number
  urgency: 'emergency' | 'urgent' | 'routine'
  reason: string
  symptoms: string[]
  candidates: string[]
  doctors: TriageDoctor[]
  slots: TriageSlot[]
  sources: TriageSource[]
  trace: Array<Record<string, unknown>>
  tool_calls: Array<Record<string, unknown>>
  safety: EmergencyInfo | null
}

export interface Appointment {
  id: number
  schedule_id: number | null
  triage_id: number | null
  doctor_name: string
  department_name: string
  work_date: string
  period: string
  fee: number
  status: 'booked' | 'cancelled'
  created_at: string | null
}

export interface AiConfigResponse {
  values: Record<string, string>
  defaults: Record<string, string>
  api_key_set: boolean
}

export interface AiTestResult {
  ok: boolean
  model?: string
  reply?: string
  error?: string
  elapsed_ms: number
}

export interface LlmProvider {
  id: string
  name: string
  en_name: string
  description: string
  base_url: string
  default_model: string
  vision_model?: string
  asr_model?: string
  models: string[]
  requires_api_key: boolean
  docs_url: string
  badge: string
  is_custom: boolean
  is_active: boolean
  configured: boolean
  saved_base_url: string
  saved_model: string
  saved_aux_model: string
  saved_vision_model?: string
  saved_temperature: string
  api_key_set: boolean
  api_key_masked: string
  api_key_source: 'saved' | 'env' | 'personal' | 'none'
  updated_at?: string | null
}

export interface ActiveLlmInfo {
  provider_id: string
  provider_name: string
  base_url: string
  model: string
  aux_model: string
  vision_model?: string
  vision_supported?: boolean
  vision_provider_id?: string
  vision_provider_name?: string
  vision_provider_binding?: string
  asr_model?: string
  asr_supported?: boolean
  asr_provider_id?: string
  asr_provider_name?: string
  asr_provider_binding?: string
  temperature: string
  api_key_set: boolean
  api_key_masked: string
}

export interface LlmProvidersResponse {
  scope?: 'global' | 'personal'
  has_personal_override?: boolean
  active_provider: string
  active: ActiveLlmInfo
  presets: LlmProvider[]
  custom_providers: LlmProvider[]
}

export interface SaveLlmProviderPayload {
  name?: string
  description?: string
  base_url: string
  model: string
  aux_model?: string
  vision_model?: string
  temperature?: string
  api_key?: string
  clear_api_key?: boolean
  activate?: boolean
}

export interface CreateCustomLlmPayload extends SaveLlmProviderPayload {
  id?: string
  name: string
}

export interface TestLlmPayload {
  provider_id?: string
  base_url?: string
  model?: string
  api_key?: string
}

export interface AgentRun {
  id: number
  user_id: number | null
  kind: string
  status: string
  question: string
  answer_chars: number
  elapsed_ms: number
  model: string | null
  sources_count: number
  error: string | null
  created_at: string | null
}

export interface RunStats {
  total: number
  ok: number
  success_rate: number
  avg_elapsed_ms: number
  by_kind: Record<string, number>
  by_status: Record<string, number>
}

export interface TriageStats {
  total: number
  emergency: number
  converted: number
  conversion_rate: number
  avg_confidence: number
  top_departments: Array<{ name: string; count: number }>
}

export interface AdminUser {
  id: number
  username: string
  role: 'user' | 'admin'
  created_at: string | null
}

export interface AdminScheduleSummary {
  days: number
  from_date: string
  to_date: string
  total_slots: number
  total_remain: number
  total_capacity: number
  created?: number
  by_department: Array<{
    department: string
    slots: number
    remain: number
    total: number
  }>
  upcoming: Array<{
    id: number
    department: string
    doctor_name: string
    doctor_title: string
    work_date: string
    period: string
    remain_num: number
    total_num: number
  }>
}

/** 把后端 detail 抠成一句人话；FastAPI 的 422 是数组形态。 */
async function readError(res: Response, fallback: string): Promise<string> {
  try {
    const body = await res.json()
    const detail = body?.detail
    if (typeof detail === 'string') return detail
    if (Array.isArray(detail) && detail[0]?.msg) return String(detail[0].msg)
  } catch {
    /* 非 JSON 响应，用兜底文案 */
  }
  return fallback
}

async function jsonOrThrow<T>(res: Response, fallback: string): Promise<T> {
  if (!res.ok) throw new Error(await readError(res, `${fallback}（${res.status}）`))
  return (await res.json()) as T
}

// ===== 分诊与预约 =====

export async function fetchTriageOptions(): Promise<DepartmentOption[]> {
  const res = await apiFetch('/api/triage/options', { cache: 'no-store' })
  const data = await jsonOrThrow<{ departments: DepartmentOption[] }>(res, '加载科室失败')
  return data.departments
}

export async function submitTriage(payload: {
  question: string
  age?: number | null
  sex?: string | null
  duration?: string | null
}): Promise<TriageResult> {
  const res = await apiFetch('/api/triage', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  return jsonOrThrow<TriageResult>(res, '分诊失败')
}

export async function bookAppointment(schedule_id: number, triage_id?: number | null): Promise<Appointment> {
  const res = await apiFetch('/api/appointments', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ schedule_id, triage_id: triage_id ?? null }),
  })
  return jsonOrThrow<Appointment>(res, '预约失败')
}

export async function fetchAppointments(): Promise<Appointment[]> {
  const res = await apiFetch('/api/appointments', { cache: 'no-store' })
  const data = await jsonOrThrow<{ appointments: Appointment[] }>(res, '加载预约失败')
  return data.appointments
}

export async function cancelAppointment(id: number): Promise<Appointment> {
  const res = await apiFetch(`/api/appointments/${id}`, { method: 'DELETE' })
  return jsonOrThrow<Appointment>(res, '取消失败')
}

// ===== 大模型多厂商配置（所有已登录用户） =====

export async function fetchLlmProviders(): Promise<LlmProvidersResponse> {
  const res = await apiFetch('/api/llm/providers', { cache: 'no-store' })
  return jsonOrThrow<LlmProvidersResponse>(res, '加载大模型配置失败')
}

export async function saveLlmProvider(
  providerId: string,
  payload: SaveLlmProviderPayload,
): Promise<LlmProvidersResponse> {
  const res = await apiFetch(`/api/llm/providers/${encodeURIComponent(providerId)}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  return jsonOrThrow<LlmProvidersResponse>(res, '保存大模型配置失败')
}

export async function createCustomLlmProvider(
  payload: CreateCustomLlmPayload,
): Promise<LlmProvidersResponse> {
  const res = await apiFetch('/api/llm/providers', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  return jsonOrThrow<LlmProvidersResponse>(res, '创建自定义厂商失败')
}

export async function activateLlmProvider(providerId: string): Promise<LlmProvidersResponse> {
  const res = await apiFetch(`/api/llm/providers/${encodeURIComponent(providerId)}/activate`, {
    method: 'POST',
  })
  return jsonOrThrow<LlmProvidersResponse>(res, '切换默认大模型失败')
}

export async function deleteLlmProvider(providerId: string): Promise<LlmProvidersResponse> {
  const res = await apiFetch(`/api/llm/providers/${encodeURIComponent(providerId)}`, {
    method: 'DELETE',
  })
  return jsonOrThrow<LlmProvidersResponse>(res, '删除厂商配置失败')
}

export async function testLlmProvider(payload?: TestLlmPayload): Promise<AiTestResult> {
  const res = await apiFetch('/api/llm/test', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload ?? {}),
  })
  return jsonOrThrow<AiTestResult>(res, '连通性测试失败')
}

export async function updateMultimodalBindings(payload: {
  vision_provider: string
  asr_provider: string
}): Promise<LlmProvidersResponse> {
  const res = await apiFetch('/api/llm/multimodal', {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  return jsonOrThrow<LlmProvidersResponse>(res, '更新多模态厂商绑定失败')
}

export async function resetPersonalLlm(): Promise<LlmProvidersResponse> {
  const res = await apiFetch('/api/llm/personal', { method: 'DELETE' })
  return jsonOrThrow<LlmProvidersResponse>(res, '恢复系统默认模型失败')
}

// ===== 管理端：AI 配置与运行观测 =====

export async function fetchAiConfig(): Promise<AiConfigResponse> {
  const res = await apiFetch('/api/admin/ai-config', { cache: 'no-store' })
  return jsonOrThrow<AiConfigResponse>(res, '加载 AI 配置失败')
}

export async function saveAiConfig(values: Record<string, string>): Promise<AiConfigResponse & { updated: number }> {
  const res = await apiFetch('/api/admin/ai-config', {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ values }),
  })
  return jsonOrThrow<AiConfigResponse & { updated: number }>(res, '保存 AI 配置失败')
}

export async function testAiConfig(): Promise<AiTestResult> {
  const res = await apiFetch('/api/admin/ai-config/test', { method: 'POST' })
  return jsonOrThrow<AiTestResult>(res, '测试失败')
}

export async function fetchRuns(limit = 50, kind?: string): Promise<AgentRun[]> {
  const query = new URLSearchParams({ limit: String(limit) })
  if (kind) query.set('kind', kind)
  const res = await apiFetch(`/api/admin/runs?${query.toString()}`, { cache: 'no-store' })
  const data = await jsonOrThrow<{ runs: AgentRun[] }>(res, '加载运行记录失败')
  return data.runs
}

export async function fetchRunStats(days = 7): Promise<RunStats> {
  const res = await apiFetch(`/api/admin/runs/stats?days=${days}`, { cache: 'no-store' })
  return jsonOrThrow<RunStats>(res, '加载运行统计失败')
}

export async function fetchTriageStats(days = 7): Promise<TriageStats> {
  const res = await apiFetch(`/api/admin/triage/stats?days=${days}`, { cache: 'no-store' })
  return jsonOrThrow<TriageStats>(res, '加载分诊统计失败')
}

export async function fetchAdminUsers(): Promise<AdminUser[]> {
  const res = await apiFetch('/api/admin/users', { cache: 'no-store' })
  const data = await jsonOrThrow<{ users: AdminUser[] }>(res, '加载用户列表失败')
  return data.users
}

export async function updateAdminUserRole(userId: number, role: 'user' | 'admin'): Promise<AdminUser> {
  const res = await apiFetch(`/api/admin/users/${userId}/role`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ role }),
  })
  return jsonOrThrow<AdminUser>(res, '调整角色失败')
}

export async function fetchAdminSchedules(days = 7): Promise<AdminScheduleSummary> {
  const res = await apiFetch(`/api/admin/schedules?days=${days}`, { cache: 'no-store' })
  return jsonOrThrow<AdminScheduleSummary>(res, '加载排班总览失败')
}

export async function replenishAdminSchedules(days = 7): Promise<AdminScheduleSummary> {
  const res = await apiFetch(`/api/admin/schedules/replenish?days=${days}`, { method: 'POST' })
  return jsonOrThrow<AdminScheduleSummary>(res, '滚动补齐排班失败')
}
