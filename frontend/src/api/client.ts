/**
 * 鉴权与会话存储 + 统一请求出口（阶段五 / T57）。
 *
 * 为什么必须收敛到一个 `apiFetch`
 * -----------------------------
 * 改动前 `api/chat.ts` 里 20 个函数各写各的 `fetch`。加鉴权后每多一个函数就多
 * 一次「忘记带 token」的机会，而它的报错形态是 **401 —— 和「token 过期」长得
 * 一模一样**，排查时只能一个个函数翻。收敛到一处之后，「带不带 token」这件事
 * 只有一个地方需要正确。
 *
 * 为什么是 Bearer header 而不是 cookie
 * ----------------------------------
 * 后端 `/api/chat` 是 `POST + fetch + ReadableStream`，不是 `EventSource`
 * （后者只能发 GET、不能自定义 header）。既然能带 header，就不需要 cookie ⇒
 * 不需要 CSRF 防护、不需要 SameSite/Secure 那一串配置。代价是 token 落在
 * `localStorage` 里，有 XSS 读取风险 —— 对本机/内网 demo 可接受，要上线应换成
 * `HttpOnly` cookie（vite proxy 让前后端同源，技术上完全可行）。
 */

export interface AuthUser {
  id: number
  username: string
  /** user | admin。admin 才能看反馈看板、管文档、看大屏 */
  role: string
}

export interface LoginResponse {
  access_token: string
  token_type: string
  expires_in: number
  user: AuthUser
}

const TOKEN_KEY = 'medical-rag.auth-token'

/**
 * 「当前在看哪个会话」的键。
 *
 * ⚠️ 它是**按浏览器**存的，不是按用户。A 登出、B 登录后 B 会拿着 A 的
 * conversation id 去请求，虽然归属校验会挡住（不会真读到数据），但体验是
 * 「一打开就报错」。所以登录成功与登出时都必须清掉。
 * `theme` / `intro-seen` 不清 —— 那是设备偏好，不是身份数据。
 *
 * 由 `App.tsx` 导入使用（而不是两边各写一份字面量）：写错一个字符不会报错，
 * 只会表现为「清了但没清干净」，是最难查的那类 bug。
 */
export const ACTIVE_CONV_KEY = 'medical-rag.active-conversation-id'

/**
 * 无人值守大屏的静态管理令牌（见 `vite-env.d.ts`）。留空 = 关闭该入口。
 */
export const KIOSK_ADMIN_TOKEN: string = import.meta.env.VITE_ADMIN_TOKEN || ''

// ⚠️ **只存 token，不缓存 user 对象**：`main.tsx` 在挂载时只要有 token 就一定调
// `fetchMe()` 向服务端要一份最新的（role 可能已被改），在那之前界面停在
// "正在校验登录状态…" ⇒ 缓存的那份从头到尾没人读，留着只会多一个会过期的副本。
let token: string | null = localStorage.getItem(TOKEN_KEY)

export function getToken(): string | null {
  return token
}

/** 登录成功后写入。顺带清掉上一个用户残留的会话选中态。 */
export function setSession(accessToken: string): void {
  token = accessToken
  localStorage.setItem(TOKEN_KEY, accessToken)
  localStorage.removeItem(ACTIVE_CONV_KEY)
}

export function clearSession(): void {
  token = null
  localStorage.removeItem(TOKEN_KEY)
  localStorage.removeItem(ACTIVE_CONV_KEY)
}

// ===== 401 广播 =====
// 任何一次请求拿到 401（token 过期/被删号）都要把界面推回登录页，
// 否则用户会停在一个「点什么都没反应」的界面上。

type Listener = () => void
const unauthorizedListeners = new Set<Listener>()

export function onUnauthorized(fn: Listener): () => void {
  unauthorizedListeners.add(fn)
  return () => {
    unauthorizedListeners.delete(fn)
  }
}

function notifyUnauthorized(): void {
  clearSession()
  unauthorizedListeners.forEach((fn) => fn())
}

export interface ApiFetchInit extends RequestInit {
  /** 仅无人值守大屏等显式只读场景开启，避免把静态管理令牌附带到所有未登录请求上 */
  kioskToken?: boolean
}

/**
 * 带鉴权的 fetch。**所有业务请求都要走它**（登录/注册除外 —— 那里的 401 是
 * 「密码错」而不是「登录态失效」，不能被当成掉线处理）。
 *
 * 凭证优先级：登录态的 Bearer token > 显式允许的大屏静态令牌。
 */
export async function apiFetch(input: string, init: ApiFetchInit = {}): Promise<Response> {
  const { kioskToken = false, ...rest } = init
  const headers = new Headers(rest.headers)
  if (token) {
    headers.set('Authorization', `Bearer ${token}`)
  } else if (kioskToken && KIOSK_ADMIN_TOKEN) {
    headers.set('X-Admin-Token', KIOSK_ADMIN_TOKEN)
  }

  const res = await fetch(input, { ...rest, headers })
  if (res.status === 401) notifyUnauthorized()
  return res
}

// ===== 鉴权接口 =====

/** 把后端 `detail` 抠成一句人话（FastAPI 的 422 是数组形态，得单独认） */
export async function readErrorDetail(res: Response, fallback: string): Promise<string> {
  try {
    const body = await res.json()
    const detail = body?.detail
    if (typeof detail === 'string') return detail
    if (Array.isArray(detail) && detail[0]?.msg) return String(detail[0].msg)
  } catch {
    /* 响应体不是 JSON（网关错误页等）—— 用兜底文案 */
  }
  return fallback
}

/**
 * 登录。**刻意不走 `apiFetch`**：这里的 401 含义是「用户名或密码错误」，
 * 而 `apiFetch` 会把 401 解释成「登录态失效」并清 session + 弹回登录页 ——
 * 用户第一次输错密码就会被当成掉线，且错误提示会被跳转冲掉。
 */
export async function login(username: string, password: string): Promise<AuthUser> {
  const res = await fetch('/api/auth/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username, password }),
    cache: 'no-store',
  })
  if (!res.ok) {
    throw new Error(await readErrorDetail(res, `登录失败（${res.status}）`))
  }
  const data = (await res.json()) as LoginResponse
  setSession(data.access_token)
  return data.user
}

/** 注册普通用户。成功**不自动登录** —— 让用户明确走一次登录，避免"注册即会话"的隐式状态。 */
export async function register(username: string, password: string): Promise<AuthUser> {
  const res = await fetch('/api/auth/register', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username, password }),
    cache: 'no-store',
  })
  if (!res.ok) {
    throw new Error(await readErrorDetail(res, `注册失败（${res.status}）`))
  }
  return (await res.json()) as AuthUser
}

/**
 * 用服务端校验本地 token 是否还有效，并取回当前用户（含最新 role）。
 *
 * 为什么每次启动都问一次：token 存 `localStorage`，可能已经过期或那个号已被删；
 * 不问就直接渲染主界面，用户会先看到一堆 401 才被弹回登录页。role 也以服务端
 * 为准 —— 本地缓存的那份可能已经被提权/降权。
 */
export async function fetchMe(): Promise<AuthUser> {
  const res = await apiFetch('/api/auth/me', { cache: 'no-store' })
  if (!res.ok) throw new Error(`校验登录态失败（${res.status}）`)
  return (await res.json()) as AuthUser
}

/** 修改当前登录账号密码 */
export async function changePassword(
  currentPassword: string,
  newPassword: string,
): Promise<{ ok: boolean; message: string }> {
  const res = await apiFetch('/api/auth/change-password', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      current_password: currentPassword,
      new_password: newPassword,
    }),
  })
  if (!res.ok) {
    throw new Error(await readErrorDetail(res, `修改密码失败（${res.status}）`))
  }
  return res.json()
}
