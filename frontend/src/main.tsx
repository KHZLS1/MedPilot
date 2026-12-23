import React, { useEffect, useState } from 'react'
import ReactDOM from 'react-dom/client'
import App from './App'
import Login from './components/Login'
import Screen from './components/Screen'
import { clearSession, fetchMe, getToken, onUnauthorized, type AuthUser } from './api/client'
import './index.css'

/**
 * 顶层路由 + 登录闸门。
 *
 * 只有两个页面，所以用 hash 而不是引 react-router。
 *
 * `#/screen` 是展厅数据大屏 —— 它必须能**独立成页**（挂在墙上的机器直接开这个
 * 地址就能轮播），所以在这里分流，而不是塞进 App 里当一层弹窗：走 App 的话
 * 会话列表、健康检查那些请求会跟着一起发，展厅机并不需要。
 *
 * hash 而非 path：静态托管下不需要服务端 rewrite，双击 HTML 也能用。
 *
 * ⚠️ 闸门放在这里而不是 `App` 内部：没有登录态时工作台里每个请求都会 401，
 * 先渲染一个空壳再弹登录框等于先给用户一屏假界面。放在顶层可以让 `App`
 * 整个不挂载 —— 登录成功后它才第一次 mount，`localStorage` 里的会话选中态
 * 也已经在 `setSession` 里清干净了。
 */
function Root() {
  const [screen, setScreen] = useState(() => window.location.hash === '#/screen')
  const [user, setUser] = useState<AuthUser | null>(null)
  // 本地有 token 时先不渲染工作台：要先问一次服务端它还有效没，
  // 否则会先闪一屏空列表再被弹回登录页。
  const [booting, setBooting] = useState(() => getToken() !== null)

  useEffect(() => {
    function onHash() {
      setScreen(window.location.hash === '#/screen')
    }
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  // 启动时校验本地 token（可能已过期、或那个号已被删）
  useEffect(() => {
    if (!getToken()) return
    let alive = true
    fetchMe()
      .then((u) => {
        if (alive) setUser(u)
      })
      .catch(() => {
        if (alive) setUser(null)
      })
      .finally(() => {
        if (alive) setBooting(false)
      })
    return () => {
      alive = false
    }
  }, [])

  // 任何请求拿到 401（token 过期）都会广播到这里 → 退回登录页。
  // 少了这条，用户会停在一个「点什么都没反应」的界面上，只能手动刷新。
  useEffect(() => onUnauthorized(() => setUser(null)), [])

  /**
   * 退出大屏时直接改状态 + 抹掉 hash，而不是 `location.hash = ''`。
   * 后者会留下一个孤零零的 `#`，且必须依赖 hashchange 事件绕一圈才生效。
   */
  function exitScreen() {
    window.history.replaceState(
      null,
      '',
      window.location.pathname + window.location.search,
    )
    setScreen(false)
  }

  function handleLogout() {
    clearSession()
    setUser(null)
  }

  // 大屏刻意排在闸门之前：无人值守设备不该被登录页挡住（它靠
  // `VITE_ADMIN_TOKEN` 或已登录的 admin 身份过接口校验，拉不到数据时
  // `fetchOverview` 会退回离线快照，不会白屏）。
  if (screen) return <Screen onExit={exitScreen} />

  if (booting) {
    return (
      <div className="gate">
        <div className="gate-card gate-card-plain">正在校验登录状态…</div>
      </div>
    )
  }

  if (!user) return <Login onAuthed={setUser} />
  return <App user={user} onLogout={handleLogout} />
}

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <Root />
  </React.StrictMode>,
)
