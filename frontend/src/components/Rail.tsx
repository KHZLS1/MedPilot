import { useMemo, useState } from 'react'
import type { Conversation } from '../api/chat'
import type { AuthUser } from '../api/client'
import Icon from './Icon'

interface RailProps {
  conversations: Conversation[]
  activeId: number | null
  expanded: boolean
  onToggleExpanded: () => void
  onSelect: (id: number) => void
  onCreate: () => void
  onDelete: (id: number) => void
  onRename: (id: number, title: string) => Promise<void>
  theme: 'light' | 'dark'
  onToggleTheme: () => void
  onOpenDocs: () => void
  onOpenFeedback: () => void
  onOpenScreen: () => void
  onOpenCalculator: () => void
  onOpenPassword: () => void
  /** 当前视图：chat=工作台，其余为阶段七新增页面 */
  view: 'chat' | 'triage' | 'config' | 'runs'
  onOpenTriage: () => void
  onOpenConfig: () => void
  onOpenRuns: () => void
  user: AuthUser
  onLogout: () => void
}

/** 会话时间：当天只给时分，跨天给月-日，跨年再补年份。 */
function shortTime(iso: string): string {
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return ''
  const now = new Date()
  const p = (n: number) => String(n).padStart(2, '0')
  if (d.toDateString() === now.toDateString()) return `${p(d.getHours())}:${p(d.getMinutes())}`
  if (d.getFullYear() === now.getFullYear()) return `${d.getMonth() + 1}月${d.getDate()}日`
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`
}

export default function Rail({
  conversations,
  activeId,
  expanded,
  onToggleExpanded,
  onSelect,
  onCreate,
  onDelete,
  onRename,
  theme,
  onToggleTheme,
  onOpenDocs,
  onOpenFeedback,
  onOpenScreen,
  onOpenCalculator,
  onOpenPassword,
  view,
  onOpenTriage,
  onOpenConfig,
  onOpenRuns,
  user,
  onLogout,
}: RailProps) {
  const admin = user.role === 'admin'
  const [search, setSearch] = useState('')
  const [editingId, setEditingId] = useState<number | null>(null)
  const [draftTitle, setDraftTitle] = useState('')

  const filteredConversations = useMemo(() => {
    const q = search.trim().toLowerCase()
    if (!q) return conversations
    return conversations.filter((c) => (c.title || '新对话').toLowerCase().includes(q))
  }, [conversations, search])

  async function commitRename(id: number) {
    const clean = draftTitle.trim()
    setEditingId(null)
    if (!clean) return
    const cur = conversations.find((c) => c.id === id)
    if (cur && cur.title === clean) return
    await onRename(id, clean)
  }

  return (
    <aside className="rail" aria-label="主导航">
      <div className="rail-brand">
        <span className="rail-mark">
          <Icon name="pulse" />
        </span>
        <span className="rail-brand-text">
          <strong>医疗智能问答</strong>
          <span>循证工作台</span>
        </span>
      </div>

      <button className="rail-btn rail-primary" type="button" title="新建对话" onClick={onCreate}>
        <Icon name="plus" />
        <span className="rail-label">新建对话</span>
      </button>

      <button
        className={`rail-btn${expanded ? ' is-on' : ''}`}
        type="button"
        title="会话列表"
        aria-expanded={expanded}
        onClick={onToggleExpanded}
      >
        <Icon name="chat" />
        <span className="rail-label">会话列表</span>
      </button>

      <button
        className={`rail-btn${view === 'triage' ? ' is-on' : ''}`}
        type="button"
        title="智能分诊"
        onClick={onOpenTriage}
      >
        <Icon name="stethoscope" />
        <span className="rail-label">智能分诊</span>
      </button>

      <button
        className="rail-btn"
        type="button"
        title="临床计算工具箱（BMI / eGFR / 儿童剂量 / 血压 / 糖化）"
        onClick={onOpenCalculator}
      >
        <Icon name="calculator" />
        <span className="rail-label">临床计算器</span>
      </button>

      <button
        className={`rail-btn${view === 'config' ? ' is-on' : ''}`}
        type="button"
        title="大模型配置"
        onClick={onOpenConfig}
      >
        <Icon name="sliders" />
        <span className="rail-label">大模型配置</span>
      </button>

      <div className="rail-list" aria-label="历史会话">
        <div className="rail-list-label">历史会话</div>
        {conversations.length > 0 && (
          <div className="rail-search">
            <Icon name="search" size="sm" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="搜索历史会话…"
              aria-label="搜索历史会话"
            />
            {search && (
              <button
                type="button"
                className="rail-search-clear"
                aria-label="清空搜索"
                onClick={() => setSearch('')}
              >
                <Icon name="x" size="sm" />
              </button>
            )}
          </div>
        )}
        {filteredConversations.length === 0 && (
          <div className="rail-list-empty">
            {search.trim() ? '没有匹配的会话' : '暂无对话'}
          </div>
        )}
        {filteredConversations.map((c) => {
          const isEditing = editingId === c.id
          return (
            <div
              key={c.id}
              className="conv"
              role="button"
              tabIndex={0}
              aria-current={activeId === c.id}
              onClick={() => {
                if (!isEditing) onSelect(c.id)
              }}
              onKeyDown={(e) => {
                if (!isEditing && (e.key === 'Enter' || e.key === ' ')) {
                  e.preventDefault()
                  onSelect(c.id)
                }
              }}
            >
              {isEditing ? (
                <input
                  className="conv-edit-input"
                  value={draftTitle}
                  autoFocus
                  maxLength={100}
                  onClick={(e) => e.stopPropagation()}
                  onChange={(e) => setDraftTitle(e.target.value)}
                  onBlur={() => void commitRename(c.id)}
                  onKeyDown={(e) => {
                    e.stopPropagation()
                    if (e.key === 'Enter') void commitRename(c.id)
                    if (e.key === 'Escape') setEditingId(null)
                  }}
                />
              ) : (
                <>
                  <span className="conv-body">
                    <span className="conv-title" title={c.title}>
                      {c.title || '新对话'}
                    </span>
                    <span className="conv-time">{shortTime(c.updated_at || c.created_at)}</span>
                  </span>
                  <button
                    className="conv-del"
                    type="button"
                    aria-label="重命名会话"
                    title="重命名"
                    onClick={(e) => {
                      e.stopPropagation()
                      setEditingId(c.id)
                      setDraftTitle(c.title || '新对话')
                    }}
                  >
                    <Icon name="edit" size="sm" />
                  </button>
                  <button
                    className="conv-del"
                    type="button"
                    aria-label="删除会话"
                    title="删除"
                    onClick={(e) => {
                      e.stopPropagation()
                      if (confirm(`确定删除「${c.title || '新对话'}」吗？`)) onDelete(c.id)
                    }}
                  >
                    <Icon name="trash" size="sm" />
                  </button>
                </>
              )}
            </div>
          )
        })}
      </div>

      <div className="rail-spacer" />

      <div className="rail-divider" aria-hidden="true" />
      {admin && <div className="rail-section-title">管理与运维</div>}

      {admin && (
        <button
          className={`rail-btn${view === 'runs' ? ' is-on' : ''}`}
          type="button"
          title="运行观测与运维管理"
          onClick={onOpenRuns}
        >
          <Icon name="activity" />
          <span className="rail-label">观测与管理</span>
        </button>
      )}
      {admin && (
        <button className="rail-btn" type="button" title="数据大屏" onClick={onOpenScreen}>
          <Icon name="panel" />
          <span className="rail-label">数据大屏</span>
        </button>
      )}
      {admin && (
        <button className="rail-btn" type="button" title="文档管理" onClick={onOpenDocs}>
          <Icon name="file" />
          <span className="rail-label">文档管理</span>
        </button>
      )}
      {admin && (
        <button className="rail-btn" type="button" title="反馈看板" onClick={onOpenFeedback}>
          <Icon name="feedback" />
          <span className="rail-label">反馈看板</span>
        </button>
      )}
      <button
        className="rail-btn"
        type="button"
        title={theme === 'light' ? '切换到深色主题' : '切换到浅色主题'}
        onClick={onToggleTheme}
      >
        <Icon name={theme === 'light' ? 'moon' : 'sun'} />
        <span className="rail-label">切换主题</span>
      </button>

      {/* 身份区放最后：点击可修改密码 */}
      <button
        type="button"
        className="rail-user rail-user-btn"
        title={`${user.username}（${admin ? '管理员' : '普通用户'}）· 点击修改密码`}
        onClick={onOpenPassword}
      >
        <span className="rail-user-avatar" aria-hidden="true">
          {(user.username || 'U').slice(0, 1).toUpperCase()}
        </span>
        <span className="rail-user-body">
          <span className="rail-user-name">{user.username}</span>
          <span className="rail-user-role">{admin ? '管理员 · 改密' : '普通用户 · 改密'}</span>
        </span>
      </button>
      <button className="rail-btn" type="button" title="退出登录" onClick={onLogout}>
        <Icon name="logout" />
        <span className="rail-label">退出登录</span>
      </button>
    </aside>
  )
}
