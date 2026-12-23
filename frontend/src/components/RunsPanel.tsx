import { useEffect, useState } from 'react'
import Icon from './Icon'
import {
  fetchAdminSchedules,
  fetchAdminUsers,
  fetchRuns,
  fetchRunStats,
  fetchTriageStats,
  replenishAdminSchedules,
  updateAdminUserRole,
  type AdminScheduleSummary,
  type AdminUser,
  type AgentRun,
  type RunStats,
  type TriageStats,
} from '../api/triage'

const STATUS_LABEL: Record<string, string> = {
  ok: '正常',
  emergency: '急症拦截',
  timeout: '超时',
  error: '异常',
}

const KIND_LABEL: Record<string, string> = {
  chat: '问答',
  triage: '分诊',
}

function formatTime(iso: string | null): string {
  if (!iso) return '—'
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return '—'
  const p = (n: number) => String(n).padStart(2, '0')
  return `${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`
}

function formatMs(ms: number): string {
  if (!ms) return '0 ms'
  if (ms < 1000) return `${ms} ms`
  return `${(ms / 1000).toFixed(1)} s`
}

type AdminTab = 'runs' | 'schedules' | 'users'

/**
 * 管理员运维中心：运行观测 + 分诊排班滚动续期管理 + 用户角色管理。
 */
export default function RunsPanel({ currentUserId }: { currentUserId?: number }) {
  const [tab, setTab] = useState<AdminTab>('runs')

  // 运行观测
  const [days, setDays] = useState(7)
  const [kind, setKind] = useState('')
  const [stats, setStats] = useState<RunStats | null>(null)
  const [triage, setTriage] = useState<TriageStats | null>(null)
  const [runs, setRuns] = useState<AgentRun[]>([])
  const [loading, setLoading] = useState(true)

  // 排班管理
  const [schedDays, setSchedDays] = useState(7)
  const [schedules, setSchedules] = useState<AdminScheduleSummary | null>(null)
  const [replenishing, setReplenishing] = useState(false)

  // 用户管理
  const [users, setUsers] = useState<AdminUser[]>([])
  const [updatingUserId, setUpdatingUserId] = useState<number | null>(null)

  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  async function loadRuns() {
    setLoading(true)
    setError('')
    try {
      const [runStats, triageStats, runList] = await Promise.all([
        fetchRunStats(days),
        fetchTriageStats(days),
        fetchRuns(50, kind || undefined),
      ])
      setStats(runStats)
      setTriage(triageStats)
      setRuns(runList)
    } catch (e) {
      setError(e instanceof Error ? e.message : '加载运行数据失败')
    } finally {
      setLoading(false)
    }
  }

  async function loadSchedules() {
    setLoading(true)
    setError('')
    try {
      setSchedules(await fetchAdminSchedules(schedDays))
    } catch (e) {
      setError(e instanceof Error ? e.message : '加载排班总览失败')
    } finally {
      setLoading(false)
    }
  }

  async function loadUsers() {
    setLoading(true)
    setError('')
    try {
      setUsers(await fetchAdminUsers())
    } catch (e) {
      setError(e instanceof Error ? e.message : '加载用户列表失败')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    setNotice('')
    if (tab === 'runs') void loadRuns()
    else if (tab === 'schedules') void loadSchedules()
    else void loadUsers()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tab, days, kind, schedDays])

  async function handleReplenish() {
    setReplenishing(true)
    setError('')
    setNotice('')
    try {
      const res = await replenishAdminSchedules(schedDays)
      setSchedules(res)
      setNotice(
        res.created && res.created > 0
          ? `已成功补齐未来 ${schedDays} 天排班，共新增 ${res.created} 个可约时段`
          : `未来 ${schedDays} 天排班已全部齐备，无需额外补齐`,
      )
    } catch (e) {
      setError(e instanceof Error ? e.message : '补齐排班失败')
    } finally {
      setReplenishing(false)
    }
  }

  async function handleToggleRole(u: AdminUser) {
    const nextRole = u.role === 'admin' ? 'user' : 'admin'
    if (!confirm(`确定将用户「${u.username}」的角色调整为「${nextRole === 'admin' ? '管理员' : '普通用户'}」吗？`)) {
      return
    }
    setUpdatingUserId(u.id)
    setError('')
    setNotice('')
    try {
      const updated = await updateAdminUserRole(u.id, nextRole)
      setUsers((prev) => prev.map((x) => (x.id === u.id ? updated : x)))
      setNotice(`已将「${updated.username}」的角色更新为 ${updated.role === 'admin' ? '管理员' : '普通用户'}`)
    } catch (e) {
      setError(e instanceof Error ? e.message : '调整角色失败')
    } finally {
      setUpdatingUserId(null)
    }
  }

  return (
    <section className="view-shell runs">
      <header className="view-head">
        <div>
          <h1>运行观测与运维管理</h1>
          <p>实时查看问答/分诊运行指标，滚动维护未来排班号源与管理平台账号角色。</p>
        </div>
        <div className="runs-toolbar">
          <div className="admin-subtabs" role="tablist">
            <button
              type="button"
              role="tab"
              aria-selected={tab === 'runs'}
              className={`admin-subtab${tab === 'runs' ? ' is-on' : ''}`}
              onClick={() => setTab('runs')}
            >
              <Icon name="activity" size="sm" />
              运行观测
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === 'schedules'}
              className={`admin-subtab${tab === 'schedules' ? ' is-on' : ''}`}
              onClick={() => setTab('schedules')}
            >
              <Icon name="calendar" size="sm" />
              排班号源
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === 'users'}
              className={`admin-subtab${tab === 'users' ? ' is-on' : ''}`}
              onClick={() => setTab('users')}
            >
              <Icon name="users" size="sm" />
              用户管理
            </button>
          </div>
        </div>
      </header>

      {error && (
        <div className="triage-error" role="alert">
          <Icon name="alert" size="sm" />
          {error}
        </div>
      )}
      {notice && (
        <div className="triage-notice" role="status">
          <Icon name="check" size="sm" />
          {notice}
        </div>
      )}

      {tab === 'runs' && (
        <>
          <div className="runs-toolbar">
            <select value={days} onChange={(e) => setDays(Number(e.target.value))}>
              <option value={1}>近 1 天</option>
              <option value={7}>近 7 天</option>
              <option value={30}>近 30 天</option>
            </select>
            <select value={kind} onChange={(e) => setKind(e.target.value)}>
              <option value="">全部类型</option>
              <option value="chat">问答</option>
              <option value="triage">分诊</option>
            </select>
            <button className="btn" type="button" onClick={() => void loadRuns()} disabled={loading}>
              <Icon name="refresh" size="sm" />
              刷新
            </button>
          </div>

          <div className="kpi-grid">
            <div className="kpi">
              <span>总运行</span>
              <strong>{stats?.total ?? 0}</strong>
              <small>问答 {stats?.by_kind?.chat ?? 0} · 分诊 {stats?.by_kind?.triage ?? 0}</small>
            </div>
            <div className="kpi">
              <span>成功率</span>
              <strong>{Math.round((stats?.success_rate ?? 0) * 100)}%</strong>
              <small>正常 {stats?.ok ?? 0} 次</small>
            </div>
            <div className="kpi">
              <span>平均耗时</span>
              <strong>{formatMs(stats?.avg_elapsed_ms ?? 0)}</strong>
              <small>仅统计正常完成的运行</small>
            </div>
            <div className="kpi">
              <span>分诊转化率</span>
              <strong>{Math.round((triage?.conversion_rate ?? 0) * 100)}%</strong>
              <small>已预约 {triage?.converted ?? 0} / 分诊 {triage?.total ?? 0}</small>
            </div>
            <div className="kpi kpi-alert">
              <span>急症拦截</span>
              <strong>{triage?.emergency ?? 0}</strong>
              <small>命中规则后直接给出 120 指引</small>
            </div>
          </div>

          <div className="card runs-table-card">
            <div className="card-head">
              <h3>最近运行</h3>
              <span className="meta">{loading ? '加载中…' : `共 ${runs.length} 条`}</span>
            </div>

            <div className="runs-table-wrap">
              <table className="runs-table">
                <thead>
                  <tr>
                    <th>时间</th>
                    <th>类型</th>
                    <th>状态</th>
                    <th>问题</th>
                    <th>耗时</th>
                    <th>引用</th>
                    <th>模型</th>
                  </tr>
                </thead>
                <tbody>
                  {runs.length === 0 && !loading && (
                    <tr>
                      <td colSpan={7} className="runs-empty">暂无运行记录</td>
                    </tr>
                  )}
                  {runs.map((run) => (
                    <tr key={run.id}>
                      <td className="mono">{formatTime(run.created_at)}</td>
                      <td>{KIND_LABEL[run.kind] ?? run.kind}</td>
                      <td>
                        <span className={`badge status-${run.status}`}>
                          {STATUS_LABEL[run.status] ?? run.status}
                        </span>
                      </td>
                      <td className="runs-question" title={run.question}>{run.question || '—'}</td>
                      <td className="mono">{formatMs(run.elapsed_ms)}</td>
                      <td className="mono">{run.sources_count}</td>
                      <td className="mono">{run.model || '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="card runs-top">
            <div className="card-head">
              <h3>热门推荐科室</h3>
              <span className="meta">平均置信度 {Math.round((triage?.avg_confidence ?? 0) * 100)}%</span>
            </div>
            {(triage?.top_departments.length ?? 0) === 0 && <p className="meta">暂无分诊数据。</p>}
            <div className="runs-bars">
              {(triage?.top_departments ?? []).map((item) => {
                const max = triage?.top_departments[0]?.count || 1
                return (
                  <div className="runs-bar" key={item.name}>
                    <span>{item.name}</span>
                    <div className="runs-bar-track">
                      <span style={{ width: `${Math.round((item.count / max) * 100)}%` }} />
                    </div>
                    <span className="mono">{item.count}</span>
                  </div>
                )
              })}
            </div>
          </div>
        </>
      )}

      {tab === 'schedules' && (
        <>
          <div className="runs-toolbar">
            <select value={schedDays} onChange={(e) => setSchedDays(Number(e.target.value))}>
              <option value={7}>未来 7 天</option>
              <option value={14}>未来 14 天</option>
            </select>
            <button
              className="btn btn-primary"
              type="button"
              onClick={() => void handleReplenish()}
              disabled={replenishing}
            >
              <Icon name="calendar" size="sm" />
              {replenishing ? '补齐中…' : `滚动补齐未来 ${schedDays} 天排班`}
            </button>
            <button className="btn" type="button" onClick={() => void loadSchedules()} disabled={loading}>
              <Icon name="refresh" size="sm" />
              刷新
            </button>
          </div>

          {schedules && (
            <>
              <div className="kpi-grid">
                <div className="kpi">
                  <span>覆盖周期</span>
                  <strong style={{ fontSize: 18 }}>{schedules.from_date}</strong>
                  <small>至 {schedules.to_date}（共 {schedules.days} 天）</small>
                </div>
                <div className="kpi">
                  <span>有效出诊时段</span>
                  <strong>{schedules.total_slots}</strong>
                  <small>覆盖 {schedules.by_department.length} 个科室</small>
                </div>
                <div className="kpi">
                  <span>总剩余可约号源</span>
                  <strong>{schedules.total_remain}</strong>
                  <small>总投放 {schedules.total_capacity} 个号源</small>
                </div>
              </div>

              <div className="card">
                <div className="card-head">
                  <h3>近期可约排班明细（前 60 条）</h3>
                  <span className="meta">系统启动与分诊空缺时也会自动滚动补齐</span>
                </div>
                <div className="runs-table-wrap">
                  <table className="runs-table">
                    <thead>
                      <tr>
                        <th>出诊日期</th>
                        <th>时段</th>
                        <th>科室</th>
                        <th>医生</th>
                        <th>职称</th>
                        <th>余号 / 总号</th>
                      </tr>
                    </thead>
                    <tbody>
                      {schedules.upcoming.length === 0 && (
                        <tr>
                          <td colSpan={6} className="runs-empty">暂无未来排班，点击上方按钮一键补齐</td>
                        </tr>
                      )}
                      {schedules.upcoming.map((s) => (
                        <tr key={s.id}>
                          <td className="mono">{s.work_date}</td>
                          <td>{s.period}</td>
                          <td><strong>{s.department}</strong></td>
                          <td>{s.doctor_name}</td>
                          <td>{s.doctor_title}</td>
                          <td className="mono">
                            <span className={`badge ${s.remain_num > 0 ? 'badge-ok' : 'badge-muted'}`}>
                              {s.remain_num} / {s.total_num}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          )}
        </>
      )}

      {tab === 'users' && (
        <div className="card">
          <div className="card-head">
            <h3>注册账号列表</h3>
            <button className="btn btn-sm" type="button" onClick={() => void loadUsers()} disabled={loading}>
              <Icon name="refresh" size="sm" />
              刷新
            </button>
          </div>
          <div className="runs-table-wrap">
            <table className="runs-table">
              <thead>
                <tr>
                  <th>ID</th>
                  <th>用户名</th>
                  <th>角色</th>
                  <th>注册时间</th>
                  <th>操作</th>
                </tr>
              </thead>
              <tbody>
                {users.length === 0 && !loading && (
                  <tr>
                    <td colSpan={5} className="runs-empty">暂无账号记录</td>
                  </tr>
                )}
                {users.map((u) => {
                  const isSelf = currentUserId === u.id
                  return (
                    <tr key={u.id}>
                      <td className="mono">{u.id}</td>
                      <td>
                        <strong>{u.username}</strong>
                        {isSelf && <span className="meta">（当前账号）</span>}
                      </td>
                      <td>
                        <span className={`badge ${u.role === 'admin' ? 'badge-routine' : 'badge-muted'}`}>
                          {u.role === 'admin' ? '管理员' : '普通用户'}
                        </span>
                      </td>
                      <td className="mono">{formatTime(u.created_at)}</td>
                      <td>
                        {!isSelf ? (
                          <button
                            type="button"
                            className="btn btn-sm"
                            disabled={updatingUserId === u.id}
                            onClick={() => void handleToggleRole(u)}
                          >
                            {u.role === 'admin' ? '设为普通用户' : '设为管理员'}
                          </button>
                        ) : (
                          <span className="meta">—</span>
                        )}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  )
}
