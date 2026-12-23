import { useEffect, useMemo, useState } from 'react'
import Icon from './Icon'
import {
  addLabMetrics,
  clearPatientProfile,
  deleteLabMetric,
  fetchLabTrends,
  savePatientProfile,
  type LabTrendSeries,
  type LabTrendsResponse,
  type PatientProfile,
} from '../api/chat'

const CHRONIC_PRESETS = [
  '高血压',
  '2型糖尿病',
  '高脂血症',
  '冠心病',
  '哮喘',
  '慢性胃炎/反流',
  '甲状腺疾病',
  '痛风/高尿酸',
  '慢性肾病',
  '脂肪肝',
]

const ALLERGY_PRESETS = [
  '无已知过敏',
  '青霉素类',
  '头孢类',
  '磺胺类',
  '阿司匹林/解热镇痛药',
  '海鲜/坚果',
  '花粉/尘螨',
]

function splitTags(raw: string): string[] {
  return raw
    .split(/[，,、；;\n]+/)
    .map((s) => s.trim())
    .filter(Boolean)
}

function mergeTags(existing: string[], extraRaw: string): string[] {
  const out: string[] = []
  const seen = new Set<string>()
  for (const item of [...existing, ...splitTags(extraRaw)]) {
    const clean = item.trim().slice(0, 40)
    if (clean && !seen.has(clean)) {
      seen.add(clean)
      out.push(clean)
    }
  }
  return out.slice(0, 20)
}

function TrendSparkline({ series }: { series: LabTrendSeries }) {
  const pts = series.points
  const W = 280
  const H = 82
  const padX = 16
  const padY = 12
  const values = pts.map((p) => p.value)
  const minV = Math.min(...values, series.ref_low)
  const maxV = Math.max(...values, series.ref_high)
  const span = Math.max(maxV - minV, 0.5)
  const lo = minV - span * 0.14
  const hi = maxV + span * 0.14

  const yOf = (v: number) => padY + ((hi - v) / (hi - lo)) * (H - padY * 2)
  const xOf = (i: number) =>
    pts.length === 1 ? W / 2 : padX + (i / (pts.length - 1)) * (W - padX * 2)

  const bandTop = yOf(series.ref_high)
  const bandBottom = yOf(series.ref_low)
  const polyline = pts.map((p, i) => `${xOf(i).toFixed(1)},${yOf(p.value).toFixed(1)}`).join(' ')

  return (
    <svg className="trend-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${series.label} 趋势图`}>
      <rect
        x={padX}
        y={Math.min(bandTop, bandBottom)}
        width={W - padX * 2}
        height={Math.max(2, Math.abs(bandBottom - bandTop))}
        rx={4}
        className="trend-ref-band"
      />
      {pts.length > 1 && <polyline points={polyline} className="trend-line" fill="none" />}
      {pts.map((p, i) => (
        <g key={p.id}>
          <circle
            cx={xOf(i)}
            cy={yOf(p.value)}
            r={4.2}
            className={`trend-dot is-${p.status}`}
          >
            <title>
              {p.recorded_at} · {p.value} {series.unit}（{p.source_name || '记录'}）
            </title>
          </circle>
        </g>
      ))}
    </svg>
  )
}

export default function PatientProfileSheet({
  profile,
  initialTab = 'profile',
  onSaved,
  onAskTrends,
  onClose,
}: {
  profile: PatientProfile | null
  initialTab?: 'profile' | 'trends'
  onSaved: (next: PatientProfile) => void
  onAskTrends?: (promptText: string) => void
  onClose: () => void
}) {
  const [tab, setTab] = useState<'profile' | 'trends'>(initialTab)

  // ===== 基础档案状态 =====
  const [age, setAge] = useState(profile?.age != null ? String(profile.age) : '')
  const [sex, setSex] = useState(profile?.sex || '')
  const [heightCm, setHeightCm] = useState(profile?.height_cm != null ? String(profile.height_cm) : '')
  const [weightKg, setWeightKg] = useState(profile?.weight_kg != null ? String(profile.weight_kg) : '')
  const [chronic, setChronic] = useState<string[]>(profile?.chronic_conditions || [])
  const [customChronic, setCustomChronic] = useState('')
  const [allergies, setAllergies] = useState<string[]>(profile?.allergies || [])
  const [customAllergy, setCustomAllergy] = useState('')
  const [medications, setMedications] = useState(profile?.medications || '')
  const [otherHistory, setOtherHistory] = useState(profile?.other_history || '')

  const [saving, setSaving] = useState(false)
  const [clearing, setClearing] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  // ===== 化验指标趋势状态 =====
  const [trends, setTrends] = useState<LabTrendsResponse | null>(null)
  const [trendsLoading, setTrendsLoading] = useState(false)
  const [trendsErr, setTrendsErr] = useState('')
  const [trendsNotice, setTrendsNotice] = useState('')
  const [metricKey, setMetricKey] = useState('fbg')
  const [metricVal, setMetricVal] = useState('')
  const [metricDate, setMetricDate] = useState(() => new Date().toISOString().slice(0, 10))
  const [metricSource, setMetricSource] = useState('')
  const [addingMetric, setAddingMetric] = useState(false)

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  async function loadTrends() {
    setTrendsLoading(true)
    setTrendsErr('')
    try {
      setTrends(await fetchLabTrends())
    } catch (e) {
      setTrendsErr(e instanceof Error ? e.message : '加载化验指标失败')
    } finally {
      setTrendsLoading(false)
    }
  }

  useEffect(() => {
    if (tab === 'trends' && !trends && !trendsLoading) {
      void loadTrends()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tab])

  const bmiInfo = useMemo(() => {
    const h = Number(heightCm)
    const w = Number(weightKg)
    if (!h || !w || h < 30 || h > 250 || w < 1 || w > 300) return null
    const val = w / Math.pow(h / 100, 2)
    let label = '正常'
    let cls = 'badge-ok'
    if (val < 18.5) {
      label = '偏轻'
      cls = 'badge-warn'
    } else if (val >= 28) {
      label = '肥胖'
      cls = 'badge-emergency'
    } else if (val >= 24) {
      label = '超重'
      cls = 'badge-warn'
    }
    return { value: val.toFixed(1), label, cls }
  }, [heightCm, weightKg])

  function toggleTag(list: string[], setList: (v: string[]) => void, tag: string) {
    if (tag === '无已知过敏') {
      setList(list.includes(tag) ? [] : [tag])
      return
    }
    const base = list.filter((x) => x !== '无已知过敏')
    setList(base.includes(tag) ? base.filter((x) => x !== tag) : [...base, tag])
  }

  async function handleSave(e: React.FormEvent) {
    e.preventDefault()
    setError('')
    setNotice('')

    const parsedAge = age.trim() === '' ? null : Number(age)
    if (parsedAge !== null && (!Number.isInteger(parsedAge) || parsedAge < 0 || parsedAge > 120)) {
      setError('年龄需为 0~120 之间的整数')
      return
    }
    const parsedH = heightCm.trim() === '' ? null : Number(heightCm)
    if (parsedH !== null && (Number.isNaN(parsedH) || parsedH < 30 || parsedH > 250)) {
      setError('身高需在 30~250 cm 之间')
      return
    }
    const parsedW = weightKg.trim() === '' ? null : Number(weightKg)
    if (parsedW !== null && (Number.isNaN(parsedW) || parsedW < 1 || parsedW > 300)) {
      setError('体重需在 1~300 kg 之间')
      return
    }

    const finalChronic = mergeTags(chronic, customChronic)
    const finalAllergies = mergeTags(allergies, customAllergy)

    setSaving(true)
    try {
      const saved = await savePatientProfile({
        age: parsedAge,
        sex,
        height_cm: parsedH,
        weight_kg: parsedW,
        chronic_conditions: finalChronic,
        allergies: finalAllergies,
        medications: medications.trim(),
        other_history: otherHistory.trim(),
      })
      setChronic(saved.chronic_conditions)
      setAllergies(saved.allergies)
      setCustomChronic('')
      setCustomAllergy('')
      onSaved(saved)
      setNotice('健康档案已保存，后续医疗问答与智能分诊将自动结合您的情况作答')
    } catch (err) {
      setError(err instanceof Error ? err.message : '保存健康档案失败')
    } finally {
      setSaving(false)
    }
  }

  async function handleClear() {
    if (!confirm('确定清空当前账号的健康档案吗？')) return
    setClearing(true)
    setError('')
    setNotice('')
    try {
      const empty = await clearPatientProfile()
      setAge('')
      setSex('')
      setHeightCm('')
      setWeightKg('')
      setChronic([])
      setCustomChronic('')
      setAllergies([])
      setCustomAllergy('')
      setMedications('')
      setOtherHistory('')
      onSaved(empty)
      setNotice('已清空健康档案')
    } catch (err) {
      setError(err instanceof Error ? err.message : '清空失败')
    } finally {
      setClearing(false)
    }
  }

  async function handleAddMetric(e: React.FormEvent) {
    e.preventDefault()
    const num = Number(metricVal)
    if (!metricVal.trim() || Number.isNaN(num)) {
      setTrendsErr('请输入有效数值')
      return
    }
    setAddingMetric(true)
    setTrendsErr('')
    setTrendsNotice('')
    try {
      const updated = await addLabMetrics({
        recorded_at: metricDate || undefined,
        source_name: metricSource.trim() || '手动录入',
        items: [{ key: metricKey, value: num }],
      })
      setTrends(updated)
      setMetricVal('')
      setTrendsNotice('已记录该项化验指标并更新趋势曲线')
    } catch (err) {
      setTrendsErr(err instanceof Error ? err.message : '保存指标失败')
    } finally {
      setAddingMetric(false)
    }
  }

  async function handleDeleteMetric(id: string) {
    setTrendsErr('')
    try {
      setTrends(await deleteLabMetric(id))
    } catch (err) {
      setTrendsErr(err instanceof Error ? err.message : '删除失败')
    }
  }

  function handleAskTrendInChat(series: LabTrendSeries) {
    if (!onAskTrends) return
    const hist = series.points
      .slice(-6)
      .map((p) => `${p.recorded_at} 为 ${p.value} ${series.unit}`)
      .join('，')
    onAskTrends(
      `我的历次「${series.label}」检测记录如下：${hist}（参考范围 ${series.ref_low}~${series.ref_high} ${series.unit}）。请帮我分析这项指标的变化趋势、可能原因及日常复查建议。`,
    )
    onClose()
  }

  const selectedCatalog = trends?.catalog.find((c) => c.key === metricKey)

  return (
    <aside
      className="sheet profile-sheet"
      role="dialog"
      aria-modal="true"
      aria-label="个人健康档案与指标趋势"
    >
      <div className="sheet-head">
        <Icon name="clipboard" size="sm" />
        <h2>健康档案与指标趋势</h2>
        <button className="btn btn-icon" type="button" aria-label="关闭" onClick={onClose}>
          <Icon name="x" size="sm" />
        </button>
      </div>

      <div className="sheet-tabs" role="tablist">
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'profile'}
          className={`sheet-tab${tab === 'profile' ? ' is-on' : ''}`}
          onClick={() => setTab('profile')}
        >
          <Icon name="clipboard" size="sm" />
          基础档案与病史
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'trends'}
          className={`sheet-tab${tab === 'trends' ? ' is-on' : ''}`}
          onClick={() => setTab('trends')}
        >
          <Icon name="trending" size="sm" />
          化验指标趋势
        </button>
      </div>

      {tab === 'profile' ? (
        <form className="sheet-body profile-form" onSubmit={handleSave}>
          <div className="profile-intro">
            <Icon name="shield" size="sm" />
            <span>
              填写您的年龄、性别与既往临床病史后，每次问诊都会自动参考（规避过敏史与基础病禁忌），
              智能分诊与门诊小结也会自动带入。档案仅归当前登录账号私有保存。
            </span>
          </div>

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

          <div className="profile-section">
            <div className="profile-section-head">
              <h3>基础体征</h3>
              {bmiInfo && (
                <span className={`badge ${bmiInfo.cls}`}>
                  BMI {bmiInfo.value} · {bmiInfo.label}
                </span>
              )}
            </div>
            <div className="profile-grid-4">
              <label className="field">
                <span>年龄（岁）</span>
                <input
                  type="number"
                  min={0}
                  max={120}
                  value={age}
                  onChange={(e) => setAge(e.target.value)}
                  placeholder="如 35"
                />
              </label>
              <label className="field">
                <span>性别</span>
                <select value={sex} onChange={(e) => setSex(e.target.value)}>
                  <option value="">未选择</option>
                  <option value="男">男</option>
                  <option value="女">女</option>
                  <option value="其他">其他</option>
                </select>
              </label>
              <label className="field">
                <span>身高（cm）</span>
                <input
                  type="number"
                  step="0.5"
                  min={30}
                  max={250}
                  value={heightCm}
                  onChange={(e) => setHeightCm(e.target.value)}
                  placeholder="如 170"
                />
              </label>
              <label className="field">
                <span>体重（kg）</span>
                <input
                  type="number"
                  step="0.5"
                  min={1}
                  max={300}
                  value={weightKg}
                  onChange={(e) => setWeightKg(e.target.value)}
                  placeholder="如 65"
                />
              </label>
            </div>
          </div>

          <div className="profile-section">
            <div className="profile-section-head">
              <h3>既往慢病 / 基础病史</h3>
              <span className="meta">可点击快选，也可在下方补充</span>
            </div>
            <div className="profile-chips">
              {CHRONIC_PRESETS.map((tag) => {
                const active = chronic.includes(tag)
                return (
                  <button
                    key={tag}
                    type="button"
                    className={`chip${active ? ' is-on' : ''}`}
                    onClick={() => toggleTag(chronic, setChronic, tag)}
                  >
                    {active && <Icon name="check" size="sm" />}
                    {tag}
                  </button>
                )
              })}
              {chronic
                .filter((t) => !CHRONIC_PRESETS.includes(t))
                .map((tag) => (
                  <button
                    key={tag}
                    type="button"
                    className="chip is-on"
                    onClick={() => toggleTag(chronic, setChronic, tag)}
                    title="点击移除"
                  >
                    {tag} ×
                  </button>
                ))}
            </div>
            <label className="field">
              <input
                value={customChronic}
                onChange={(e) => setCustomChronic(e.target.value)}
                placeholder="补充其他既往病史（多个用顿号或逗号分隔，如：乙肝携带、桥本甲状腺炎）"
              />
            </label>
          </div>

          <div className="profile-section">
            <div className="profile-section-head">
              <h3>药物 / 食物过敏史</h3>
              <span className="meta">用药与饮食建议重点规避项</span>
            </div>
            <div className="profile-chips">
              {ALLERGY_PRESETS.map((tag) => {
                const active = allergies.includes(tag)
                return (
                  <button
                    key={tag}
                    type="button"
                    className={`chip${active ? ' is-on' : ''}`}
                    onClick={() => toggleTag(allergies, setAllergies, tag)}
                  >
                    {active && <Icon name="check" size="sm" />}
                    {tag}
                  </button>
                )
              })}
              {allergies
                .filter((t) => !ALLERGY_PRESETS.includes(t))
                .map((tag) => (
                  <button
                    key={tag}
                    type="button"
                    className="chip is-on"
                    onClick={() => toggleTag(allergies, setAllergies, tag)}
                    title="点击移除"
                  >
                    {tag} ×
                  </button>
                ))}
            </div>
            <label className="field">
              <input
                value={customAllergy}
                onChange={(e) => setCustomAllergy(e.target.value)}
                placeholder="补充其他过敏原（如：碘造影剂、芒果、乳胶）"
              />
            </label>
          </div>

          <label className="field">
            <span>长期 / 近期用药</span>
            <textarea
              rows={2}
              maxLength={500}
              value={medications}
              onChange={(e) => setMedications(e.target.value)}
              placeholder="例如：苯磺酸氨氯地平 5mg 每日一次、二甲双胍 0.5g 餐后（选填）"
            />
          </label>

          <label className="field">
            <span>手术史 / 家族史 / 妊娠哺乳及其他临床说明</span>
            <textarea
              rows={3}
              maxLength={1000}
              value={otherHistory}
              onChange={(e) => setOtherHistory(e.target.value)}
              placeholder="例如：2022年阑尾切除术；父亲有冠心病史；目前孕16周或哺乳期等（选填）"
            />
          </label>

          <div className="profile-actions">
            <button className="btn btn-primary" type="submit" disabled={saving || clearing}>
              <Icon name="check" size="sm" />
              {saving ? '保存中…' : '保存健康档案'}
            </button>
            <button
              className="btn llm-danger-btn"
              type="button"
              onClick={handleClear}
              disabled={saving || clearing}
            >
              <Icon name="trash" size="sm" />
              {clearing ? '清空中…' : '清空档案'}
            </button>
          </div>
        </form>
      ) : (
        <div className="sheet-body trends-body">
          <div className="profile-intro">
            <Icon name="trending" size="sm" />
            <span>
              支持手动记录血压、血糖、血脂、肝肾功等关键指标，也可在问答中上传体检报告/化验单图片后一键收录；
              绿色色带代表临床参考范围。
            </span>
          </div>

          {trendsErr && (
            <div className="triage-error" role="alert">
              <Icon name="alert" size="sm" />
              {trendsErr}
            </div>
          )}
          {trendsNotice && (
            <div className="triage-notice" role="status">
              <Icon name="check" size="sm" />
              {trendsNotice}
            </div>
          )}

          <form className="trend-add-form" onSubmit={handleAddMetric}>
            <div className="trend-add-row">
              <label className="field">
                <span>指标项目</span>
                <select value={metricKey} onChange={(e) => setMetricKey(e.target.value)}>
                  {(trends?.catalog || []).map((c) => (
                    <option key={c.key} value={c.key}>
                      {c.category} · {c.label}（{c.unit}）
                    </option>
                  ))}
                </select>
              </label>
              <label className="field">
                <span>实测值{selectedCatalog ? `（${selectedCatalog.unit}）` : ''}</span>
                <input
                  type="number"
                  step="0.01"
                  value={metricVal}
                  onChange={(e) => setMetricVal(e.target.value)}
                  placeholder={selectedCatalog ? `${selectedCatalog.ref_low}~${selectedCatalog.ref_high}` : '数值'}
                  required
                />
              </label>
            </div>
            <div className="trend-add-row">
              <label className="field">
                <span>检测日期</span>
                <input
                  type="date"
                  value={metricDate}
                  onChange={(e) => setMetricDate(e.target.value)}
                />
              </label>
              <label className="field">
                <span>来源备注（选填）</span>
                <input
                  value={metricSource}
                  maxLength={60}
                  onChange={(e) => setMetricSource(e.target.value)}
                  placeholder="如：年度体检 / 居家自测"
                />
              </label>
            </div>
            <button className="btn btn-primary btn-sm" type="submit" disabled={addingMetric}>
              <Icon name="plus" size="sm" />
              {addingMetric ? '记录中…' : '添加一条指标记录'}
            </button>
          </form>

          {trendsLoading && <p className="meta">正在加载历次化验记录…</p>}

          {!trendsLoading && trends && trends.series.length === 0 && (
            <div className="doc-empty">
              暂无化验指标记录。可在上方手动录入，或在对话中上传化验单/体检报告后一键收录。
            </div>
          )}

          {!trendsLoading && trends && trends.series.length > 0 && (
            <div className="trend-cards">
              {trends.series.map((s) => (
                <div className="trend-card" key={s.key}>
                  <div className="trend-card-head">
                    <div>
                      <strong>{s.label}</strong>
                      <span className="meta">
                        参考 {s.ref_low} ~ {s.ref_high} {s.unit} · 共 {s.points.length} 次
                      </span>
                    </div>
                    <div className="trend-card-val">
                      <span
                        className={`badge ${
                          s.latest_status === 'normal'
                            ? 'badge-ok'
                            : s.latest_status === 'high'
                              ? 'badge-emergency'
                              : 'badge-warn'
                        }`}
                      >
                        {s.latest_value} {s.unit}{' '}
                        {s.latest_status === 'high' ? '↑' : s.latest_status === 'low' ? '↓' : '正常'}
                      </span>
                      {s.delta !== null && (
                        <span className="meta mono">
                          较上次 {s.delta > 0 ? `+${s.delta}` : s.delta}
                        </span>
                      )}
                    </div>
                  </div>
                  <TrendSparkline series={s} />
                  <div className="trend-card-foot">
                    <span className="meta">
                      最近：{s.latest_date}
                    </span>
                    {onAskTrends && (
                      <button
                        type="button"
                        className="link-btn"
                        onClick={() => handleAskTrendInChat(s)}
                      >
                        带入问诊分析趋势
                      </button>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}

          {!trendsLoading && trends && trends.records.length > 0 && (
            <div className="trend-history">
              <h3>最近明细（{trends.records.length} 条）</h3>
              <div className="trend-history-list">
                {trends.records.slice(0, 20).map((r) => (
                  <div className="trend-hist-row" key={r.id}>
                    <span className="mono">{r.recorded_at}</span>
                    <strong>{r.label}</strong>
                    <span className={`trend-hist-val is-${r.status}`}>
                      {r.value} {r.unit}
                    </span>
                    <span className="meta">{r.source_name}</span>
                    <button
                      type="button"
                      className="attach-act"
                      title="删除这条记录"
                      onClick={() => void handleDeleteMetric(r.id)}
                    >
                      <Icon name="trash" size="sm" />
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </aside>
  )
}
