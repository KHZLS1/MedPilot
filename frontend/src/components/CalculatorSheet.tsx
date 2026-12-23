import { useEffect, useState } from 'react'
import Icon from './Icon'
import {
  calculateClinicalTool,
  type ClinicalCalcResult,
  type ClinicalToolId,
  type PatientProfile,
} from '../api/chat'

const TOOLS: Array<{ id: ClinicalToolId; name: string; brief: string }> = [
  { id: 'bmi', name: 'BMI 体重指数', brief: '中国成人标准' },
  { id: 'egfr', name: 'eGFR 肾功能', brief: 'CKD-EPI 2021' },
  { id: 'pediatric_dose', name: '儿童退烧药剂量', brief: '安全极量封顶' },
  { id: 'bp', name: '血压分级评估', brief: '中国指南标准' },
  { id: 'hba1c', name: '糖化血糖换算', brief: 'HbA1c ↔ eAG' },
]

export default function CalculatorSheet({
  patientProfile,
  onInsertToChat,
  onClose,
}: {
  patientProfile?: PatientProfile | null
  onInsertToChat?: (promptText: string) => void
  onClose: () => void
}) {
  const [tool, setTool] = useState<ClinicalToolId>('bmi')

  // 各工具参数（自动从健康档案带入身高/体重/年龄/性别）
  const [heightCm, setHeightCm] = useState(
    patientProfile?.height_cm != null ? String(patientProfile.height_cm) : '',
  )
  const [weightKg, setWeightKg] = useState(
    patientProfile?.weight_kg != null ? String(patientProfile.weight_kg) : '',
  )
  const [age, setAge] = useState(patientProfile?.age != null ? String(patientProfile.age) : '')
  const [sex, setSex] = useState(patientProfile?.sex || '男')
  const [creatinine, setCreatinine] = useState('')
  const [crUnit, setCrUnit] = useState('μmol/L')
  const [childWeight, setChildWeight] = useState('')
  const [drug, setDrug] = useState<'acetaminophen' | 'ibuprofen'>('acetaminophen')
  const [sbp, setSbp] = useState('')
  const [dbp, setDbp] = useState('')
  const [hba1c, setHba1c] = useState('')

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState<ClinicalCalcResult | null>(null)

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  function selectTool(next: ClinicalToolId) {
    setTool(next)
    setError('')
    setResult(null)
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault()
    setError('')
    setLoading(true)
    try {
      let params: Record<string, string | number> = {}
      if (tool === 'bmi') {
        params = { height_cm: heightCm, weight_kg: weightKg }
      } else if (tool === 'egfr') {
        params = { creatinine, unit: crUnit, age, sex }
      } else if (tool === 'pediatric_dose') {
        params = { weight_kg: childWeight, drug }
      } else if (tool === 'bp') {
        params = { sbp, dbp }
      } else if (tool === 'hba1c') {
        params = { hba1c_pct: hba1c }
      }
      const res = await calculateClinicalTool(tool, params)
      setResult(res)
    } catch (err) {
      setError(err instanceof Error ? err.message : '计算失败')
      setResult(null)
    } finally {
      setLoading(false)
    }
  }

  function handleSendToChat() {
    if (!result || !onInsertToChat) return
    onInsertToChat(`我的临床计算结果为：${result.summary}。请结合这个结果说明需要注意什么以及是否需要就医复查？`)
    onClose()
  }

  return (
    <aside
      className="sheet calc-sheet"
      role="dialog"
      aria-modal="true"
      aria-label="确定性临床计算工具箱"
    >
      <div className="sheet-head">
        <Icon name="calculator" size="sm" />
        <h2>临床计算工具箱</h2>
        <button className="btn btn-icon" type="button" aria-label="关闭" onClick={onClose}>
          <Icon name="x" size="sm" />
        </button>
      </div>

      <div className="sheet-body calc-body">
        <div className="profile-intro">
          <Icon name="shield" size="sm" />
          <span>
            全部采用确定性循证医学公式在代码层精确计算（零大模型心算误差），结果可一键带入问诊。
          </span>
        </div>

        <div className="calc-tabs" role="tablist">
          {TOOLS.map((t) => (
            <button
              key={t.id}
              type="button"
              role="tab"
              aria-selected={tool === t.id}
              className={`calc-tab${tool === t.id ? ' is-on' : ''}`}
              onClick={() => selectTool(t.id)}
            >
              <strong>{t.name}</strong>
              <span>{t.brief}</span>
            </button>
          ))}
        </div>

        <form className="calc-form" onSubmit={handleSubmit}>
          {tool === 'bmi' && (
            <div className="cfg-grid">
              <label className="field">
                <span>身高（cm）</span>
                <input
                  type="number"
                  step="0.5"
                  value={heightCm}
                  onChange={(e) => setHeightCm(e.target.value)}
                  placeholder="例如 172"
                  required
                />
              </label>
              <label className="field">
                <span>体重（kg）</span>
                <input
                  type="number"
                  step="0.5"
                  value={weightKg}
                  onChange={(e) => setWeightKg(e.target.value)}
                  placeholder="例如 68"
                  required
                />
              </label>
            </div>
          )}

          {tool === 'egfr' && (
            <>
              <div className="cfg-grid">
                <label className="field">
                  <span>血肌酐数值</span>
                  <input
                    type="number"
                    step="0.1"
                    value={creatinine}
                    onChange={(e) => setCreatinine(e.target.value)}
                    placeholder="例如 98"
                    required
                  />
                </label>
                <label className="field">
                  <span>单位</span>
                  <select value={crUnit} onChange={(e) => setCrUnit(e.target.value)}>
                    <option value="μmol/L">μmol/L（国内化验单常用）</option>
                    <option value="mg/dL">mg/dL</option>
                  </select>
                </label>
              </div>
              <div className="cfg-grid">
                <label className="field">
                  <span>年龄（≥18 岁）</span>
                  <input
                    type="number"
                    min={18}
                    max={120}
                    value={age}
                    onChange={(e) => setAge(e.target.value)}
                    placeholder="例如 52"
                    required
                  />
                </label>
                <label className="field">
                  <span>性别</span>
                  <select value={sex} onChange={(e) => setSex(e.target.value)}>
                    <option value="男">男</option>
                    <option value="女">女</option>
                  </select>
                </label>
              </div>
            </>
          )}

          {tool === 'pediatric_dose' && (
            <div className="cfg-grid">
              <label className="field">
                <span>儿童体重（kg）</span>
                <input
                  type="number"
                  step="0.5"
                  min={2}
                  max={100}
                  value={childWeight}
                  onChange={(e) => setChildWeight(e.target.value)}
                  placeholder="例如 15"
                  required
                />
              </label>
              <label className="field">
                <span>退热药物成分</span>
                <select
                  value={drug}
                  onChange={(e) => setDrug(e.target.value as 'acetaminophen' | 'ibuprofen')}
                >
                  <option value="acetaminophen">对乙酰氨基酚（泰诺林等，≥3月龄）</option>
                  <option value="ibuprofen">布洛芬（美林等，≥6月龄）</option>
                </select>
              </label>
            </div>
          )}

          {tool === 'bp' && (
            <div className="cfg-grid">
              <label className="field">
                <span>收缩压 / 高压（mmHg）</span>
                <input
                  type="number"
                  value={sbp}
                  onChange={(e) => setSbp(e.target.value)}
                  placeholder="例如 138"
                  required
                />
              </label>
              <label className="field">
                <span>舒张压 / 低压（mmHg）</span>
                <input
                  type="number"
                  value={dbp}
                  onChange={(e) => setDbp(e.target.value)}
                  placeholder="例如 88"
                  required
                />
              </label>
            </div>
          )}

          {tool === 'hba1c' && (
            <label className="field">
              <span>糖化血红蛋白 HbA1c（%）</span>
              <input
                type="number"
                step="0.1"
                min={3}
                max={20}
                value={hba1c}
                onChange={(e) => setHba1c(e.target.value)}
                placeholder="例如 6.8"
                required
              />
            </label>
          )}

          {error && (
            <div className="triage-error" role="alert">
              <Icon name="alert" size="sm" />
              {error}
            </div>
          )}

          <button className="btn btn-primary" type="submit" disabled={loading}>
            <Icon name="calculator" size="sm" />
            {loading ? '计算中…' : '立即计算'}
          </button>
        </form>

        {result && (
          <div className={`calc-result is-${result.level}`}>
            <div className="calc-result-head">
              <div>
                <span className="calc-result-kicker">{result.title}</span>
                <div className="calc-result-val">{result.value_display}</div>
              </div>
              <span
                className={`badge ${
                  result.level === 'ok'
                    ? 'badge-ok'
                    : result.level === 'danger'
                      ? 'badge-emergency'
                      : result.level === 'warn'
                        ? 'badge-warn'
                        : 'badge-routine'
                }`}
              >
                {result.category}
              </span>
            </div>

            {result.warning && (
              <div className="triage-error" style={{ marginTop: 10 }}>
                <Icon name="alert" size="sm" />
                {result.warning}
              </div>
            )}

            <ul className="calc-detail-list">
              {result.details.map((line, i) => (
                <li key={i}>{line}</li>
              ))}
            </ul>

            <p className="calc-disclaimer">{result.disclaimer}</p>

            {onInsertToChat && (
              <button
                type="button"
                className="btn btn-accent"
                style={{ width: '100%', justifyContent: 'center', marginTop: 8 }}
                onClick={handleSendToChat}
              >
                <Icon name="send" size="sm" />
                将结果带入智能问诊进一步咨询
              </button>
            )}
          </div>
        )}
      </div>
    </aside>
  )
}
