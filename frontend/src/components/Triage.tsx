import { useEffect, useMemo, useState } from 'react'
import Icon from './Icon'
import { useVoiceInput } from '../hooks/useVoiceInput'
import {
  formatPatientProfileSummary,
  hasPatientProfile,
  type PatientProfile,
} from '../api/chat'
import {
  bookAppointment,
  cancelAppointment,
  fetchAppointments,
  fetchTriageOptions,
  submitTriage,
  type Appointment,
  type DepartmentOption,
  type TriageResult,
  type TriageSlot,
} from '../api/triage'

const URGENCY_LABEL: Record<TriageResult['urgency'], string> = {
  emergency: '急症 · 立即就医',
  urgent: '尽快就诊',
  routine: '普通门诊',
}

const TRIAGE_SAMPLES = [
  '咳嗽咳痰三天，伴低热 38.2℃',
  '餐后上腹隐痛伴反酸烧心一周',
  '双侧膝关节上下楼酸痛两周',
]

/**
 * 智能分诊视图。
 *
 * 交互刻意分成两段：先出「科室 + 紧急度 + 理由」，再出「医生 + 号源」。
 * 急症结果整段替换成红色急救提示，**不展示排班** —— 这时候让用户挑号
 * 是在耽误时间，与安全网的目标相反。
 */
export default function Triage({
  patientProfile,
  asrSupported = false,
  prefill,
}: {
  patientProfile?: PatientProfile | null
  asrSupported?: boolean
  prefill?: { question: string; autoSubmit?: boolean; nonce: number } | null
}) {
  const [options, setOptions] = useState<DepartmentOption[]>([])
  const [question, setQuestion] = useState('')
  const [age, setAge] = useState(() =>
    patientProfile?.age != null ? String(patientProfile.age) : '',
  )
  const [sex, setSex] = useState(() => patientProfile?.sex || '')
  const [duration, setDuration] = useState('')
  const [profileSynced, setProfileSynced] = useState(false)

  const voice = useVoiceInput({
    preferServerAsr: asrSupported,
    onTranscript: (text) => {
      setQuestion((prev) => (prev.trim() ? `${prev.trim()} ${text}` : text))
    },
  })

  useEffect(() => {
    if (!patientProfile) return
    let filled = false
    if (age === '' && patientProfile.age != null) {
      setAge(String(patientProfile.age))
      filled = true
    }
    if (sex === '' && patientProfile.sex) {
      setSex(patientProfile.sex)
      filled = true
    }
    if (filled) setProfileSynced(true)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [patientProfile])

  const hasHistoryInProfile = Boolean(
    patientProfile &&
      (patientProfile.chronic_conditions.length > 0 ||
        patientProfile.allergies.length > 0 ||
        patientProfile.medications.trim() ||
        patientProfile.other_history.trim()),
  )

  function appendProfileHistory() {
    if (!patientProfile) return
    const parts: string[] = []
    if (patientProfile.chronic_conditions.length > 0) {
      parts.push(`既往病史：${patientProfile.chronic_conditions.join('、')}`)
    }
    if (patientProfile.allergies.length > 0) {
      parts.push(`过敏史：${patientProfile.allergies.join('、')}`)
    }
    if (patientProfile.medications.trim()) {
      parts.push(`长期用药：${patientProfile.medications.trim()}`)
    }
    if (patientProfile.other_history.trim()) {
      parts.push(`其他病史：${patientProfile.other_history.trim()}`)
    }
    if (parts.length === 0) return
    const extra = parts.join('；')
    setQuestion((prev) => (prev.trim() ? `${prev.trim()}（${extra}）` : extra))
  }

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [result, setResult] = useState<TriageResult | null>(null)
  const [bookingId, setBookingId] = useState<number | null>(null)

  const [appointments, setAppointments] = useState<Appointment[]>([])

  async function loadAppointments() {
    try {
      setAppointments(await fetchAppointments())
    } catch (e) {
      setError(e instanceof Error ? e.message : '加载预约失败')
    }
  }

  useEffect(() => {
    fetchTriageOptions().then(setOptions).catch(() => {
      /* 科室列表加载失败不阻塞表单；分诊接口本身会兜底 */
    })
    loadAppointments()
  }, [])

  async function runTriageFor(qText: string, ageVal: string, sexVal: string, durVal: string) {
    if (qText.trim().length < 2) {
      setError('请至少用两个字描述您的主诉')
      return
    }
    setLoading(true)
    setError('')
    setNotice('')
    setResult(null)
    try {
      const payload = await submitTriage({
        question: qText.trim(),
        age: ageVal ? Number(ageVal) : null,
        sex: sexVal || null,
        duration: durVal.trim() || null,
      })
      setResult(payload)
    } catch (err) {
      setError(err instanceof Error ? err.message : '分诊失败，请稍后重试')
    } finally {
      setLoading(false)
    }
  }

  // 从对话页「一键分诊」跳转带入主诉与档案，自动发起推荐
  useEffect(() => {
    if (!prefill || !prefill.question.trim()) return
    const nextAge = age || (patientProfile?.age != null ? String(patientProfile.age) : '')
    const nextSex = sex || patientProfile?.sex || ''
    setQuestion(prefill.question)
    if (nextAge && !age) setAge(nextAge)
    if (nextSex && !sex) setSex(nextSex)
    if (prefill.autoSubmit) {
      void runTriageFor(prefill.question, nextAge, nextSex, duration)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [prefill?.nonce])

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault()
    await runTriageFor(question, age, sex, duration)
  }

  async function handleBook(slot: TriageSlot) {
    setBookingId(slot.id)
    setError('')
    setNotice('')
    try {
      const appointment = await bookAppointment(slot.id, result?.record_id)
      setNotice(`预约成功：${appointment.department_name} · ${appointment.doctor_name} · ${appointment.work_date} ${appointment.period}`)
      // 本地扣减号源：重跑一次分诊会多花一次 LLM，不值得
      setResult((prev) =>
        prev
          ? {
              ...prev,
              slots: prev.slots
                .map((s) => (s.id === slot.id ? { ...s, remain_num: s.remain_num - 1 } : s))
                .filter((s) => s.remain_num > 0),
            }
          : prev,
      )
      await loadAppointments()
    } catch (err) {
      setError(err instanceof Error ? err.message : '预约失败')
    } finally {
      setBookingId(null)
    }
  }

  async function handleCancel(id: number) {
    if (!confirm('确定取消这次预约吗？')) return
    setError('')
    try {
      await cancelAppointment(id)
      setNotice('已取消预约，号源已释放')
      await loadAppointments()
    } catch (err) {
      setError(err instanceof Error ? err.message : '取消失败')
    }
  }

  const slotsByDoctor = useMemo(() => {
    const map = new Map<number, TriageSlot[]>()
    for (const slot of result?.slots ?? []) {
      const list = map.get(slot.doctor_id) ?? []
      list.push(slot)
      map.set(slot.doctor_id, list)
    }
    return map
  }, [result])

  return (
    <section className="view-shell triage">
      <header className="view-head">
        <div>
          <h1>智能分诊</h1>
          <p>描述症状后给出推荐科室与紧急度，并可直接预约未来 7 天号源。急症将优先提示拨打 120。</p>
        </div>
        <span className="chip">{options.length} 个科室可约</span>
      </header>

      <div className="triage-grid">
        <form className="card triage-form" onSubmit={handleSubmit}>
          <div className="field">
            <div className="triage-label-row">
              <span>主诉与症状描述</span>
              <button
                type="button"
                className={`btn btn-sm voice-btn${voice.recording ? ' is-recording' : ''}`}
                disabled={loading || voice.transcribing}
                onClick={voice.toggle}
              >
                <Icon
                  name={voice.transcribing ? 'refresh' : 'mic'}
                  size="sm"
                  className={voice.transcribing ? 'spin' : ''}
                />
                {voice.recording
                  ? `停止录音 (${voice.seconds}s)`
                  : voice.transcribing
                    ? '转写中…'
                    : '语音输入'}
              </button>
            </div>
            <textarea
              rows={4}
              maxLength={2000}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="例如：咳嗽咳痰三天，伴发热 38.5℃（可直接打字或点击右上角语音输入）"
            />
            {voice.interimText && (
              <small className="meta">实时识别：{voice.interimText}</small>
            )}
            {voice.error && <small className="triage-voice-err">{voice.error}</small>}
          </div>

          {hasPatientProfile(patientProfile) && (
            <div className="triage-profile-tip">
              <Icon name="clipboard" size="sm" />
              <span>
                {profileSynced
                  ? '已从健康档案自动带入年龄/性别'
                  : `健康档案：${formatPatientProfileSummary(patientProfile)}`}
              </span>
              {hasHistoryInProfile && (
                <button
                  type="button"
                  className="link-btn"
                  onClick={appendProfileHistory}
                >
                  带入既往病史
                </button>
              )}
            </div>
          )}

          <div className="triage-quick">
            <span className="triage-quick-label">快捷示例：</span>
            {TRIAGE_SAMPLES.map((s) => (
              <button
                key={s}
                type="button"
                className="chip"
                onClick={() => setQuestion(s)}
              >
                {s}
              </button>
            ))}
          </div>

          <div className="field-row">
            <label className="field">
              <span>年龄</span>
              <input
                type="number"
                min={0}
                max={120}
                value={age}
                onChange={(e) => setAge(e.target.value)}
                placeholder="选填"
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
              <span>病程</span>
              <input
                value={duration}
                maxLength={64}
                onChange={(e) => setDuration(e.target.value)}
                placeholder="如 3 天"
              />
            </label>
          </div>

          {error && (
            <div className="triage-error">
              <Icon name="alert" size="sm" />
              {error}
            </div>
          )}

          <button className="btn btn-primary" type="submit" disabled={loading}>
            <Icon name="stethoscope" size="sm" />
            {loading ? '正在分诊…' : '开始分诊'}
          </button>

          {options.length > 0 && (
            <div className="triage-options">
              {options.slice(0, 8).map((o) => (
                <span className="chip" key={o.id}>
                  {o.name} · {o.doctor_count}
                </span>
              ))}
              {options.length > 8 && <span className="chip">等 {options.length} 个</span>}
            </div>
          )}
        </form>

        <div className="triage-result">
          {!result && (
            <div className="card triage-empty">
              <span className="triage-empty-icon">
                <Icon name="route" size="lg" />
              </span>
              <p>填写主诉后，这里会给出推荐科室、紧急度与未来 7 天可约号源。</p>
            </div>
          )}

          {result?.safety && (
            <div className="card triage-emergency">
              <div className="triage-emergency-head">
                <Icon name="alert" />
                <div>
                  <strong>急症警报：{result.safety.category}</strong>
                  <span>命中关键词「{result.safety.matched}」</span>
                </div>
              </div>
              <p className="triage-emergency-body">{result.safety.answer}</p>
              <div className="map-nav-row" style={{ marginTop: 12 }}>
                <a href="tel:120" className="btn-emergency-call">
                  <Icon name="pulse" size="sm" />
                  一键呼叫 120
                </a>
                <a
                  className="btn btn-sm map-nav-btn"
                  href={`https://ditu.amap.com/search?query=${encodeURIComponent('附近医院急诊科')}`}
                  target="_blank"
                  rel="noreferrer"
                >
                  <Icon name="mapPin" size="sm" />
                  高德地图 · 附近急诊
                </a>
                <a
                  className="btn btn-sm map-nav-btn"
                  href={`https://map.baidu.com/search/${encodeURIComponent('附近医院急诊科')}`}
                  target="_blank"
                  rel="noreferrer"
                >
                  <Icon name="mapPin" size="sm" />
                  百度地图 · 附近急诊
                </a>
              </div>
            </div>
          )}

          {result && !result.safety && (
            <>
              <div className={`card triage-verdict urgency-${result.urgency}`}>
                <div className="triage-verdict-head">
                  <div>
                    <span className="triage-kicker">推荐科室</span>
                    <h2>{result.department}</h2>
                  </div>
                  <span className={`badge badge-${result.urgency}`}>{URGENCY_LABEL[result.urgency]}</span>
                </div>

                <div className="triage-confidence">
                  <div className="triage-bar">
                    <span style={{ width: `${Math.round(result.confidence * 100)}%` }} />
                  </div>
                  <span>{Math.round(result.confidence * 100)}% 置信度</span>
                </div>

                <p className="triage-reason">{result.reason}</p>

                {result.symptoms.length > 0 && (
                  <div className="triage-symptoms">
                    {result.symptoms.map((s) => (
                      <span className="chip" key={s}>{s}</span>
                    ))}
                  </div>
                )}

                {result.candidates.length > 1 && (
                  <p className="meta">候选科室：{result.candidates.join(' / ')}</p>
                )}

                <div className="map-nav-row" style={{ marginTop: 14 }}>
                  <span className="map-nav-label">
                    <Icon name="mapPin" size="sm" />
                    附近医院导航：
                  </span>
                  <a
                    className="btn btn-sm map-nav-btn"
                    href={`https://ditu.amap.com/search?query=${encodeURIComponent(`附近三甲医院 ${result.department}`)}`}
                    target="_blank"
                    rel="noreferrer"
                  >
                    高德搜「{result.department}」
                  </a>
                  <a
                    className="btn btn-sm map-nav-btn"
                    href={`https://map.baidu.com/search/${encodeURIComponent(`附近三甲医院 ${result.department}`)}`}
                    target="_blank"
                    rel="noreferrer"
                  >
                    百度搜「{result.department}」
                  </a>
                </div>
              </div>

              <div className="card triage-doctors">
                <div className="card-head">
                  <h3>可约医生与号源</h3>
                  <span className="meta">
                    {result.doctors.length} 位医生 · {result.slots.length} 个号源
                  </span>
                </div>

                {result.doctors.length === 0 && (
                  <p className="meta">该科室暂未配置医生，请稍后再试或参考候选科室。</p>
                )}

                {result.doctors.map((doctor) => {
                  const slots = slotsByDoctor.get(doctor.id) ?? []
                  return (
                    <div className="triage-doctor" key={doctor.id}>
                      <div className="triage-doctor-head">
                        <span className="triage-doctor-avatar" aria-hidden="true">
                          {doctor.name.slice(0, 1)}
                        </span>
                        <strong>{doctor.name}</strong>
                        <span className="chip">{doctor.title}</span>
                        <span className="meta">挂号费 ¥{doctor.fee}</span>
                      </div>
                      {doctor.specialty && <p className="triage-specialty">{doctor.specialty}</p>}
                      <div className="triage-slots">
                        {slots.map((slot) => (
                          <button
                            key={slot.id}
                            className="slot"
                            type="button"
                            disabled={bookingId !== null}
                            onClick={() => handleBook(slot)}
                          >
                            <span>{slot.work_date} · {slot.period}</span>
                            <span className="meta">余 {slot.remain_num}</span>
                            <span className="slot-cta">{bookingId === slot.id ? '预约中…' : '预约'}</span>
                          </button>
                        ))}
                        {slots.length === 0 && <span className="meta">近期无余号</span>}
                      </div>
                    </div>
                  )
                })}
              </div>
            </>
          )}

          {notice && (
            <div className="triage-notice">
              <Icon name="check" size="sm" />
              {notice}
            </div>
          )}
        </div>
      </div>

      <div className="card triage-appointments">
        <div className="card-head">
          <h3>我的预约</h3>
          <button className="btn btn-icon" type="button" title="刷新" onClick={loadAppointments}>
            <Icon name="refresh" size="sm" />
          </button>
        </div>

        {appointments.length === 0 && <p className="meta">还没有预约记录。</p>}

        {appointments.map((appointment) => (
          <div className={`appointment ${appointment.status}`} key={appointment.id}>
            <div className="appointment-main">
              <strong>{appointment.department_name} · {appointment.doctor_name}</strong>
              <span className="meta">
                {appointment.work_date} {appointment.period} · ¥{appointment.fee}
              </span>
            </div>
            <span className={`badge ${appointment.status === 'booked' ? 'badge-ok' : 'badge-muted'}`}>
              {appointment.status === 'booked' ? '已预约' : '已取消'}
            </span>
            {appointment.status === 'booked' && (
              <button className="btn" type="button" onClick={() => handleCancel(appointment.id)}>
                取消
              </button>
            )}
          </div>
        ))}
      </div>
    </section>
  )
}
