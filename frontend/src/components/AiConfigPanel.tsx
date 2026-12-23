import { useEffect, useMemo, useState } from 'react'
import Icon from './Icon'
import type { AuthUser } from '../api/client'
import {
  activateLlmProvider,
  createCustomLlmProvider,
  deleteLlmProvider,
  fetchAiConfig,
  fetchLlmProviders,
  resetPersonalLlm,
  saveAiConfig,
  saveLlmProvider,
  testLlmProvider,
  updateMultimodalBindings,
  type ActiveLlmInfo,
  type AiConfigResponse,
  type AiTestResult,
  type LlmProvider,
  type LlmProvidersResponse,
} from '../api/triage'

interface PromptFieldDef {
  key: string
  label: string
  hint: string
}

const PROMPT_FIELDS: PromptFieldDef[] = [
  {
    key: 'prompt.medical',
    label: '医学回答 Prompt',
    hint: '必须保留 {context}、{user_statement}、{question} 占位符',
  },
  {
    key: 'prompt.chat',
    label: '会话语义 Prompt',
    hint: '必须保留 {history}、{question} 占位符',
  },
  {
    key: 'prompt.insufficient',
    label: '无资料兜底 Prompt',
    hint: '必须保留 {situation}、{history}、{question} 占位符',
  },
  {
    key: 'prompt.triage',
    label: '分诊 Prompt',
    hint: '必须保留 {departments}、{question}、{context}、{age}、{sex}、{duration} 占位符',
  },
]

const NEW_CUSTOM_ID = '__new_custom__'

export default function AiConfigPanel({
  user,
  onActiveChange,
}: {
  user: AuthUser
  onActiveChange?: (active: ActiveLlmInfo) => void
}) {
  const isAdmin = user.role === 'admin'

  // ===== 多厂商模型配置状态 =====
  const [data, setData] = useState<LlmProvidersResponse | null>(null)
  const [selectedId, setSelectedId] = useState<string>('')
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [activating, setActivating] = useState(false)
  const [testing, setTesting] = useState(false)
  const [deleting, setDeleting] = useState(false)

  // 编辑器表单草稿
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [baseUrl, setBaseUrl] = useState('')
  const [model, setModel] = useState('')
  const [auxModel, setAuxModel] = useState('')
  const [visionModel, setVisionModel] = useState('')
  const [temperature, setTemperature] = useState('0.3')
  const [apiKey, setApiKey] = useState('')
  const [showKey, setShowKey] = useState(false)

  const [notice, setNotice] = useState('')
  const [error, setError] = useState('')
  const [testResult, setTestResult] = useState<AiTestResult | null>(null)
  const [visionBinding, setVisionBinding] = useState('')
  const [asrBinding, setAsrBinding] = useState('')
  const [savingBindings, setSavingBindings] = useState(false)
  const [resettingPersonal, setResettingPersonal] = useState(false)

  // ===== 管理员 Prompt 热配置状态 =====
  const [promptConfig, setPromptConfig] = useState<AiConfigResponse | null>(null)
  const [promptForm, setPromptForm] = useState<Record<string, string>>({})
  const [promptSaving, setPromptSaving] = useState(false)
  const [promptNotice, setPromptNotice] = useState('')
  const [promptError, setPromptError] = useState('')

  const allProviders = useMemo<LlmProvider[]>(() => {
    if (!data) return []
    return [...data.presets, ...data.custom_providers]
  }, [data])

  const selectedProvider = useMemo<LlmProvider | null>(() => {
    if (selectedId === NEW_CUSTOM_ID) return null
    return allProviders.find((p) => p.id === selectedId) ?? null
  }, [allProviders, selectedId])

  const isCreatingCustom = selectedId === NEW_CUSTOM_ID

  function populateEditor(p: LlmProvider | null) {
    setTestResult(null)
    setApiKey('')
    setShowKey(false)
    if (!p) {
      setName('')
      setDescription('')
      setBaseUrl('')
      setModel('')
      setAuxModel('')
      setVisionModel('')
      setTemperature('0.3')
      return
    }
    setName(p.name)
    setDescription(p.description || '')
    setBaseUrl(p.saved_base_url || p.base_url || '')
    setModel(p.saved_model || p.default_model || '')
    setAuxModel(p.saved_aux_model || '')
    setVisionModel(p.saved_vision_model || '')
    setTemperature(p.saved_temperature || '0.3')
  }

  function applyProvidersResponse(res: LlmProvidersResponse, focusId?: string) {
    setData(res)
    onActiveChange?.(res.active)
    setVisionBinding(res.active.vision_provider_binding || '')
    setAsrBinding(res.active.asr_provider_binding || '')
    const combined = [...res.presets, ...res.custom_providers]
    const nextId =
      focusId && combined.some((p) => p.id === focusId)
        ? focusId
        : combined.some((p) => p.id === res.active_provider)
          ? res.active_provider
          : combined[0]?.id || ''
    setSelectedId(nextId)
    populateEditor(combined.find((p) => p.id === nextId) ?? null)
  }

  async function loadAll() {
    setLoading(true)
    setError('')
    try {
      const res = await fetchLlmProviders()
      applyProvidersResponse(res)
    } catch (e) {
      setError(e instanceof Error ? e.message : '加载大模型配置失败')
    } finally {
      setLoading(false)
    }

    if (isAdmin) {
      try {
        const cfg = await fetchAiConfig()
        setPromptConfig(cfg)
        const filled: Record<string, string> = {}
        for (const f of PROMPT_FIELDS) {
          filled[f.key] = cfg.values[f.key] || cfg.defaults[f.key] || ''
        }
        setPromptForm(filled)
      } catch (e) {
        setPromptError(e instanceof Error ? e.message : '加载 Prompt 配置失败')
      }
    }
  }

  useEffect(() => {
    loadAll()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isAdmin])

  function handleSelectProvider(id: string) {
    setNotice('')
    setError('')
    if (id === NEW_CUSTOM_ID) {
      setSelectedId(NEW_CUSTOM_ID)
      populateEditor(null)
      return
    }
    const target = allProviders.find((p) => p.id === id) ?? null
    setSelectedId(id)
    populateEditor(target)
  }

  async function handleSave(activate: boolean) {
    setError('')
    setNotice('')
    setTestResult(null)
    if (isCreatingCustom && !name.trim()) {
      setError('请填写自定义厂商名称')
      return
    }
    if (!baseUrl.trim()) {
      setError('请填写接口地址（Base URL）')
      return
    }
    if (!model.trim()) {
      setError('请填写主模型名称')
      return
    }

    setSaving(true)
    try {
      let res: LlmProvidersResponse
      let targetId: string
      if (isCreatingCustom) {
        res = await createCustomLlmProvider({
          name: name.trim(),
          description: description.trim(),
          base_url: baseUrl.trim(),
          model: model.trim(),
          aux_model: auxModel.trim(),
          vision_model: visionModel.trim(),
          temperature: temperature.trim() || '0.3',
          api_key: apiKey.trim() || undefined,
          activate,
        })
        const created = res.custom_providers[res.custom_providers.length - 1]
        targetId = activate ? res.active_provider : created?.id || res.active_provider
      } else if (selectedProvider) {
        res = await saveLlmProvider(selectedProvider.id, {
          name: selectedProvider.is_custom ? name.trim() : undefined,
          description: selectedProvider.is_custom ? description.trim() : undefined,
          base_url: baseUrl.trim(),
          model: model.trim(),
          aux_model: auxModel.trim(),
          vision_model: visionModel.trim(),
          temperature: temperature.trim() || '0.3',
          api_key: apiKey.trim() || undefined,
          activate,
        })
        targetId = selectedProvider.id
      } else {
        return
      }
      applyProvidersResponse(res, targetId)
      setNotice(
        activate
          ? `已保存并启用「${res.active.provider_name} · ${res.active.model}」，下次启动将默认沿用此配置`
          : '已保存该厂商配置（当前默认模型未变更）',
      )
    } catch (e) {
      setError(e instanceof Error ? e.message : '保存失败')
    } finally {
      setSaving(false)
    }
  }

  async function handleActivate(providerId: string) {
    setActivating(true)
    setError('')
    setNotice('')
    try {
      const res = await activateLlmProvider(providerId)
      applyProvidersResponse(res, providerId)
      setNotice(`已切换默认模型为「${res.active.provider_name} · ${res.active.model}」，下次启动将自动沿用`)
    } catch (e) {
      setError(e instanceof Error ? e.message : '切换失败')
    } finally {
      setActivating(false)
    }
  }

  async function handleClearKey() {
    if (!selectedProvider) return
    if (!confirm(`确定清除「${selectedProvider.name}」已保存的 API Key 吗？`)) return
    setSaving(true)
    setError('')
    setNotice('')
    try {
      const res = await saveLlmProvider(selectedProvider.id, {
        name: selectedProvider.is_custom ? name.trim() || selectedProvider.name : undefined,
        description: selectedProvider.is_custom ? description.trim() : undefined,
        base_url: baseUrl.trim() || selectedProvider.base_url,
        model: model.trim() || selectedProvider.default_model,
        aux_model: auxModel.trim(),
        vision_model: visionModel.trim(),
        temperature: temperature.trim() || '0.3',
        clear_api_key: true,
        activate: selectedProvider.is_active,
      })
      applyProvidersResponse(res, selectedProvider.id)
      setNotice(`已清除「${selectedProvider.name}」库中保存的 API Key`)
    } catch (e) {
      setError(e instanceof Error ? e.message : '清除密钥失败')
    } finally {
      setSaving(false)
    }
  }

  async function handleDeleteOrReset() {
    if (!selectedProvider) return
    const msg = selectedProvider.is_custom
      ? `确定删除自定义厂商「${selectedProvider.name}」吗？`
      : `确定重置「${selectedProvider.name}」的已保存配置并恢复预设默认值吗？`
    if (!confirm(msg)) return

    setDeleting(true)
    setError('')
    setNotice('')
    try {
      const res = await deleteLlmProvider(selectedProvider.id)
      applyProvidersResponse(res, selectedProvider.is_custom ? undefined : selectedProvider.id)
      setNotice(
        selectedProvider.is_custom
          ? `已删除自定义厂商「${selectedProvider.name}」`
          : `已重置「${selectedProvider.name}」为预设默认值`,
      )
    } catch (e) {
      setError(e instanceof Error ? e.message : '操作失败')
    } finally {
      setDeleting(false)
    }
  }

  async function handleTest() {
    setTesting(true)
    setError('')
    setTestResult(null)
    try {
      const res = await testLlmProvider({
        provider_id: isCreatingCustom ? undefined : selectedProvider?.id,
        base_url: baseUrl.trim() || undefined,
        model: model.trim() || undefined,
        api_key: apiKey.trim() || undefined,
      })
      setTestResult(res)
    } catch (e) {
      setError(e instanceof Error ? e.message : '连通性测试失败')
    } finally {
      setTesting(false)
    }
  }

  async function handleSaveBindings() {
    setSavingBindings(true)
    setError('')
    setNotice('')
    try {
      const res = await updateMultimodalBindings({
        vision_provider: visionBinding,
        asr_provider: asrBinding,
      })
      applyProvidersResponse(res, selectedId || undefined)
      setNotice('已保存跨厂商视觉与语音能力绑定（立即生效）')
    } catch (e) {
      setError(e instanceof Error ? e.message : '保存多模态绑定失败')
    } finally {
      setSavingBindings(false)
    }
  }

  async function handleResetPersonal() {
    if (!confirm('确定清除当前账号的个人模型覆盖并恢复沿用系统全局默认吗？')) return
    setResettingPersonal(true)
    setError('')
    setNotice('')
    try {
      const res = await resetPersonalLlm()
      applyProvidersResponse(res)
      setNotice('已恢复沿用系统全局默认模型配置')
    } catch (e) {
      setError(e instanceof Error ? e.message : '恢复默认失败')
    } finally {
      setResettingPersonal(false)
    }
  }

  async function handleSavePrompts(e: React.FormEvent) {
    e.preventDefault()
    if (!promptConfig) return
    setPromptSaving(true)
    setPromptError('')
    setPromptNotice('')
    try {
      const payload: Record<string, string> = {}
      for (const f of PROMPT_FIELDS) {
        const val = (promptForm[f.key] ?? '').trim()
        const def = promptConfig.defaults[f.key] ?? ''
        payload[f.key] = val === def ? '' : val
      }
      const saved = await saveAiConfig(payload)
      setPromptConfig(saved)
      const filled: Record<string, string> = {}
      for (const f of PROMPT_FIELDS) {
        filled[f.key] = saved.values[f.key] || saved.defaults[f.key] || ''
      }
      setPromptForm(filled)
      setPromptNotice(`Prompt 已保存（实际变更 ${saved.updated} 项，下一个请求立即生效）`)
    } catch (err) {
      setPromptError(err instanceof Error ? err.message : '保存 Prompt 失败')
    } finally {
      setPromptSaving(false)
    }
  }

  return (
    <section className="view-shell cfg">
      <header className="view-head">
        <div>
          <h1>大模型配置中心</h1>
          <p>
            内置 8 家主流大模型厂商预设，也支持添加任意 OpenAI 兼容自定义接口。配置保存后立即生效，
            并自动记忆为下次启动默认模型。
          </p>
        </div>
        <button className="btn" type="button" onClick={loadAll} disabled={loading}>
          <Icon name="refresh" size="sm" className={loading ? 'spin' : ''} />
          刷新配置
        </button>
      </header>

      {data && (
        <div className="card llm-active-banner">
          <div className="llm-active-left">
            <span className="llm-active-icon">
              <Icon name="sliders" size="sm" />
            </span>
            <div className="llm-active-meta">
              <div className="llm-active-title">
                <span className="llm-active-kicker">
                  {data.scope === 'personal' ? '当前账号生效' : '全局默认生效'}
                </span>
                <strong>{data.active.provider_name}</strong>
                <span className="badge badge-routine mono">{data.active.model}</span>
                <span className={`badge ${data.active.api_key_set ? 'badge-ok' : 'badge-warn'}`}>
                  {data.active.api_key_set
                    ? `密钥已配置${data.active.api_key_masked ? ` (${data.active.api_key_masked})` : ''}`
                    : '未配置 API Key'}
                </span>
                {data.active.vision_supported && (
                  <span
                    className="badge badge-ok"
                    title={`视觉识别：${data.active.vision_provider_name || ''} · ${data.active.vision_model}`}
                  >
                    图片解读：{data.active.vision_provider_name || '已就绪'}
                  </span>
                )}
                {data.active.asr_supported && (
                  <span
                    className="badge badge-routine"
                    title={`云端语音：${data.active.asr_provider_name || ''} · ${data.active.asr_model}`}
                  >
                    云端语音：{data.active.asr_provider_name || '已就绪'}
                  </span>
                )}
              </div>
              <div className="llm-active-sub">
                <span className="mono">{data.active.base_url}</span>
                <span>
                  ·{' '}
                  {data.scope === 'personal'
                    ? '普通用户修改仅作用于本人账号，不影响其他用户'
                    : '管理员修改将作为系统全局默认，重启后自动沿用'}
                </span>
              </div>
            </div>
          </div>
          {data.scope === 'personal' && data.has_personal_override && (
            <button
              type="button"
              className="btn btn-sm"
              disabled={resettingPersonal}
              onClick={() => void handleResetPersonal()}
            >
              {resettingPersonal ? '恢复中…' : '恢复系统默认'}
            </button>
          )}
        </div>
      )}

      {data && (
        <div className="card llm-mm-bar">
          <div className="llm-mm-info">
            <strong>跨厂商多模态能力混搭</strong>
            <span className="meta">
              主问答切到纯文本模型（如 DeepSeek 官方）时，图片解读与云端语音可自动或指定复用其他已配置厂商。
            </span>
          </div>
          <div className="llm-mm-controls">
            <label className="field">
              <span>图片视觉厂商</span>
              <select value={visionBinding} onChange={(e) => setVisionBinding(e.target.value)}>
                <option value="">自动（优先当前厂商，不足时跨厂商复用）</option>
                {allProviders
                  .filter((p) => p.configured || p.vision_model || p.saved_vision_model)
                  .map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name}
                      {p.saved_vision_model || p.vision_model
                        ? `（${p.saved_vision_model || p.vision_model}）`
                        : ''}
                    </option>
                  ))}
              </select>
            </label>
            <label className="field">
              <span>云端语音厂商</span>
              <select value={asrBinding} onChange={(e) => setAsrBinding(e.target.value)}>
                <option value="">自动（优先当前厂商，不足时跨厂商复用）</option>
                {data.presets
                  .filter((p) => p.asr_model)
                  .map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name}（{p.asr_model}）
                    </option>
                  ))}
              </select>
            </label>
            <button
              type="button"
              className="btn btn-sm"
              disabled={savingBindings}
              onClick={() => void handleSaveBindings()}
            >
              <Icon name="check" size="sm" />
              {savingBindings ? '保存中…' : '保存绑定'}
            </button>
          </div>
        </div>
      )}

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

      {loading && <div className="card cfg-loading">正在读取大模型配置…</div>}

      {!loading && data && (
        <div className="llm-layout">
          {/* 左侧：厂商列表（内置预设 + 自定义厂商） */}
          <div className="llm-sidebar">
            <div className="llm-group-head">
              <span>主流厂商预设</span>
              <span className="meta">{data.presets.length} 家</span>
            </div>
            <div className="llm-provider-list">
              {data.presets.map((p) => {
                const isSelected = selectedId === p.id
                return (
                  <button
                    key={p.id}
                    type="button"
                    className={`llm-provider-card${isSelected ? ' is-selected' : ''}${p.is_active ? ' is-active' : ''}`}
                    onClick={() => handleSelectProvider(p.id)}
                  >
                    <div className="llm-provider-top">
                      <span className="llm-provider-name">{p.name}</span>
                      {p.is_active ? (
                        <span className="llm-state is-active">当前使用</span>
                      ) : p.configured ? (
                        <span className="llm-state is-ready">已配置</span>
                      ) : (
                        <span className="llm-state">{p.badge}</span>
                      )}
                    </div>
                    <span className="llm-provider-desc">{p.description}</span>
                  </button>
                )
              })}
            </div>

            <div className="llm-group-head" style={{ marginTop: 14 }}>
              <span>自定义厂商</span>
              <span className="meta">{data.custom_providers.length} 个</span>
            </div>
            <div className="llm-provider-list">
              {data.custom_providers.map((p) => {
                const isSelected = selectedId === p.id
                return (
                  <button
                    key={p.id}
                    type="button"
                    className={`llm-provider-card${isSelected ? ' is-selected' : ''}${p.is_active ? ' is-active' : ''}`}
                    onClick={() => handleSelectProvider(p.id)}
                  >
                    <div className="llm-provider-top">
                      <span className="llm-provider-name">{p.name}</span>
                      {p.is_active ? (
                        <span className="llm-state is-active">当前使用</span>
                      ) : (
                        <span className="llm-state is-ready">自定义</span>
                      )}
                    </div>
                    <span className="llm-provider-desc mono">{p.saved_model || p.base_url}</span>
                  </button>
                )
              })}

              <button
                type="button"
                className={`llm-add-btn${isCreatingCustom ? ' is-selected' : ''}`}
                onClick={() => handleSelectProvider(NEW_CUSTOM_ID)}
              >
                <Icon name="plus" size="sm" />
                添加自定义大模型厂商
              </button>
            </div>
          </div>

          {/* 右侧：厂商详细配置表单 */}
          <form
            className="card llm-editor"
            onSubmit={(e) => {
              e.preventDefault()
              handleSave(true)
            }}
          >
            <div className="llm-editor-head">
              <div>
                <div className="llm-editor-title">
                  <h3>{isCreatingCustom ? '新增自定义大模型厂商' : selectedProvider?.name || '模型配置'}</h3>
                  {!isCreatingCustom && selectedProvider?.is_active && (
                    <span className="badge badge-ok">当前使用中</span>
                  )}
                  {!isCreatingCustom && selectedProvider && !selectedProvider.is_active && selectedProvider.badge && (
                    <span className="badge badge-muted">{selectedProvider.badge}</span>
                  )}
                </div>
                <p className="meta">
                  {isCreatingCustom
                    ? '支持任意兼容 OpenAI Chat Completions 协议的 API 网关、私有化部署或中转服务'
                    : selectedProvider?.description}
                </p>
              </div>
              {!isCreatingCustom && selectedProvider?.docs_url && (
                <a
                  className="btn btn-sm"
                  href={selectedProvider.docs_url}
                  target="_blank"
                  rel="noreferrer"
                >
                  <Icon name="link" size="sm" />
                  获取 Key
                </a>
              )}
            </div>

            {(isCreatingCustom || selectedProvider?.is_custom) && (
              <div className="cfg-grid">
                <label className="field">
                  <span>厂商名称 *</span>
                  <input
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    placeholder="例如：公司私有 vLLM / OpenRouter / OneAPI"
                    maxLength={40}
                    required
                  />
                </label>
                <label className="field">
                  <span>备注说明（可选）</span>
                  <input
                    value={description}
                    onChange={(e) => setDescription(e.target.value)}
                    placeholder="例如：内网 GPU 推理节点"
                    maxLength={120}
                  />
                </label>
              </div>
            )}

            <label className="field">
              <span>接口地址（Base URL）*</span>
              <input
                value={baseUrl}
                onChange={(e) => setBaseUrl(e.target.value)}
                placeholder="https://api.deepseek.com/v1"
                required
              />
              <small>
                OpenAI 兼容接口根地址（通常以 /v1 结尾）。
                {!isCreatingCustom &&
                  selectedProvider &&
                  !selectedProvider.is_custom &&
                  baseUrl.trim() !== selectedProvider.base_url && (
                    <button
                      type="button"
                      className="link-btn"
                      onClick={() => setBaseUrl(selectedProvider.base_url)}
                    >
                      恢复官方默认地址
                    </button>
                  )}
              </small>
            </label>

            <div className="field">
              <span>主模型名称 *</span>
              {!isCreatingCustom && selectedProvider && selectedProvider.models.length > 0 && (
                <div className="llm-model-chips">
                  {selectedProvider.models.map((m) => (
                    <button
                      key={m}
                      type="button"
                      className={`chip${model.trim() === m ? ' is-on' : ''}`}
                      onClick={() => setModel(m)}
                    >
                      {m}
                    </button>
                  ))}
                </div>
              )}
              <input
                value={model}
                onChange={(e) => setModel(e.target.value)}
                placeholder="点选上方推荐模型，或直接输入任意模型 ID"
                required
              />
              <small>支持直接输入厂商最新的模型名或自定义推理接入点 ID。</small>
            </div>

            <div className="field">
              <span>API Key {!isCreatingCustom && selectedProvider?.requires_api_key ? '*' : '（可选）'}</span>
              <div className="llm-key-wrap">
                <input
                  type={showKey ? 'text' : 'password'}
                  value={apiKey}
                  onChange={(e) => setApiKey(e.target.value)}
                  placeholder={
                    !isCreatingCustom && selectedProvider?.api_key_set
                      ? `已保存 ${selectedProvider.api_key_masked}（留空则保持不变）`
                      : !isCreatingCustom && selectedProvider && !selectedProvider.requires_api_key
                        ? '本地模型可留空（自动填充占位值）'
                        : '请输入该厂商的 API Key（保存时加密存储）'
                  }
                  autoComplete="new-password"
                />
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setShowKey((v) => !v)}
                >
                  {showKey ? '隐藏' : '显示'}
                </button>
              </div>
              <small>
                API Key 使用对称加密落库，页面绝不回传明文。
                {!isCreatingCustom && selectedProvider?.api_key_source === 'saved' && (
                  <button type="button" className="link-btn" onClick={handleClearKey}>
                    清除已保存密钥
                  </button>
                )}
              </small>
            </div>

            <div className="cfg-grid">
              <label className="field">
                <span>辅助模型（可选）</span>
                <input
                  value={auxModel}
                  onChange={(e) => setAuxModel(e.target.value)}
                  placeholder="留空则与主模型一致"
                />
                <small>用于查询改写、分诊判断等轻量任务，可填更快的轻量模型。</small>
              </label>
              <label className="field">
                <span>采样温度（0 ~ 2）</span>
                <input
                  type="number"
                  step="0.1"
                  min={0}
                  max={2}
                  value={temperature}
                  onChange={(e) => setTemperature(e.target.value)}
                />
                <small>医学问答推荐 0.2 ~ 0.4，数值越低回答越严谨稳定。</small>
              </label>
            </div>

            <label className="field">
              <span>视觉识别模型（医疗图片 / 化验单解读，可选）</span>
              <input
                value={visionModel}
                onChange={(e) => setVisionModel(e.target.value)}
                placeholder={
                  !isCreatingCustom && selectedProvider?.vision_model
                    ? `留空使用厂商默认：${selectedProvider.vision_model}`
                    : '例如：Qwen/Qwen3-VL-32B-Instruct、qwen-vl-max、gpt-4o-mini'
                }
              />
              <small>
                用于对话中上传化验单、体检报告截图或患处照片时的视觉解析；留空则自动使用厂商内置视觉模型。
              </small>
            </label>

            <div className="cfg-actions">
              <button className="btn btn-primary" type="submit" disabled={saving || activating}>
                <Icon name="check" size="sm" />
                {saving
                  ? '保存中…'
                  : isCreatingCustom
                    ? '创建并设为默认'
                    : '保存并设为默认'}
              </button>

              <button
                className="btn"
                type="button"
                onClick={handleTest}
                disabled={testing || saving}
              >
                <Icon name="pulse" size="sm" className={testing ? 'spin' : ''} />
                {testing ? '测试中…' : '测试连通性'}
              </button>

              {!isCreatingCustom && selectedProvider && !selectedProvider.is_active && (
                <>
                  <button
                    className="btn"
                    type="button"
                    onClick={() => handleSave(false)}
                    disabled={saving}
                  >
                    仅保存配置
                  </button>
                  {selectedProvider.configured && (
                    <button
                      className="btn"
                      type="button"
                      onClick={() => handleActivate(selectedProvider.id)}
                      disabled={activating}
                    >
                      {activating ? '切换中…' : '直接切换启用'}
                    </button>
                  )}
                </>
              )}

              {!isCreatingCustom && selectedProvider && (selectedProvider.is_custom || selectedProvider.configured) && (
                <button
                  className="btn llm-danger-btn"
                  type="button"
                  onClick={handleDeleteOrReset}
                  disabled={deleting}
                >
                  <Icon name="trash" size="sm" />
                  {selectedProvider.is_custom ? '删除厂商' : '重置预设'}
                </button>
              )}
            </div>

            {testResult && (
              <div className={`cfg-test ${testResult.ok ? 'ok' : 'fail'}`} role="status">
                {testResult.ok
                  ? `✅ 连通正常 · 模型 ${testResult.model || model} · 耗时 ${testResult.elapsed_ms}ms · 回复「${testResult.reply || ''}」`
                  : `❌ ${testResult.error || '连通失败'}（${testResult.elapsed_ms}ms）`}
              </div>
            )}
          </form>
        </div>
      )}

      {/* 管理员专属：系统 Prompt 模板热配置 */}
      {isAdmin && promptConfig && (
        <form className="card cfg-card" onSubmit={handleSavePrompts}>
          <div className="card-head">
            <h3>系统 Prompt 热配置（管理员）</h3>
            <span className="meta">修改后自动重建对应生成链，无需重启服务</span>
          </div>

          {promptError && (
            <div className="triage-error">
              <Icon name="alert" size="sm" />
              {promptError}
            </div>
          )}

          {PROMPT_FIELDS.map((field) => (
            <label className="field cfg-prompt" key={field.key}>
              <span>{field.label}</span>
              <textarea
                rows={field.key === 'prompt.triage' ? 9 : 6}
                value={promptForm[field.key] ?? ''}
                onChange={(e) => setPromptForm((prev) => ({ ...prev, [field.key]: e.target.value }))}
              />
              <small>{field.hint}</small>
            </label>
          ))}

          <div className="cfg-actions">
            <button className="btn btn-primary" type="submit" disabled={promptSaving}>
              <Icon name="check" size="sm" />
              {promptSaving ? '保存 Prompt 中…' : '保存 Prompt 配置'}
            </button>
            {promptNotice && <span className="triage-notice inline">{promptNotice}</span>}
          </div>
        </form>
      )}
    </section>
  )
}
