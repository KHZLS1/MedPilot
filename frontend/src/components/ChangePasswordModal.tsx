import { useEffect, useState } from 'react'
import Icon from './Icon'
import { changePassword } from '../api/client'

export default function ChangePasswordModal({
  username,
  onClose,
}: {
  username: string
  onClose: () => void
}) {
  const [currentPassword, setCurrentPassword] = useState('')
  const [newPassword, setNewPassword] = useState('')
  const [confirmPassword, setConfirmPassword] = useState('')
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault()
    setError('')
    setNotice('')
    if (newPassword.length < 6) {
      setError('新密码长度至少为 6 位')
      return
    }
    if (newPassword !== confirmPassword) {
      setError('两次输入的新密码不一致')
      return
    }
    setSaving(true)
    try {
      const res = await changePassword(currentPassword, newPassword)
      setNotice(res.message || '密码修改成功')
      setCurrentPassword('')
      setNewPassword('')
      setConfirmPassword('')
    } catch (err) {
      setError(err instanceof Error ? err.message : '修改密码失败')
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="modal-overlay" onClick={onClose}>
      <form
        className="modal-card"
        role="dialog"
        aria-modal="true"
        aria-label="修改密码"
        onClick={(e) => e.stopPropagation()}
        onSubmit={handleSubmit}
      >
        <div className="modal-head">
          <Icon name="lock" size="sm" />
          <h3>账号安全 · 修改密码</h3>
          <button className="btn btn-icon" type="button" aria-label="关闭" onClick={onClose}>
            <Icon name="x" size="sm" />
          </button>
        </div>

        <p className="meta">当前登录账号：<strong>{username}</strong></p>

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

        <label className="field">
          <span>当前密码</span>
          <input
            type="password"
            value={currentPassword}
            autoComplete="current-password"
            onChange={(e) => setCurrentPassword(e.target.value)}
            required
          />
        </label>
        <label className="field">
          <span>新密码（6 位以上）</span>
          <input
            type="password"
            value={newPassword}
            autoComplete="new-password"
            onChange={(e) => setNewPassword(e.target.value)}
            required
          />
        </label>
        <label className="field">
          <span>确认新密码</span>
          <input
            type="password"
            value={confirmPassword}
            autoComplete="new-password"
            onChange={(e) => setConfirmPassword(e.target.value)}
            required
          />
        </label>

        <div className="modal-actions">
          <button className="btn" type="button" onClick={onClose}>
            关闭
          </button>
          <button className="btn btn-primary" type="submit" disabled={saving}>
            <Icon name="check" size="sm" />
            {saving ? '提交中…' : '保存新密码'}
          </button>
        </div>
      </form>
    </div>
  )
}
