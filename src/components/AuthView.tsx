import React, { useState } from 'react';
import { Brand } from './Brand';
import { ArrowRight, Key, Lock, Moon, Sun, User, WarningCircle } from '@phosphor-icons/react';
import { api } from '../lib/api';
import type { AuthUser, ThemeMode } from '../types';

interface AuthViewProps {
  needsSetup: boolean;
  theme: ThemeMode;
  onToggleTheme: () => void;
  onAuthenticated: (user: AuthUser) => void;
}

export const AuthView: React.FC<AuthViewProps> = ({
  needsSetup,
  theme,
  onToggleTheme,
  onAuthenticated,
}) => {
  const [mode, setMode] = useState<'login' | 'register'>(needsSetup ? 'register' : 'login');
  const [username, setUsername] = useState('');
  const [displayName, setDisplayName] = useState('');
  const [password, setPassword] = useState('');
  const [inviteCode, setInviteCode] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      if (mode === 'login' && !needsSetup) {
        const res = await api.login({ username, password });
        onAuthenticated(res.user);
      } else {
        const res = await api.register({
          username,
          displayName: displayName || username,
          password,
          inviteCode: needsSetup ? undefined : inviteCode,
        });
        onAuthenticated(res.user);
      }
    } catch (err: any) {
      setError(err?.message || '认证失败，请重试');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="auth-shell">
      <div className="auth-topbar">
        <Brand />
        <button
          type="button"
          className="icon-btn"
          onClick={onToggleTheme}
          aria-label="切换明暗主题"
          title={theme === 'dark' ? '切换浅色模式' : '切换深色模式'}
        >
          {theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
        </button>
      </div>

      <main className="auth-main">
        <div className="auth-card">
          <div className="auth-header">
            <h1 className="auth-title">
              {needsSetup ? '初始化 Edda 管理员账号' : mode === 'login' ? '登录 Edda' : '通过邀请码加入'}
            </h1>
            <p className="auth-desc">
              {needsSetup
                ? '首个注册账号将自动成为管理员，可接入 Colab GPU 节点、配置 LoRA 权重存储并向共同创作者签发邀请码。'
                : '每位创作者的数据集、训练任务与章节文稿均严格隔离；训练完成的 LoRA 权重可按需共享。'}
            </p>
          </div>

          {!needsSetup && (
            <div className="segmented" role="tablist" aria-label="登录或注册">
              <button
                type="button"
                role="tab"
                aria-selected={mode === 'login'}
                className={`segmented-item ${mode === 'login' ? 'is-active' : ''}`}
                onClick={() => {
                  setMode('login');
                  setError(null);
                }}
              >
                账号登录
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={mode === 'register'}
                className={`segmented-item ${mode === 'register' ? 'is-active' : ''}`}
                onClick={() => {
                  setMode('register');
                  setError(null);
                }}
              >
                邀请码注册
              </button>
            </div>
          )}

          {error && (
            <div className="error-card" role="alert" style={{ marginBottom: 14 }}>
              <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
                <WarningCircle size={16} style={{ color: 'var(--status-error)', flexShrink: 0 }} />
                <span>{error}</span>
              </div>
            </div>
          )}

          <form className="auth-form" onSubmit={handleSubmit}>
            <div className="field-group">
              <label className="field-label" htmlFor="auth-user">
                用户名（字母或数字）
              </label>
              <div className="input-with-icon">
                <User size={15} className="input-icon" />
                <input
                  id="auth-user"
                  className="minimal-input minimal-input--lg minimal-input--icon"
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                  placeholder="例如：admin 或 alice"
                  autoComplete="username"
                  required
                />
              </div>
            </div>

            {(needsSetup || mode === 'register') && (
              <div className="field-group">
                <label className="field-label" htmlFor="auth-display">
                  创作者署名（选填）
                </label>
                <input
                  id="auth-display"
                  className="minimal-input minimal-input--lg"
                  value={displayName}
                  onChange={(e) => setDisplayName(e.target.value)}
                  placeholder="在共享 LoRA 时显示给协作者"
                />
              </div>
            )}

            <div className="field-group">
              <label className="field-label" htmlFor="auth-pass">
                密码（至少 6 位）
              </label>
              <div className="input-with-icon">
                <Lock size={15} className="input-icon" />
                <input
                  id="auth-pass"
                  type="password"
                  className="minimal-input minimal-input--lg minimal-input--icon"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="请输入密码"
                  autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
                  required
                  minLength={6}
                />
              </div>
            </div>

            {!needsSetup && mode === 'register' && (
              <div className="field-group">
                <label className="field-label" htmlFor="auth-invite">
                  协作者邀请码
                </label>
                <div className="input-with-icon">
                  <Key size={15} className="input-icon" />
                  <input
                    id="auth-invite"
                    className="minimal-input minimal-input--lg minimal-input--icon mono"
                    value={inviteCode}
                    onChange={(e) => setInviteCode(e.target.value)}
                    placeholder="EDDA-XXXXXX-XXXX"
                    required
                  />
                </div>
              </div>
            )}

            <button type="submit" className="btn btn--primary btn--lg" disabled={submitting}>
              <span>
                {submitting
                  ? '提交中…'
                  : needsSetup
                    ? '创建管理员账号并进入'
                    : mode === 'login'
                      ? '进入工作台'
                      : '完成注册'}
              </span>
              <ArrowRight size={15} />
            </button>
          </form>
        </div>
      </main>
    </div>
  );
};
