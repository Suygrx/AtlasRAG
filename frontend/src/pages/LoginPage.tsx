import { useState } from 'react';
import { ArrowLeft, ShieldCheck } from 'lucide-react';
import { checkPhoneAvailable, login, register } from '../api';

type LoginPageProps = {
  onLogin: (session: import('../types').UserSession) => void;
  onBack: () => void;
};

const PHONE_RE = /^1[3-9]\d{9}$/;

function LoginPage({ onLogin, onBack }: LoginPageProps) {
  const [mode, setMode] = useState<'login' | 'register'>('login');
  const [registerStep, setRegisterStep] = useState<1 | 2>(1);
  const [phone, setPhone] = useState('');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [loading, setLoading] = useState(false);

  const switchMode = (nextMode: 'login' | 'register') => {
    setMode(nextMode);
    setRegisterStep(1);
    setPassword('');
    setConfirmPassword('');
    setError('');
    setNotice('');
  };

  const checkPhone = async () => {
    const value = phone.trim();
    if (!PHONE_RE.test(value)) {
      setError('请输入正确的手机号');
      return;
    }
    if (loading) return;
    setLoading(true);
    setError('');
    setNotice('');
    try {
      const available = await checkPhoneAvailable(value);
      if (available) {
        setRegisterStep(2);
        setNotice('手机号可以注册');
      } else {
        setError('该手机号已注册');
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : '手机号校验失败');
    } finally {
      setLoading(false);
    }
  };

  const submitLogin = async () => {
    const value = phone.trim();
    if (!PHONE_RE.test(value)) {
      setError('请输入正确的手机号');
      return;
    }
    if (!password) {
      setError('请输入密码');
      return;
    }
    if (loading) return;
    setLoading(true);
    setError('');
    try {
      onLogin(await login(value, password));
    } catch (err) {
      setError(err instanceof Error ? err.message : '登录失败');
    } finally {
      setLoading(false);
    }
  };

  const submitRegister = async () => {
    if (loading || registerStep !== 2) return;
    if (password.length < 8 || password.length > 64 || !/[A-Za-z]/.test(password) || !/\d/.test(password)) {
      setError('密码需为 8-64 位，且同时包含字母和数字');
      return;
    }
    if (password !== confirmPassword) {
      setError('两次输入的密码不一致');
      return;
    }
    setLoading(true);
    setError('');
    try {
      onLogin(await register(phone.trim(), password, confirmPassword));
    } catch (err) {
      setError(err instanceof Error ? err.message : '注册失败');
    } finally {
      setLoading(false);
    }
  };

  const submit = () => {
    if (mode === 'login') {
      void submitLogin();
      return;
    }
    if (registerStep === 1) {
      void checkPhone();
      return;
    }
    void submitRegister();
  };

  return (
    <main className="auth-shell">
      <button className="auth-back-button" type="button" onClick={onBack}>
        <ArrowLeft size={16} /> 返回首页
      </button>
      <section className="auth-card">
        <div className="auth-brand-panel">
          <img className="auth-logo" src={`${import.meta.env.BASE_URL}atlas.svg`} alt="AtlasRAG logo" />
          <div className="auth-title-block">
            <h1>AtlasRAG</h1>
            <p>知识问答平台</p>
          </div>
          <p className="auth-description">
            面向公众讲解、研究检索与知识管理场景，整合项目、藏品、文献与图谱资料，提供可追溯的智能问答服务。
          </p>
          <div className="auth-feature-grid" aria-label="系统能力">
            <span>知识库检索</span><span>图谱问答</span><span>来源引用</span><span>角色权限</span>
          </div>
        </div>
        <div className="auth-login-panel">
          <div className="login-heading"><strong>{mode === 'login' ? '登录' : '注册'}</strong></div>
          <div className="auth-mode-tabs" role="tablist">
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'login'}
              className={mode === 'login' ? 'active' : ''}
              onClick={() => switchMode('login')}
            >
              登录
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'register'}
              className={mode === 'register' ? 'active' : ''}
              onClick={() => switchMode('register')}
            >
              注册
            </button>
          </div>
          <form
            className="auth-form"
            onSubmit={(event) => {
              event.preventDefault();
              submit();
            }}
          >
            <label>
              手机号
              <input
                value={phone}
                onChange={(event) => setPhone(event.target.value.replace(/[^\d]/g, '').slice(0, 11))}
                placeholder="请输入手机号"
                inputMode="numeric"
                autoComplete="tel-national"
                required
              />
            </label>
            {mode === 'login' || registerStep === 2 ? (
              <>
                <label>
                  密码
                  <input
                    type="password"
                    value={password}
                    onChange={(event) => setPassword(event.target.value)}
                    placeholder={mode === 'register' ? '8-64 位，包含字母和数字' : '请输入密码'}
                    autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
                    required
                  />
                </label>
                {mode === 'register' ? (
                  <label>
                    确认密码
                    <input
                      type="password"
                      value={confirmPassword}
                      onChange={(event) => setConfirmPassword(event.target.value)}
                      placeholder="请再次输入密码"
                      autoComplete="new-password"
                      required
                    />
                  </label>
                ) : null}
              </>
            ) : null}
            {mode === 'register' && registerStep === 2 ? (
              <button
                className="auth-secondary-button"
                type="button"
                onClick={() => {
                  setRegisterStep(1);
                  setPassword('');
                  setConfirmPassword('');
                  setError('');
                  setNotice('');
                }}
              >
                返回上一步
              </button>
            ) : null}
            <button className="login-button" type="submit" disabled={loading}>
              {loading ? '处理中...' : mode === 'login' ? '登录' : registerStep === 1 ? '下一步' : '注册'}
            </button>
          </form>
          {error ? <div className="auth-error">{error}</div> : null}
          {notice ? <div className="auth-success">{notice}</div> : null}
          <div className="auth-note"><ShieldCheck size={16} />账号权限由平台统一管理</div>
        </div>
      </section>
    </main>
  );
}

export default LoginPage;
