import { useEffect, useRef, useState } from 'react';
import {
  ArrowRight, BookOpenText, ChevronDown, History, Library, LogOut,
  MessageCircleMore, Network, Settings2, UserRound, Workflow,
} from 'lucide-react';
import { roleLabels, type UserSession } from '../types';

type HomePageProps = {
  user: UserSession | null;
  onStart: () => void;
  onLogin: () => void;
  onOpenChat: () => void;
  onOpenAdmin: () => void;
  onUserChange: (user: UserSession) => void;
  onLogout: () => void;
};

const subtitles = [
  '面向公众讲解、研究检索与知识管理',
  '整合项目、藏品、文献与图谱资料',
  '来源可追溯的智能问答服务',
];

function HomePage(props: HomePageProps) {
  const [subtitleIndex, setSubtitleIndex] = useState(0);
  const [menuOpen, setMenuOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement>(null);
  const menuButtonRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    const timer = window.setInterval(() => setSubtitleIndex((value) => (value + 1) % subtitles.length), 2800);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    const closeMenu = (event: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(event.target as Node)) setMenuOpen(false);
    };
    const closeWithEscape = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setMenuOpen(false);
        setSettingsOpen(false);
        menuButtonRef.current?.focus();
      }
    };
    document.addEventListener('mousedown', closeMenu);
    document.addEventListener('keydown', closeWithEscape);
    return () => {
      document.removeEventListener('mousedown', closeMenu);
      document.removeEventListener('keydown', closeWithEscape);
    };
  }, []);

  return (
    <div className="home-container">
      <div className="ambient" aria-hidden="true">
        <span className="orb orb-1" /><span className="orb orb-2" /><span className="orb orb-3" />
        <div className="grid-mesh" />
      </div>
      <header className="glass-header">
        <button className="home-logo" type="button" onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })} aria-label="返回首页顶部">
          <img src={`${import.meta.env.BASE_URL}atlas.svg`} alt="" className="home-logo-img" />
          <span className="home-logo-text">AtlasRAG</span>
        </button>
        <div className="header-actions">
          <button className="header-icon-button" type="button" aria-label="了解项目" onClick={() => document.getElementById('project-overview')?.scrollIntoView({ behavior: 'smooth' })}>
            <BookOpenText size={20} />
          </button>
          {props.user ? (
            <div className="home-user-menu" ref={menuRef}>
              <button ref={menuButtonRef} className="home-user-button" type="button" onClick={() => setMenuOpen((value) => !value)} aria-expanded={menuOpen} aria-haspopup="menu">
                <span className="home-avatar"><UserRound size={17} /></span>
                <span>{props.user.username}</span><ChevronDown size={15} />
              </button>
              {menuOpen ? (
                <div className="home-user-menu-panel" role="menu">
                  <button type="button" role="menuitem" onClick={() => { setSettingsOpen(true); setMenuOpen(false); }}><Settings2 size={16} />设置</button>
                  <button type="button" role="menuitem" onClick={props.onLogout}><LogOut size={16} />退出</button>
                </div>
              ) : null}
            </div>
          ) : <button className="header-login-button" type="button" onClick={props.onLogin}>登录</button>}
        </div>
      </header>
      <main className="hero-section" id="project-overview">
        <div className="hero-layout">
          <div className="hero-content reveal-up">
            <p className="hero-badge"><span className="badge-dot" />权威知识库 · 来源可追溯</p>
            <h1 className="home-title reveal-up delay-1">AtlasRAG</h1>
            <div className="subtitle-window" aria-live="polite">
              <p className="home-subtitle" key={subtitleIndex}>{subtitles[subtitleIndex]}</p>
            </div>
            <div className="hero-actions reveal-up delay-2">
              <button className="home-button primary" type="button" onClick={props.onStart}>
                <span>开始体验</span><ArrowRight size={18} />
              </button>
              <button className="home-button secondary" type="button" onClick={() => document.getElementById('project-overview')?.scrollIntoView({ behavior: 'smooth' })}>
                <BookOpenText size={18} /><span>了解项目</span>
              </button>
            </div>
          </div>
          <aside className="hero-visual reveal-up delay-1">
            <div className="visual-card">
              <div className="visual-glow" aria-hidden="true" />
              <svg className="graph-watermark" viewBox="0 0 240 200" fill="none" aria-hidden="true">
                <g stroke="currentColor" strokeWidth="2">
                  <line x1="120" y1="100" x2="48" y2="44" /><line x1="120" y1="100" x2="200" y2="56" />
                  <line x1="120" y1="100" x2="56" y2="156" /><line x1="120" y1="100" x2="180" y2="150" />
                  <line x1="48" y1="44" x2="200" y2="56" />
                </g>
                <g fill="currentColor">
                  <circle cx="120" cy="100" r="11" /><circle cx="48" cy="44" r="7" />
                  <circle cx="200" cy="56" r="8" /><circle cx="56" cy="156" r="6" /><circle cx="180" cy="150" r="9" />
                </g>
              </svg>
              <div className="flow-diagram">
                <div className="flow-row">
                  <div className="flow-node"><span className="flow-icon"><MessageCircleMore size={22} /></span><span className="flow-name">智能问答</span></div>
                  <FlowLink />
                  <div className="flow-node flow-node--hub"><span className="flow-icon flow-icon--hub"><span className="hub-ring" /><Workflow size={24} /></span><span className="flow-name">RAG 检索</span></div>
                  <FlowLink />
                  <div className="flow-node"><span className="flow-icon"><Library size={22} /></span><span className="flow-name">知识库·图谱</span></div>
                </div>
                <p className="flow-caption">智能问答发起检索 · 引擎融合文献与图谱 · 召回知识增强生成</p>
              </div>
              <div className="stat-row">
                <Stat icon={<BookOpenText size={15} />} value="12,800" label="文献 / 知识条目" />
                <Stat icon={<Network size={15} />} value="3,600" label="图谱节点" />
                <Stat icon={<History size={15} />} value="45,000+" label="历史问答" />
              </div>
            </div>
          </aside>
        </div>
      </main>
      <footer className="home-footer"><div className="footer-content"><p className="copyright">© 2026 AtlasRAG · 知识问答平台</p></div></footer>
      {settingsOpen && props.user ? (
        <div className="settings-drawer" role="dialog" aria-modal="true" aria-labelledby="home-settings-title">
          <button className="settings-backdrop" type="button" aria-label="关闭设置" onClick={() => setSettingsOpen(false)} />
          <div className="settings-panel">
            <div className="settings-header"><div><p className="settings-eyebrow">用户设置</p><h3 id="home-settings-title">账户设置</h3></div><button type="button" className="text-button" onClick={() => { setSettingsOpen(false); menuButtonRef.current?.focus(); }}>关闭</button></div>
            <div className="settings-content">
              <label>当前用户名<input value={props.user.username} onChange={(event) => props.onUserChange({ ...props.user!, username: event.target.value })} /></label>
              <label>登录角色<input value={roleLabels[props.user!.role]} readOnly /></label>
              <button className="login-button" type="button" onClick={props.onOpenChat}>进入问答页</button>
              {props.user.role === 'admin' ? <button className="login-button" type="button" onClick={props.onOpenAdmin}>进入管理后台</button> : null}
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}

function FlowLink() {
  return (
    <div className="flow-link" aria-hidden="true">
      <span className="flow-rail" />
      {[0, 1].map((index) => <span key={`f${index}`} className="flow-dot flow-dot--fwd" style={{ '--i': index } as React.CSSProperties} />)}
      {[0, 1].map((index) => <span key={`b${index}`} className="flow-dot flow-dot--back" style={{ '--i': index } as React.CSSProperties} />)}
    </div>
  );
}

function Stat({ icon, value, label }: { icon: React.ReactNode; value: string; label: string }) {
  return <div className="stat-item"><span className="stat-item-value">{icon}{value}</span><span className="stat-item-label">{label}</span></div>;
}

export default HomePage;
