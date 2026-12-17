import { useCallback, useEffect, useState } from 'react';
import {
  BarChart3, Cpu, GitBranch, LibraryBig, ListChecks, LogOut, MessageCircleMore, MessageSquareText, PanelLeftClose, PanelLeftOpen, Sparkles, Users,
} from 'lucide-react';
import type { UserSession } from '../types';
import { roleLabels } from '../types';
import KnowledgeBasePanel from './KnowledgeBasePanel';
import ModelManagementPanel from '../components/ModelManagementPanel';
import ChatManagementPanel from '../components/ChatManagementPanel';
import TaskManagementPanel from '../components/TaskManagementPanel';
import DataOverviewPanel from '../components/DataOverviewPanel';
import UserManagementPanel from '../components/UserManagementPanel';
import SkillManagementPanel from '../components/SkillManagementPanel';
import VisualizationGraphPanel from '../components/VisualizationGraphPanel';

type AdminPageProps = {
  user: UserSession;
  onLogout: () => void;
  onOpenChat: () => void;
};

type NavItem = {
  id: 'overview' | 'knowledge' | 'visualization' | 'users' | 'tasks' | 'models' | 'chat-control' | 'skills';
  label: string;
  icon: typeof LibraryBig;
};

const noopKbDetailChange = () => undefined;

function AdminPage({ user, onLogout, onOpenChat }: AdminPageProps) {
  const [collapsed, setCollapsed] = useState(false);
  const [activeId, setActiveId] = useState<NavItem['id']>(() => {

    const fromUrl = new URLSearchParams(window.location.search).get('tab');
    const allowed: NavItem['id'][] = ['overview', 'knowledge', 'visualization', 'users', 'tasks', 'models', 'chat-control', 'skills'];
    if (fromUrl && allowed.includes(fromUrl as NavItem['id'])) return fromUrl as NavItem['id'];
    return user.role === 'superadmin' ? 'overview' : 'knowledge';
  });


  const setActiveIdWithUrl = useCallback((next: NavItem['id']) => {
    setActiveId(next);
    const search = new URLSearchParams(window.location.search);
    search.set('tab', next);
    const newSearch = search.toString();
    const newUrl = `${window.location.pathname}${newSearch ? `?${newSearch}` : ''}${window.location.hash}`;
    window.history.pushState({}, '', newUrl);
  }, []);

  useEffect(() => {
    const syncFromUrl = () => {
      const fromUrl = new URLSearchParams(window.location.search).get('tab');
      const allowed: NavItem['id'][] = ['overview', 'knowledge', 'visualization', 'users', 'tasks', 'models', 'chat-control', 'skills'];
      if (fromUrl && allowed.includes(fromUrl as NavItem['id'])) {
        setActiveId(fromUrl as NavItem['id']);
      } else {
        setActiveId(user.role === 'superadmin' ? 'overview' : 'knowledge');
      }
    };
    window.addEventListener('popstate', syncFromUrl);
    return () => window.removeEventListener('popstate', syncFromUrl);
  }, [user.role]);

  const isSuperAdmin = user.role === 'superadmin';
  const navs: NavItem[] = [
    { id: 'knowledge', label: '知识库管理', icon: LibraryBig },
    { id: 'visualization', label: '可视化图谱', icon: GitBranch },
  ];
  if (isSuperAdmin) {
    navs.unshift({ id: 'overview', label: '数据总览', icon: BarChart3 });
    navs.push({ id: 'users', label: '用户管理', icon: Users });
    navs.push({ id: 'tasks', label: '任务管理', icon: ListChecks });
    navs.push({ id: 'models', label: '模型管理', icon: Cpu });
    navs.push({ id: 'chat-control', label: '对话管理', icon: MessageSquareText });
    navs.push({ id: 'skills', label: 'Skill 管理', icon: Sparkles });
  }

  const active = navs.find((item) => item.id === activeId) ?? navs[0];

  return (
    <div className={collapsed ? 'admin-shell admin-shell-collapsed' : 'admin-shell'}>
      <aside className="admin-sidebar">
        <div className="admin-brand">
          <img className="admin-brand-logo" src={`${import.meta.env.BASE_URL}atlas.svg`} alt="AtlasRAG logo" />
          <div className="admin-brand-copy"><strong>AtlasRAG</strong><span>管理后台</span></div>
          <button className="admin-sidebar-toggle" type="button" aria-label={collapsed ? '展开侧边栏' : '折叠侧边栏'} onClick={() => setCollapsed((value) => !value)}>
            {collapsed ? <PanelLeftOpen size={18} /> : <PanelLeftClose size={18} />}
          </button>
        </div>
        <nav className="admin-nav">
          {/* 对话入口复用前台会话页，管理后台只保留知识库工作台。 */}
          <button type="button" className="admin-nav-item" title={collapsed ? '对话' : undefined} onClick={onOpenChat}>
            <MessageCircleMore size={18} /><span>对话</span>
          </button>
          {navs.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                type="button"
                className={`admin-nav-item${active.id === item.id ? ' active' : ''}`}
                title={collapsed ? item.label : undefined}
                onClick={() => setActiveIdWithUrl(item.id)}
              >
                <Icon size={18} /><span>{item.label}</span>
              </button>
            );
          })}
        </nav>
        <div className="admin-sidebar-spacer" />
        <div className="admin-user">
          <span className="admin-user-avatar">{(user.username || '管').slice(0, 1)}</span>
          <div className="admin-user-copy"><strong>{user.username}</strong><span>{roleLabels[user.role]}</span></div>
          <button className="admin-user-logout" type="button" aria-label="退出登录" title="退出登录" onClick={onLogout}><LogOut size={16} /></button>
        </div>
      </aside>
      <main className="admin-main">
        <section className="admin-content">
          {active.id === 'overview' && isSuperAdmin ? (
            <DataOverviewPanel token={user.token ?? ''} />
          ) : active.id === 'users' && isSuperAdmin ? (
            <UserManagementPanel token={user.token ?? ''} currentUserId={user.userId} />
          ) : active.id === 'tasks' && isSuperAdmin ? (
            <TaskManagementPanel token={user.token ?? ''} />
          ) : active.id === 'models' && isSuperAdmin ? (
            <ModelManagementPanel token={user.token ?? ''} />
          ) : active.id === 'chat-control' && isSuperAdmin ? (
            <ChatManagementPanel token={user.token ?? ''} />
          ) : active.id === 'skills' && isSuperAdmin ? (
            <SkillManagementPanel token={user.token ?? ''} />
          ) : active.id === 'visualization' ? (
            <VisualizationGraphPanel token={user.token ?? ''} />
          ) : (
            <KnowledgeBasePanel user={user} onDetailChange={noopKbDetailChange} />
          )}
        </section>
      </main>
    </div>
  );
}

export default AdminPage;
