import { lazy, Suspense, useEffect, useState } from 'react';
import HomePage from './pages/HomePage';
import LoginPage from './pages/LoginPage';
import { AUTH_EXPIRED_EVENT, AUTH_REFRESHED_EVENT, clearAuthSession, clearProactiveRefresh, recordVisit, restoreSession, scheduleProactiveRefresh } from './api';
import type { UserSession } from './types';

type Page = 'home' | 'login' | 'chat' | 'admin' | 'graph';

const ChatPage = lazy(() => import('./pages/ChatPage'));
const AdminPage = lazy(() => import('./pages/AdminPage'));
const GraphExplorePage = lazy(() => import('./pages/GraphExplorePage'));

const APP_BASE = (import.meta.env.BASE_URL || '/').replace(/\/+$/, '') || '';

const stripBase = (path: string): string => {
  if (APP_BASE && (path === APP_BASE || path.startsWith(`${APP_BASE}/`))) {
    return path.slice(APP_BASE.length) || '/';
  }
  return path;
};

const getPageFromPath = (): Page => {
  const path = stripBase(window.location.pathname);
  if (path === '/login') return 'login';
  if (path === '/chat') return 'chat';
  if (path === '/admin') return 'admin';
  if (path === '/graph') return 'graph';
  return 'home';
};

const VISITOR_STORAGE_KEY = 'atlasrag-visitor-id';
const VISIT_SESSION_KEY = 'atlasrag-visit-session';

function RouteFallback() {
  return <div className="route-loading" role="status" aria-live="polite">页面加载中...</div>;
}

function getVisitorId(): string {
  let visitorId = window.localStorage.getItem(VISITOR_STORAGE_KEY);
  if (!visitorId) {

    const bytes = crypto.getRandomValues(new Uint8Array(16));
    visitorId = `vis_${Array.from(bytes, (byte) => byte.toString(16).padStart(2, '0')).join('')}`;
    window.localStorage.setItem(VISITOR_STORAGE_KEY, visitorId);
  }
  return visitorId;
}

function shouldRecordVisit(): boolean {
  const now = Date.now();
  const raw = window.sessionStorage.getItem(VISIT_SESSION_KEY);
  const lastTime = raw ? Number(raw) : Number.NaN;
  if (Number.isFinite(lastTime) && now - lastTime < 30 * 60 * 1000) return false;
  window.sessionStorage.setItem(VISIT_SESSION_KEY, String(now));
  return true;
}

function App() {
  const [page, setPage] = useState<Page>(getPageFromPath);
  const [user, setUser] = useState<UserSession | null>(null);

  useEffect(() => {
    const handlePopState = () => setPage(getPageFromPath());
    window.addEventListener('popstate', handlePopState);
    return () => window.removeEventListener('popstate', handlePopState);
  }, []);

  useEffect(() => {
    if (!shouldRecordVisit()) return;
    recordVisit(getVisitorId(), window.location.pathname).catch(() => undefined);
  }, []);

  useEffect(() => {
    const handleAuthExpired = () => {
      clearAuthSession();
      clearProactiveRefresh();
      setUser(null);
      navigate('login');
    };
    window.addEventListener(AUTH_EXPIRED_EVENT, handleAuthExpired);
    return () => window.removeEventListener(AUTH_EXPIRED_EVENT, handleAuthExpired);
  }, []);

  useEffect(() => {
    const handleAuthRefreshed = () => {
      const session = restoreSession();
      if (!session) return;
      setUser((prev) => {
        if (!prev) return session;
        return {
          ...prev,
          token: session.token,
          refreshToken: session.refreshToken,
          expiresAt: session.expiresAt,
        };
      });
    };
    window.addEventListener(AUTH_REFRESHED_EVENT, handleAuthRefreshed);
    return () => window.removeEventListener(AUTH_REFRESHED_EVENT, handleAuthRefreshed);
  }, []);

  useEffect(() => {
    const restored = restoreSession();
    if (restored) {
      setUser(restored);
      scheduleProactiveRefresh();
    }
  }, []);


  useEffect(() => {
    if (typeof window.requestIdleCallback !== 'function') return;
    const handle = window.requestIdleCallback(() => {
      void import('./pages/ChatPage');
    });
    return () => window.cancelIdleCallback(handle);
  }, []);

  const navigate = (nextPage: Page, replace = false) => {
    const paths: Record<Page, string> = { home: '/', login: '/login', chat: '/chat', admin: '/admin', graph: '/graph' };
    const url = `${APP_BASE}${paths[nextPage]}`;
    if (replace) window.history.replaceState({}, '', url);
    else window.history.pushState({}, '', url);
    setPage(nextPage);
  };

  const startExperience = () => navigate(user ? 'chat' : 'login');
  const login = (session: UserSession) => {
    setUser(session);
    scheduleProactiveRefresh();

    navigate(session.role === 'admin' || session.role === 'superadmin' ? 'admin' : 'chat', true);
  };
  const logout = () => {
    clearAuthSession();
    clearProactiveRefresh();
    setUser(null);
    navigate('home');
  };

  if (page === 'login' || ((page === 'chat' || page === 'graph') && !user)) {
    return <LoginPage onLogin={login} onBack={() => navigate('home')} />;
  }

  if (page === 'chat' && user) {
    return (
      <Suspense fallback={<RouteFallback />}>
        <ChatPage user={user} onUserChange={setUser} onLogout={logout} onOpenAdmin={() => navigate('admin')} onOpenGraph={() => navigate('graph')} />
      </Suspense>
    );
  }

  if (page === 'graph' && user) {
    return (
      <Suspense fallback={<RouteFallback />}>
        <GraphExplorePage user={user} onBack={() => {

          if (window.history.length > 1) window.history.back();
          else navigate('chat');
        }} onLogout={logout} />
      </Suspense>
    );
  }

  if (page === 'admin' && (user?.role === 'admin' || user?.role === 'superadmin')) {
    return (
      <Suspense fallback={<RouteFallback />}>
        <AdminPage user={user} onLogout={logout} onOpenChat={() => navigate('chat')} />
      </Suspense>
    );
  }

  return (
    <HomePage
      user={user}
      onStart={startExperience}
      onLogin={() => navigate('login')}
      onOpenChat={() => navigate('chat')}
      onOpenAdmin={() => navigate('admin')}
      onUserChange={setUser}
      onLogout={logout}
    />
  );
}

export default App;
