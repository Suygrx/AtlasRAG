import { useCallback, useEffect, useState } from 'react';
import { BarChart3, MessageCircleMore, RefreshCw, TriangleAlert, UserPlus, Users } from 'lucide-react';
import { fetchPlatformOverview, type PlatformOverview } from '../api';

type DataOverviewPanelProps = {
  token: string;
};

function DataOverviewPanel({ token }: DataOverviewPanelProps) {
  const [overview, setOverview] = useState<PlatformOverview | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const load = useCallback(async (showLoading = false) => {
    if (showLoading) setLoading(true);
    setError('');
    try {
      setOverview(await fetchPlatformOverview(token));
    } catch (err) {
      setError(err instanceof Error ? err.message : '数据总览加载失败');
    } finally {
      if (showLoading) setLoading(false);
    }
  }, [token]);

  useEffect(() => {
    void load(true);
  }, [load]);

  useEffect(() => {
    const timer = window.setInterval(() => {
      void load().catch(() => undefined);
    }, 30000);
    return () => window.clearInterval(timer);
  }, [load]);

  const cards = [
    { label: '注册用户', value: overview?.total_registered_users ?? 0, Icon: Users },
    { label: '今日访问人次', value: overview?.today_visits ?? 0, Icon: BarChart3 },
    { label: '今日注册用户', value: overview?.today_registered_users ?? 0, Icon: UserPlus },
    { label: '今日对话次数', value: overview?.today_chat_count ?? 0, Icon: MessageCircleMore },
  ];

  return (
    <section className="task-panel">
      <header className="task-panel-header">
        <div className="task-panel-title">
          <span className="task-panel-icon"><BarChart3 size={20} /></span>
          <div>
            <h2>数据总览</h2>
            <p>{overview ? `统计日期 ${overview.date}（${overview.timezone}）` : '平台注册、访问与对话数据'}</p>
          </div>
        </div>
        <div className="task-panel-actions">
          <button type="button" className="task-refresh-button" onClick={() => void load(true)} disabled={loading}>
            <RefreshCw size={15} className={loading ? 'spin' : ''} />
            {loading ? '加载中...' : '刷新'}
          </button>
        </div>
      </header>

      {error ? <div className="model-toast error"><TriangleAlert size={15} />{error}</div> : null}

      <div className="admin-dashboard-grid platform-overview-grid">
        {cards.map(({ label, value, Icon }) => (
          <article key={label} className="admin-stat-card platform-stat-card">
            <span className="platform-stat-icon"><Icon size={20} /></span>
            <strong>{value.toLocaleString()}</strong>
            <span>{label}</span>
          </article>
        ))}
      </div>
    </section>
  );
}

export default DataOverviewPanel;
