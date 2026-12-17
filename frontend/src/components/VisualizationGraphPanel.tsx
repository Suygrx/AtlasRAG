import { useCallback, useEffect, useMemo, useState } from 'react';
import { ArrowDown, ArrowUp, Check, GitBranch, Loader2, RefreshCw, Save, TriangleAlert, X } from 'lucide-react';
import {
  fetchKnowledgeBases,
  fetchVisualizationGraphConfig,
  updateVisualizationGraphConfig,
} from '../api';
import type { KnowledgeBase, VisualizationGraphRole } from '../types';

type VisualizationGraphPanelProps = {
  token: string;
};

const ROLE_LABELS: { role: VisualizationGraphRole; label: string; desc: string }[] = [
  { role: 'visitor', label: '游客', desc: '游客端图谱探索页默认展示的知识库，按顺序展示。' },
  { role: 'docent', label: '讲解员', desc: '讲解员端图谱探索页默认展示的知识库，按顺序展示。' },
  { role: 'researcher', label: '研究人员', desc: '研究人员端图谱探索页默认展示的知识库，按顺序展示。' },
];

function moveItem<T>(list: T[], index: number, delta: number): T[] {
  const target = index + delta;
  if (target < 0 || target >= list.length) return list;
  const next = [...list];
  const [item] = next.splice(index, 1);
  next.splice(target, 0, item);
  return next;
}

function VisualizationGraphPanel({ token }: VisualizationGraphPanelProps) {
  const [knowledgeBases, setKnowledgeBases] = useState<KnowledgeBase[]>([]);
  const [config, setConfig] = useState<Record<string, string[]>>({});
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [success, setSuccess] = useState('');
  const [savingRole, setSavingRole] = useState<VisualizationGraphRole | null>(null);

  const load = useCallback(async (showLoading = false) => {
    if (showLoading) setLoading(true);
    setError('');
    setSuccess('');
    try {
      const [kbPayload, configPayload] = await Promise.all([
        fetchKnowledgeBases(token),
        fetchVisualizationGraphConfig(token),
      ]);
      const kbList = kbPayload ?? [];
      setKnowledgeBases(kbList);
      const next: Record<string, string[]> = {};
      for (const role of ROLE_LABELS) {
        const items = configPayload.configs?.[role.role] ?? [];
        next[role.role] = items
          .filter((item) => item.enabled)
          .sort((a, b) => a.sort_order - b.sort_order)
          .map((item) => item.kb_id);
      }
      setConfig(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : '可视化图谱配置加载失败');
    } finally {
      if (showLoading) setLoading(false);
    }
  }, [token]);

  useEffect(() => {
    void load(true);
  }, [load]);

  const selectedIdsByRole = useMemo(() => {
    const selected = new Set<string>();
    Object.values(config).forEach((ids) => ids.forEach((id) => selected.add(id)));
    return selected;
  }, [config]);

  const toggleKb = (role: VisualizationGraphRole, kbId: string) => {
    setConfig((current) => {
      const list = current[role] ?? [];
      const next = list.includes(kbId)
        ? list.filter((id) => id !== kbId)
        : [...list, kbId];
      return { ...current, [role]: next };
    });
    setSuccess('');
  };

  const reorder = (role: VisualizationGraphRole, index: number, delta: number) => {
    setConfig((current) => ({ ...current, [role]: moveItem(current[role] ?? [], index, delta) }));
    setSuccess('');
  };

  const save = async (role: VisualizationGraphRole) => {
    setSavingRole(role);
    setError('');
    setSuccess('');
    try {
      const kbIds = config[role] ?? [];
      const payload = await updateVisualizationGraphConfig(token, role, kbIds);
      const items = payload.configs?.[role] ?? [];
      setConfig((current) => ({
        ...current,
        [role]: items
          .filter((item) => item.enabled)
          .sort((a, b) => a.sort_order - b.sort_order)
          .map((item) => item.kb_id),
      }));
      setSuccess(`${ROLE_LABELS.find((r) => r.role === role)?.label ?? role} 的可视化图谱配置已保存`);
    } catch (err) {
      setError(err instanceof Error ? err.message : '保存可视化图谱配置失败');
    } finally {
      setSavingRole(null);
    }
  };

  return (
    <section className="task-panel viz-graph-panel">
      <header className="task-panel-header">
        <div className="task-panel-title">
          <span className="task-panel-icon"><GitBranch size={20} /></span>
          <div>
            <h2>可视化图谱管理</h2>
            <p>为游客、讲解员、研究人员配置知识图谱探索页展示的知识库，多个库按顺序切换。</p>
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
      {success ? <div className="model-toast success"><Check size={15} />{success}</div> : null}

      {loading ? (
        <div className="viz-graph-loading"><Loader2 className="spin" size={18} /> 正在加载配置...</div>
      ) : (
        <div className="viz-graph-roles">
          {ROLE_LABELS.map(({ role, label, desc }) => {
            const selected = config[role] ?? [];
            const selectableKbs = knowledgeBases.filter((kb) => !selected.includes(kb.kb_id));
            return (
              <div key={role} className="viz-graph-role">
                <div className="viz-graph-role-head">
                  <div>
                    <strong>{label}</strong>
                    <span>{desc}</span>
                  </div>
                  <button
                    type="button"
                    className="viz-graph-save"
                    onClick={() => void save(role)}
                    disabled={savingRole === role}
                  >
                    {savingRole === role ? <Loader2 className="spin" size={15} /> : <Save size={15} />}
                    {savingRole === role ? '保存中...' : '保存'}
                  </button>
                </div>
                <div className="viz-graph-content">
                  <div className="viz-graph-selected">
                    <span className="viz-graph-hint">已选知识库（按顺序展示）</span>
                    {selected.length === 0 ? (
                      <div className="viz-graph-empty">未配置，该角色默认回退到「有可见图谱数据的知识库」。</div>
                    ) : (
                      selected.map((kbId, index) => {
                        const kb = knowledgeBases.find((item) => item.kb_id === kbId);
                        return (
                          <div key={kbId} className="viz-graph-item">
                            <span className="viz-graph-order">{index + 1}</span>
                            <span className="viz-graph-item-name">{kb?.name ?? kbId}</span>
                            <div className="viz-graph-item-actions">
                              <button type="button" aria-label="上移" onClick={() => reorder(role, index, -1)} disabled={index === 0}>
                                <ArrowUp size={15} />
                              </button>
                              <button type="button" aria-label="下移" onClick={() => reorder(role, index, 1)} disabled={index === selected.length - 1}>
                                <ArrowDown size={15} />
                              </button>
                              <button type="button" aria-label="移除" onClick={() => toggleKb(role, kbId)}>
                                <X size={15} />
                              </button>
                            </div>
                          </div>
                        );
                      })
                    )}
                  </div>
                  <div className="viz-graph-selectable">
                    <span className="viz-graph-hint">可选知识库</span>
                    {selectableKbs.length === 0 ? (
                      <div className="viz-graph-empty">所有知识库均已配置。</div>
                    ) : (
                      selectableKbs.map((kb) => {
                        const alreadyOtherRole = selectedIdsByRole.has(kb.kb_id) && !selected.includes(kb.kb_id);
                        return (
                          <label key={kb.kb_id} className="viz-graph-check">
                            <input
                              type="checkbox"
                              checked={selected.includes(kb.kb_id)}
                              onChange={() => toggleKb(role, kb.kb_id)}
                            />
                            <span>{kb.name}</span>
                            {alreadyOtherRole ? <em>（其他角色已选）</em> : null}
                          </label>
                        );
                      })
                    )}
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}

export default VisualizationGraphPanel;
