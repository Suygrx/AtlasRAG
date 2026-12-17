import { useCallback, useEffect, useState } from 'react';
import { Boxes, Power, RefreshCw, TriangleAlert } from 'lucide-react';
import {
  fetchManagedModels,
  setManagedModelEnabled,
  type ManagedModel,
} from '../api';

type ModelManagementPanelProps = {
  token: string;
};

type ModelTypeMeta = {
  key: ManagedModel['model_type'];
  label: string;
};

const MODEL_TYPE_ORDER: ModelTypeMeta[] = [
  { key: 'llm', label: '文本大模型' },
  { key: 'vlm', label: '视觉大模型' },
  { key: 'embedding', label: '向量模型' },
  { key: 'reranker', label: '重排模型' },
  { key: 'ocr', label: 'OCR 文档解析' },
];

const TYPE_CLASS: Record<ManagedModel['model_type'], string> = {
  llm: 'model-type-llm',
  vlm: 'model-type-vlm',
  embedding: 'model-type-embedding',
  reranker: 'model-type-reranker',
  ocr: 'model-type-ocr',
};

function ModelManagementPanel({ token }: ModelManagementPanelProps) {
  const [models, setModels] = useState<ManagedModel[]>([]);
  const [loading, setLoading] = useState(true);
  const [checking, setChecking] = useState(false);
  const [error, setError] = useState('');
  const [success, setSuccess] = useState('');
  const [updatingKey, setUpdatingKey] = useState<string | null>(null);

  const load = useCallback(async (showChecking = false) => {
    if (showChecking) setChecking(true);
    setError('');
    try {
      setModels(await fetchManagedModels(token));
    } catch (err) {
      setError(err instanceof Error ? err.message : '模型列表加载失败');
    }
    setLoading(false);
    setChecking(false);
  }, [token]);

  useEffect(() => {
    let cancelled = false;
    fetchManagedModels(token).then(
      (result) => {
        if (cancelled) return;
        setModels(result);
        setLoading(false);
      },
      (err) => {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : '模型列表加载失败');
        setLoading(false);
      },
    );
    return () => {
      cancelled = true;
    };
  }, [token]);

  const toggle = async (model: ManagedModel) => {
    if (updatingKey) return;
    setUpdatingKey(model.model_key);
    setError('');
    setSuccess('');
    try {
      const updated = await setManagedModelEnabled(token, model.model_key, !model.enabled);
      setModels((current) => current.map((item) => (item.model_key === updated.model_key ? { ...item, enabled: updated.enabled } : item)));
      setSuccess(`模型「${updated.display_name}」已${updated.enabled ? '启用' : '停用'}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : '操作失败');
    } finally {
      setUpdatingKey(null);
    }
  };

  const sorted = [...models].sort((a, b) => {
    const typeDiff = MODEL_TYPE_ORDER.findIndex((item) => item.key === a.model_type) - MODEL_TYPE_ORDER.findIndex((item) => item.key === b.model_type);
    if (typeDiff !== 0) return typeDiff;
    return a.display_name.localeCompare(b.display_name, 'zh-CN');
  });

  const enabledCount = models.filter((item) => item.enabled).length;
  const onlineCount = models.filter((item) => item.available).length;

  return (
    <section className="model-panel">
      <header className="model-panel-header">
        <div className="model-panel-title">
          <span className="model-panel-icon"><Boxes size={20} /></span>
          <div>
            <h2>模型管理</h2>
            <p>查看当前项目全部模型状态，停用后管理员选择模型时将不可选用。</p>
          </div>
        </div>
        <div className="model-panel-actions">
          <span className="model-summary">共 {models.length} 个模型 · 启用 {enabledCount} · 在线 {onlineCount}</span>
          <button type="button" className="model-refresh-button" onClick={() => void load(true)} disabled={checking || loading}>
            <RefreshCw size={15} className={checking ? 'spin' : ''} />
            {checking ? '检测中...' : '刷新状态'}
          </button>
        </div>
      </header>

      {success ? <div className="model-toast success">{success}</div> : null}
      {error ? <div className="model-toast error"><TriangleAlert size={15} />{error}</div> : null}

      <div className="admin-table-wrap model-table-wrap">
        <table className="admin-table model-table">
          <thead>
            <tr>
              <th>模型</th>
              <th>类型</th>
              <th>服务地址</th>
              <th>启用状态</th>
              <th>在线状态</th>
              <th>操作</th>
            </tr>
          </thead>
          <tbody>
            {loading && models.length === 0 ? (
              <tr><td colSpan={6} className="model-empty-cell">正在加载模型状态...</td></tr>
            ) : null}
            {!loading && models.length === 0 && !error ? (
              <tr><td colSpan={6} className="model-empty-cell">暂无模型数据</td></tr>
            ) : null}
            {sorted.map((model) => (
              <tr key={model.model_key} className={model.enabled ? '' : 'model-row-disabled'}>
                <td>
                  <div className="model-name-cell">
                    <span className={`model-type-badge ${TYPE_CLASS[model.model_type]}`}>{model.model_type_label}</span>
                    <div className="model-name-copy">
                      <strong>{model.display_name}</strong>
                      <span>{model.spec}</span>
                    </div>
                  </div>
                </td>
                <td><span className="model-type-text">{model.model_type_label}</span></td>
                <td><code className="model-base-url">{model.base_url}</code></td>
                <td>
                  <span className={`kb-status-pill ${model.enabled ? 'ok' : 'idle'}`}>
                    {model.enabled ? '已启用' : '已停用'}
                  </span>
                </td>
                <td>
                  {model.enabled ? (
                    <span className={`kb-status-pill ${model.available ? 'ok' : 'failed'}`}>
                      {model.available ? '可用' : '不可用'}
                    </span>
                  ) : (
                    <span className="kb-status-pill idle">已停用</span>
                  )}
                  {model.error && model.enabled ? <div className="kb-status-error" title={model.error}>{model.error}</div> : null}
                  {model.enabled ? null : <div className="kb-status-error">停用后管理员不可选用该模型</div>}
                </td>
                <td>
                  <button
                    type="button"
                    className={`model-toggle ${model.enabled ? 'on' : 'off'}`}
                    role="switch"
                    aria-checked={model.enabled}
                    aria-label={`${model.enabled ? '停用' : '启用'} ${model.display_name}`}
                    disabled={updatingKey === model.model_key}
                    onClick={() => void toggle(model)}
                  >
                    <span className="model-toggle-track"><span className="model-toggle-thumb" /></span>
                    <span className="model-toggle-label">{updatingKey === model.model_key ? '处理中...' : (model.enabled ? '停用' : '启用')}</span>
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="model-panel-footnote">
        <Power size={13} /> 停用模型后，管理员在创建/编辑知识库选择模型时将看到该模型为“不可用”状态。
      </p>
    </section>
  );
}

export default ModelManagementPanel;
