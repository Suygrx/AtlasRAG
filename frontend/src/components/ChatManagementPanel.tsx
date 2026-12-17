import { useCallback, useEffect, useState } from 'react';
import { MessageSquareText, RefreshCw, Save, TriangleAlert } from 'lucide-react';
import {
  fetchChatModelConfig,
  updateChatModelConfig,
  type ChatModelConfig,
  type ChatModelOption,
  type ModuleModelKey,
} from '../api';

type ChatManagementPanelProps = {
  token: string;
};

const MODULE_ORDER: ModuleModelKey[] = [
  'intent_gate',
  'classifier',
  'query_rewrite',
  'context_resolve',
  'quality_gate',
  'light_gate',
  'autonomous',
  'planner',
  'final_answer',
  'reflection',
  'memory',
  'history_requirements',
];

const MODULE_HINTS: Record<ModuleModelKey, string> = {
  intent_gate: '判定问题是否需要检索语料，并拆分混合题（未配置时跟随部署默认）',
  classifier: '识别问题类型并制定检索计划（未配置时跟随部署默认）',
  query_rewrite: '把口语化/指代化检索词改写为利于召回的表达，并复核改写保真（未配置时跟随部署默认）',
  context_resolve: '把追问中的指代/省略补全为可独立理解的问题（未配置时跟随部署默认）',
  quality_gate: '链式多跳取证中判定当前检索组证据是否充分（未配置时跟随部署默认）',
  light_gate: '简单型问题的首跳相关性判定，决定直接作答还是升级多跳（未配置时跟随部署默认）',
  autonomous: '元对话分支中自主决定调用工具或直接回答（未配置时跟随部署默认）',
  planner: '聚合/综合研究工作流的计划制定与证据结构化抽取（未配置时跟随部署默认）',
  final_answer: '综合证据生成最终回答，含聚合型子答案（未配置时跟随部署默认）',
  reflection: '对答案草稿进行评审与定向修订，仅研究模式触发（未配置时跟随部署默认）',
  memory: '长期记忆偏好抽取与会话摘要蒸馏（未配置时跟随部署默认）',
  history_requirements: '抽取历史中的"用户要求"并注入上下文（未配置时用部署专属模型）',
};

function ChatManagementPanel({ token }: ChatManagementPanelProps) {
  const [config, setConfig] = useState<ChatModelConfig | null>(null);
  const [moduleSelections, setModuleSelections] = useState<Partial<Record<ModuleModelKey, string | null>>>({});
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const [success, setSuccess] = useState('');

  const apply = useCallback((payload: ChatModelConfig) => {
    setConfig(payload);
    setModuleSelections(payload.module_models ?? {});
  }, []);

  const load = useCallback(async () => {
    setError('');
    try {
      apply(await fetchChatModelConfig(token));
    } catch (err) {
      setError(err instanceof Error ? err.message : '模块模型配置加载失败');
    }
    setLoading(false);
  }, [token, apply]);

  useEffect(() => {
    void load();
  }, [load]);

  const save = async () => {
    if (saving || !config) return;
    setSaving(true);
    setError('');
    setSuccess('');
    try {

      const changedModules: Partial<Record<ModuleModelKey, string | null>> = {};
      for (const module of MODULE_ORDER) {
        const before = config.module_models?.[module] ?? null;
        const after = moduleSelections[module] ?? null;
        if (before !== after) changedModules[module] = after;
      }
      const payload = await updateChatModelConfig(token, changedModules);
      apply(payload);
      setSuccess(
        Object.keys(changedModules).length > 0
          ? '模块模型配置已更新，下一次对话生效。'
          : '配置未变化。',
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : '保存失败');
    } finally {
      setSaving(false);
    }
  };

  const dirty = config !== null
    && MODULE_ORDER.some((module) => (config.module_models?.[module] ?? null) !== (moduleSelections[module] ?? null));

  const renderModuleSelector = (module: ModuleModelKey) => {
    const label = config?.module_labels?.[module] ?? module;
    const value = moduleSelections[module] ?? null;
    const options = config?.module_options ?? [];
    return (
      <div className="module-model-row" key={module}>
        <div className="module-model-info">
          <strong>{label}</strong>
          <span>{MODULE_HINTS[module]}</span>
        </div>
        <select
          className="module-model-select"
          value={value ?? ''}
          onChange={(event) => {
            const next = event.target.value;
            setModuleSelections((current) => ({ ...current, [module]: next === '' ? null : next }));
          }}
          disabled={loading}
          aria-label={label}
        >
          <option value="">跟随部署默认</option>
          {options.map((option) => (
            <option key={option.model_key} value={option.model_key}>
              {option.display_name}（{option.cloud ? '云端' : '本地'} · {option.spec}）
            </option>
          ))}
        </select>
      </div>
    );
  };

  return (
    <section className="model-panel">
      <header className="model-panel-header">
        <div className="model-panel-title">
          <span className="model-panel-icon"><MessageSquareText size={20} /></span>
          <div>
          <h2>对话管理</h2>
          <p>为检索、取证、合成、记忆等全部 LLM 模块单独指定模型（可选）。</p>
          </div>
        </div>
        <div className="model-panel-actions">
          <button type="button" className="model-refresh-button" onClick={() => void load()} disabled={loading}>
            <RefreshCw size={15} className={loading ? 'spin' : ''} />
            刷新
          </button>
          <button
            type="button"
            className="model-refresh-button chat-model-save"
            onClick={() => void save()}
            disabled={saving || loading || !dirty}
          >
            <Save size={15} />
            {saving ? '保存中...' : '保存切换'}
          </button>
        </div>
      </header>

      {success ? <div className="model-toast success">{success}</div> : null}
      {error ? <div className="model-toast error"><TriangleAlert size={15} />{error}</div> : null}

      <div className="module-model-section">
        <div className="module-model-section-title">按模块指定模型（可选）</div>
        <p className="module-model-section-hint">
          为各环节单独选择模型后，该环节不再使用部署默认分级；选择「跟随部署默认」恢复统一行为。
          模块可选范围为模型管理中全部启用的对话模型；每次对话请求只读取一次配置，保存后下一轮生效。
        </p>
        {MODULE_ORDER.map(renderModuleSelector)}
      </div>

      <p className="model-panel-footnote">
        未单独指定的模块按部署默认模型分级执行；模块专属配置优先于部署默认；未保存前切换不会生效。
      </p>
    </section>
  );
}

export default ChatManagementPanel;
