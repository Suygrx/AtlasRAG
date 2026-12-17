import { useEffect, useState } from 'react';
import { Database, GitBranch, HelpCircle, Loader2, TextSearch, X } from 'lucide-react';
import {
  fetchChunkPresets,
  type ChunkParserConfig,
  type ChunkPreset,
  type IndexParams,
} from '../api';

type ChunkStrategy = 'structured' | 'parent_child' | 'context_retrieval' | 'qa_structure';

type IndexParamsConfigProps = {
  token: string;
  open: boolean;
  title: string;
  initialParams?: IndexParams | null;
  chunkStrategy: ChunkStrategy;
  chunkStrategyParams?: ChunkParserConfig | null;
  submitting?: boolean;
  hint?: string;
  error?: string;
  onCancel: () => void;
  onConfirm: (params: IndexParams) => void;
};

const PRESET_LABELS: Record<string, string> = {
  general: '通用文档',
  qa: '问答文档',
  book: '图书/报告',
  laws: '法规条文',
  semantic: '学术论文',
  separator: '结构化条目',
};

const PRESET_DESCRIPTIONS: Record<string, string> = {
  general: '适合普通资料，兼顾章节边界和正文完整性',
  qa: '适合 FAQ、访谈等按问答块阅读的资料',
  book: '适合专著、专业报告等依赖章节层级的资料',
  laws: '适合条款密集、需要保留条文上下文的资料',
  semantic: '适合论文等论证密集、需要较小召回粒度的资料',
  separator: '适合年鉴、目录、清单等条目边界明确的资料',
};

const STRATEGY_LABELS: Record<ChunkStrategy, string> = {
  structured: '结构化分块',
  parent_child: '父子分块',
  context_retrieval: '上下文检索',
  qa_structure: 'QA结构分块',
};

const STRATEGY_ICONS: Record<ChunkStrategy, typeof GitBranch> = {
  structured: GitBranch,
  parent_child: GitBranch,
  context_retrieval: TextSearch,
  qa_structure: HelpCircle,
};

const STRATEGY_DESCRIPTIONS: Record<ChunkStrategy, string> = {
  structured: '按 Markdown 标题、表格、图片、段落和句读边界生成平面 chunk。',
  parent_child: '子块按文档用途生成，命中后返回章节级父上下文。',
  context_retrieval: 'chunk 原文不变，LLM 背景说明会前置拼接后参与 Embedding 与 BM25。',
  qa_structure: '按问答标题或编号识别问题边界，规则不足时使用 LLM 判断边界；问题和答案保持在同一检索上下文。',
};

const FALLBACK_PURPOSE_PRESETS: ChunkPreset[] = [
  { preset_id: 'general', chunk_token_num: 512, overlapped_percent: 15 },
  { preset_id: 'qa', chunk_token_num: 256, overlapped_percent: 5 },
  { preset_id: 'book', chunk_token_num: 512, overlapped_percent: 15 },
  { preset_id: 'laws', chunk_token_num: 768, overlapped_percent: 12 },
  { preset_id: 'semantic', chunk_token_num: 384, overlapped_percent: 18 },
  { preset_id: 'separator', chunk_token_num: 640, overlapped_percent: 8 },
];

function presetLabel(preset: ChunkPreset): string {
  return PRESET_LABELS[preset.preset_id] || preset.display_name || preset.preset_id;
}

function displayDelimiter(value: string | undefined | null): string {
  if (!value) return '';
  return value
    .replace(/\\/g, '\\\\')
    .replace(/\n/g, '\\n')
    .replace(/\t/g, '\\t');
}

function parseDelimiter(value: string): string {
  return value
    .replace(/\\\\/g, '\u0000')
    .replace(/\\n/g, '\n')
    .replace(/\\t/g, '\t')
    .replace(/\u0000/g, '\\');
}

export default function IndexParamsConfig({
  token,
  open,
  title,
  initialParams,
  chunkStrategy,
  chunkStrategyParams,
  submitting = false,
  hint,
  error,
  onCancel,
  onConfirm,
}: IndexParamsConfigProps) {
  const [presets, setPresets] = useState<ChunkPreset[]>([]);
  const [presetsLoading, setPresetsLoading] = useState(false);
  const [selectedStrategy, setSelectedStrategy] = useState<ChunkStrategy>(
    () => initialParams?.chunk_strategy || chunkStrategy,
  );
  const initialPresetId = initialParams?.chunk_preset_id === 'parent_child'
    ? 'general'
    : (initialParams?.chunk_preset_id || 'general');
  const [presetId, setPresetId] = useState(initialPresetId);
  const initialPreset = FALLBACK_PURPOSE_PRESETS.find((preset) => preset.preset_id === initialPresetId);
  const [tokenNum, setTokenNum] = useState(() => {
    const value = initialParams?.chunk_parser_config?.chunk_token_num;
    if (value !== undefined && value !== null) return String(value);
    return initialPreset?.chunk_token_num === undefined || initialPreset?.chunk_token_num === null
      ? ''
      : String(initialPreset.chunk_token_num);
  });
  const [overlap, setOverlap] = useState(() => {
    const value = initialParams?.chunk_parser_config?.overlapped_percent;
    if (value !== undefined && value !== null) return String(value);
    return initialPreset?.overlapped_percent === undefined || initialPreset?.overlapped_percent === null
      ? ''
      : String(initialPreset.overlapped_percent);
  });
  const [delimiter, setDelimiter] = useState(() =>
    displayDelimiter(initialParams?.chunk_parser_config?.delimiter));
  const [parentContextMaxChars, setParentContextMaxChars] = useState(() => {
    const value = initialParams?.chunk_parser_config?.parent_context_max_chars
      ?? chunkStrategyParams?.parent_context_max_chars;
    return value === undefined || value === null ? '1600' : String(value);
  });
  const [parentContextHardMaxChars, setParentContextHardMaxChars] = useState(() => {
    const value = initialParams?.chunk_parser_config?.parent_context_hard_max_chars
      ?? chunkStrategyParams?.parent_context_hard_max_chars;
    return value === undefined || value === null ? '2200' : String(value);
  });
  const [retrievalContextMaxChars, setRetrievalContextMaxChars] = useState(() => {
    const value = initialParams?.chunk_parser_config?.retrieval_context_max_chars
      ?? chunkStrategyParams?.retrieval_context_max_chars;
    return value === undefined || value === null ? '240' : String(value);
  });
  const [retrievalContextHardMaxChars, setRetrievalContextHardMaxChars] = useState(() => {
    const value = initialParams?.chunk_parser_config?.retrieval_context_hard_max_chars
      ?? chunkStrategyParams?.retrieval_context_hard_max_chars;
    return value === undefined || value === null ? '400' : String(value);
  });
  const [strategyError, setStrategyError] = useState('');

  useEffect(() => {
    if (!open) return;
    let active = true;

    setPresetsLoading(true);
    void fetchChunkPresets(token)
      .then((list) => {
        if (!active) return;
        setPresets(list);
        const nextPresetId = presetId === 'parent_child'
          ? 'general'
          : (presetId && list.some((preset) => preset.preset_id === presetId)
            ? presetId
            : 'general');
        setPresetId(nextPresetId);
        const preset = list.find((item) => item.preset_id === nextPresetId) || FALLBACK_PURPOSE_PRESETS.find(
          (item) => item.preset_id === nextPresetId,
        );
        setTokenNum((current) => {
          if (current !== '') return current;
          return preset?.chunk_token_num === undefined || preset?.chunk_token_num === null
            ? ''
            : String(preset.chunk_token_num);
        });
        setOverlap((current) => {
          if (current !== '') return current;
          return preset?.overlapped_percent === undefined || preset?.overlapped_percent === null
            ? ''
            : String(preset.overlapped_percent);
        });
        setDelimiter((current) => current !== '' ? current : displayDelimiter(preset?.delimiter));
      })
      .catch(() => {
        if (!active) return;
        setPresets([]);
      })
      .finally(() => {
        if (active) setPresetsLoading(false);
      });
    return () => {
      active = false;
    };
  }, [open, token]);

  const purposePresets = presets.filter((preset) => preset.strategy !== 'parent_child');
  const visiblePurposes = purposePresets.length > 0 ? purposePresets : FALLBACK_PURPOSE_PRESETS;
  const selectedPreset = visiblePurposes.find((preset) => preset.preset_id === presetId) || null;

  const handlePurposeChange = (nextPresetId: string) => {
    setPresetId(nextPresetId);
    const preset = visiblePurposes.find((item) => item.preset_id === nextPresetId);
    setTokenNum(preset?.chunk_token_num === undefined || preset?.chunk_token_num === null
      ? ''
      : String(preset.chunk_token_num));
    setOverlap(preset?.overlapped_percent === undefined || preset?.overlapped_percent === null
      ? ''
      : String(preset.overlapped_percent));
    setDelimiter(displayDelimiter(preset?.delimiter));
  };

  if (!open) return null;

  const handleConfirm = () => {
    const payload: IndexParams = {};
    payload.chunk_strategy = selectedStrategy;
    if (selectedStrategy === 'qa_structure') {
      setStrategyError('');
      onConfirm(payload);
      return;
    }
    if (presetId) payload.chunk_preset_id = presetId;

    const parser: IndexParams['chunk_parser_config'] = {};
    if (tokenNum !== '') {
      const value = Number(tokenNum);
      if (Number.isFinite(value)) parser.chunk_token_num = Math.min(4096, Math.max(32, Math.round(value)));
    }
    if (overlap !== '') {
      const value = Number(overlap);
      if (Number.isFinite(value)) parser.overlapped_percent = Math.min(50, Math.max(0, Math.round(value)));
    }
    const parsedDelimiter = parseDelimiter(delimiter);
    if (parsedDelimiter) parser.delimiter = parsedDelimiter;
    const parsePositiveInt = (value: string) => {
      const parsed = Number(value);
      return Number.isFinite(parsed) && parsed > 0 ? Math.round(parsed) : null;
    };
    if (selectedStrategy === 'parent_child') {
      const target = parsePositiveInt(parentContextMaxChars);
      const hardLimit = parsePositiveInt(parentContextHardMaxChars);
      if (target === null || hardLimit === null || hardLimit <= target) {
        setStrategyError('父上下文硬上限必须大于目标长度');
        return;
      }
      parser.parent_context_max_chars = target;
      parser.parent_context_hard_max_chars = hardLimit;
    }
    if (selectedStrategy === 'context_retrieval') {
      const target = parsePositiveInt(retrievalContextMaxChars);
      const hardLimit = parsePositiveInt(retrievalContextHardMaxChars);
      if (target === null || hardLimit === null || hardLimit <= target) {
        setStrategyError('背景说明硬上限必须大于目标长度');
        return;
      }
      parser.retrieval_context_max_chars = target;
      parser.retrieval_context_hard_max_chars = hardLimit;
    }
    setStrategyError('');
    if (Object.keys(parser).length > 0) payload.chunk_parser_config = parser;

    onConfirm(payload);
  };

  return (
    <div
      className="kb-modal-backdrop"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !submitting) onCancel();
      }}
    >
      <div className="kb-modal kb-index-config-modal" role="dialog" aria-modal="true" aria-label={title}>
        <div className="kb-modal-header">
          <div>
            <span className="kb-modal-eyebrow">文档管理</span>
            <h3>{title}</h3>
          </div>
          <button className="kb-modal-close" type="button" aria-label="关闭" disabled={submitting} onClick={onCancel}>
            <X size={18} />
          </button>
        </div>

        <div className="kb-modal-body">
          <p className="kb-index-params-info">
            {selectedStrategy === 'qa_structure'
              ? '系统按问答结构自动识别边界；问题和答案会保持在同一检索上下文。'
              : '文档用途决定基础分块参数；本次入库可覆盖知识库默认分块策略。'}
          </p>

          {hint ? <div className="kb-index-params-hint">{hint}</div> : null}

          {error ? <div className="kb-field-error">{error}</div> : null}
          {strategyError ? <div className="kb-field-error">{strategyError}</div> : null}

          <div className="kb-field">
            <span>本次入库分块策略</span>
            <select
              value={selectedStrategy}
              disabled={submitting}
              aria-label="本次入库分块策略"
              onChange={(event) => {
                setSelectedStrategy(event.target.value as ChunkStrategy);
                setStrategyError('');
              }}
            >
              {(Object.keys(STRATEGY_LABELS) as ChunkStrategy[]).map((strategy) => (
                <option key={strategy} value={strategy}>
                  {STRATEGY_LABELS[strategy]}
                  {strategy === chunkStrategy ? '（知识库默认）' : ''}
                </option>
              ))}
            </select>
            <span className="kb-field-hint">{STRATEGY_DESCRIPTIONS[selectedStrategy]}</span>
          </div>

          <div className="kb-index-strategy-summary">
            {(() => {
              const Icon = STRATEGY_ICONS[selectedStrategy];
              return <Icon size={15} />;
            })()}
            <span>
              本次使用：<strong>{STRATEGY_LABELS[selectedStrategy]}</strong>
            </span>
            <small>{STRATEGY_DESCRIPTIONS[selectedStrategy]}</small>
          </div>

          {selectedStrategy === 'parent_child' ? (
            <div className="kb-index-params-row">
              <label className="kb-field">
                <span>父上下文目标长度（字符）</span>
                <input
                  type="number"
                  min={320}
                  max={8192}
                  value={parentContextMaxChars}
                  disabled={submitting}
                  aria-label="父上下文目标长度"
                  onChange={(event) => setParentContextMaxChars(event.target.value)}
                />
              </label>
              <label className="kb-field">
                <span>父上下文硬上限（字符）</span>
                <input
                  type="number"
                  min={480}
                  max={12288}
                  value={parentContextHardMaxChars}
                  disabled={submitting}
                  aria-label="父上下文硬上限"
                  onChange={(event) => setParentContextHardMaxChars(event.target.value)}
                />
              </label>
            </div>
          ) : null}

          {selectedStrategy === 'context_retrieval' ? (
            <div className="kb-index-params-row">
              <label className="kb-field">
                <span>背景说明目标长度（字符）</span>
                <input
                  type="number"
                  min={80}
                  max={2048}
                  value={retrievalContextMaxChars}
                  disabled={submitting}
                  aria-label="背景说明目标长度"
                  onChange={(event) => setRetrievalContextMaxChars(event.target.value)}
                />
              </label>
              <label className="kb-field">
                <span>背景说明硬上限（字符）</span>
                <input
                  type="number"
                  min={120}
                  max={4096}
                  value={retrievalContextHardMaxChars}
                  disabled={submitting}
                  aria-label="背景说明硬上限"
                  onChange={(event) => setRetrievalContextHardMaxChars(event.target.value)}
                />
              </label>
            </div>
          ) : null}

          {selectedStrategy !== 'qa_structure' ? (
          <>
          <div className="kb-field">
            <span>
              文档用途
            </span>
            <select
              value={presetId}
              disabled={presetsLoading || submitting}
              aria-label="文档用途"
              onChange={(event) => handlePurposeChange(event.target.value)}
            >
            {visiblePurposes.map((preset) => (
                <option
                  key={preset.preset_id}
                  value={preset.preset_id}
                  title={preset.description || PRESET_DESCRIPTIONS[preset.preset_id]}
                >
                  {presetLabel(preset)}
                </option>
              ))}
            </select>
            <span className="kb-field-hint">
              {presetsLoading
                ? '正在加载文档用途...'
                : (selectedPreset?.description || PRESET_DESCRIPTIONS[presetId] || '选择用途后，下方参数会切换为对应默认值。')}
            </span>
          </div>

          <div className="kb-index-params-row">
            <label className="kb-field">
              <span>
                Token 上限
                <span className="kb-param-info" tabIndex={0} role="note" aria-label="Token 上限说明">
                  ⓘ
                  <span className="kb-param-tooltip">该用途下常规子块的目标 token 上限。</span>
                </span>
              </span>
              <input
                type="number"
                min={32}
                max={4096}
                placeholder="按用途默认"
                value={tokenNum}
                disabled={submitting}
                aria-label="Token 上限"
                onChange={(event) => setTokenNum(event.target.value)}
              />
            </label>

            <label className="kb-field">
              <span>
                重叠比例 (%)
                <span className="kb-param-info" tabIndex={0} role="note" aria-label="重叠比例说明">
                  ⓘ
                  <span className="kb-param-tooltip">相邻子块保留的重叠比例，用于跨块语境召回。</span>
                </span>
              </span>
              <input
                type="number"
                min={0}
                max={50}
                placeholder="按用途默认"
                value={overlap}
                disabled={submitting}
                aria-label="重叠比例"
                onChange={(event) => setOverlap(event.target.value)}
              />
            </label>

            <label className="kb-field">
              <span>
                自定义分隔符
                <span className="kb-param-info" tabIndex={0} role="note" aria-label="自定义分隔符说明">
                  ⓘ
                  <span className="kb-param-tooltip">
                    支持 \n、\t 转义；留空时优先使用标题、段落、表格等结构边界。
                  </span>
                </span>
              </span>
              <input
                type="text"
                maxLength={64}
                placeholder={presetId === 'qa' || presetId === 'separator' ? '\\n\\n' : '留空使用结构边界'}
                value={delimiter}
                disabled={submitting}
                aria-label="自定义分隔符"
                onChange={(event) => setDelimiter(event.target.value)}
              />
            </label>
          </div>
          </>
          ) : null}
        </div>

        <div className="kb-modal-footer">
          <button type="button" disabled={submitting} onClick={onCancel}>
            取消
          </button>
          <button className="kb-primary-button" type="button" disabled={submitting} onClick={handleConfirm}>
            <Database size={15} />
            {submitting ? <Loader2 className="kb-spin" size={15} /> : null}
            {submitting ? '提交中...' : '确定入库'}
          </button>
        </div>
      </div>
    </div>
  );
}
