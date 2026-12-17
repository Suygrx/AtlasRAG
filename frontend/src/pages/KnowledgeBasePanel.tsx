import { Component, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import {
  ArrowLeft, BarChart3, Braces, ChevronDown, Database, FileText, FolderKanban, Globe, LibraryBig,
  MoreHorizontal, Network, Pencil, Plus, RefreshCw, Search, Trash2, UserRound, Users, X, GitBranch,
  ListTree, TextSearch, HelpCircle,
} from 'lucide-react';
import {
  createKnowledgeBase, deleteKnowledgeBase, fetchEmbeddingModels,
  fetchKnowledgeBase, fetchKnowledgeBases, fetchMindmap, fetchRegisteredUsers,
  generateMindmap, generateMindmapIncremental, initializeSystemKnowledgeBase,
  updateKnowledgeBase,
  type EmbeddingModel, type MindmapNode,
  type RegisteredUser,
} from '../api';
import {
  DocumentManager, EvaluationView, KnowledgeGraphView, RetrievalTester,
} from './KnowledgeBaseModules';
import type { KnowledgeBase, UserSession } from '../types';

type KnowledgeBasePanelProps = {
  user: UserSession;
  onDetailChange: (kbId: string | null) => void;
};

type TabKey = 'documents' | 'search' | 'graph' | 'mindmap' | 'evaluation';

class TabErrorBoundary extends Component<{ children: ReactNode }, { error: string | null }> {
  state: { error: string | null } = { error: null };

  static getDerivedStateFromError(error: unknown) {
    return { error: error instanceof Error ? error.message : String(error) };
  }

  render() {
    if (this.state.error) {
      return (
        <div className="kb-workspace-empty">
          <span>页面渲染出错</span>
          <p className="kb-workspace-hint">{this.state.error}</p>
          <button
            type="button"
            className="kb-graph-empty-action"
            onClick={() => this.setState({ error: null })}
          >
            重试
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}


type TabItem = {
  key: TabKey;
  label: string;
  icon: typeof FolderKanban;
  title: string;
  desc: string;
};

const KB_TYPE_LABEL = '文档知识库';

type ChunkStrategy = 'structured' | 'parent_child' | 'context_retrieval' | 'qa_structure';

const CHUNK_STRATEGIES: { value: ChunkStrategy; label: string; desc: string }[] = [
  {
    value: 'structured',
    label: '结构化分块',
    desc: '按标题、表格、图片、段落和句读边界生成平面 chunk；入库时再按文档用途调整参数。',
  },
  {
    value: 'parent_child',
    label: '父子分块',
    desc: '子块仍按文档用途生成，命中后返回章节级父上下文，适合上下文依赖强的知识库。',
  },
  {
    value: 'context_retrieval',
    label: '上下文检索',
    desc: 'chunk 原文保持不变，入库前用 LLM 为每个 chunk 生成背景说明，并拼接后参与 Embedding 与 BM25。',
  },
  {
    value: 'qa_structure',
    label: 'QA结构分块',
    desc: '按问答标题或编号识别问题边界，规则不足时使用 LLM 判断边界；问题和答案保持在同一检索上下文。',
  },
];

const CHUNK_STRATEGY_ICONS: Record<ChunkStrategy, typeof Braces> = {
  structured: Braces,
  parent_child: GitBranch,
  context_retrieval: TextSearch,
  qa_structure: HelpCircle,
};

/** 人群共享的固定人群（对应登录角色）。 */
const ROLE_OPTIONS = [
  { value: 'visitor', label: '游客' },
  { value: 'researcher', label: '研究人员' },
  { value: 'docent', label: '讲解人员' },
  { value: 'admin', label: '知识库管理员' },
];

type ShareLevel = 'global' | 'roles' | 'users';

const SHARE_LEVELS: { value: ShareLevel; label: string; desc: string; icon: typeof Globe }[] = [
  { value: 'global', label: '全局共享', desc: '所有用户都可以检索该知识库', icon: Globe },
  { value: 'roles', label: '人群共享', desc: '选中的固定人群可以检索该知识库', icon: Users },
  { value: 'users', label: '指定人', desc: '选中的用户可以检索该知识库', icon: UserRound },
];

function buildShareConfig(
  level: ShareLevel,
  roles: string[],
  users: string[],
): Record<string, unknown> {
  return {
    access_level: level,
    roles: level === 'roles' ? roles : [],
    user_ids: level === 'users' ? users : [],
  };
}

const tabs: TabItem[] = [
  { key: 'documents', label: '文档管理', icon: FolderKanban, title: '文档管理', desc: '上传、解析并管理知识库中的文献资料。' },
  { key: 'search', label: '检索测试', icon: Search, title: '检索测试', desc: '输入示例问题，测试知识库的检索召回效果。' },
  { key: 'graph', label: '知识图谱', icon: Network, title: '知识图谱', desc: '查看知识库实体关系图谱并启动图谱构建。' },
  { key: 'mindmap', label: '知识导图', icon: ListTree, title: '知识导图', desc: '按知识库文件生成层级导图，快速定位资料范围。' },
  { key: 'evaluation', label: 'RAG 评估', icon: BarChart3, title: 'RAG 评估', desc: '基于评估数据集运行检索评估并查看指标结果。' },
];

/** 按相对时间格式化创建时间：今天/昨天/几天前/几周前/几个月前/几年前。 */
function formatCreatedTime(createdAt?: string): string {
  if (!createdAt) return '';
  const created = new Date(createdAt);
  if (Number.isNaN(created.getTime())) return '';

  const now = new Date();
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const startOfCreated = new Date(created.getFullYear(), created.getMonth(), created.getDate()).getTime();
  const diffDays = Math.floor((startOfToday - startOfCreated) / 86_400_000);

  if (diffDays <= 0) return '今天创建';
  if (diffDays === 1) return '昨天创建';
  if (diffDays < 7) return `${diffDays} 天前创建`;
  if (diffDays < 30) return `${Math.floor(diffDays / 7)} 周前创建`;
  if (diffDays < 365) return `${Math.floor(diffDays / 30)} 个月前创建`;
  return `${Math.floor(diffDays / 365)} 年前创建`;
}




function filterMindmap(node: MindmapNode, query: string): MindmapNode | null {
  const normalizedQuery = query.trim().toLowerCase();
  const children = (node.children || [])
    .map((child) => filterMindmap(child, normalizedQuery))
    .filter((child): child is MindmapNode => child !== null);
  const selfMatched = node.name.toLowerCase().includes(normalizedQuery);
  if (!selfMatched && children.length === 0) return null;
  return { ...node, children };
}

function countMindmapNodes(node: MindmapNode): number {
  return 1 + (node.children || []).reduce((total, child) => total + countMindmapNodes(child), 0);
}

function countMindmapFiles(node: MindmapNode): number {
  return (node.file_id ? 1 : 0) + (node.children || []).reduce((total, child) => total + countMindmapFiles(child), 0);
}

type MindmapNodeViewProps = {
  node: MindmapNode;
  depth: number;
  path: string;
  collapsedPaths: Set<string>;
  onToggle: (path: string) => void;
};

function MindmapNodeView({ node, depth, path, collapsedPaths, onToggle }: MindmapNodeViewProps) {
  const children = node.children || [];
  const hasChildren = children.length > 0;
  const expanded = !collapsedPaths.has(path);

  return (
    <li
      className={depth === 0 ? 'kb-mindmap-branch root' : 'kb-mindmap-branch'}
      role="treeitem"
      aria-expanded={hasChildren ? expanded : undefined}
    >
      <div className={depth === 0 ? 'kb-mindmap-node root' : 'kb-mindmap-node'}>
        {hasChildren ? (
          <button
            type="button"
            className={expanded ? 'kb-mindmap-toggle open' : 'kb-mindmap-toggle'}
            aria-label={`${expanded ? '收起' : '展开'} ${node.name}`}
            onClick={() => onToggle(path)}
          >
            <ChevronDown size={14} />
          </button>
        ) : (
          <span className="kb-mindmap-leaf-dot" aria-hidden="true" />
        )}
        <div className="kb-mindmap-node-copy">
          <strong title={node.name}>{node.name}</strong>
          {node.file_id ? <span className="kb-mindmap-file"><FileText size={12} />资料</span> : null}
        </div>
      </div>
      {hasChildren && expanded ? (
        <ul className="kb-mindmap-children">
          {children.map((child, index) => (
            <MindmapNodeView
              key={`${child.name}-${index}`}
              node={child}
              depth={depth + 1}
              path={`${path}/${index}`}
              collapsedPaths={collapsedPaths}
              onToggle={onToggle}
            />
          ))}
        </ul>
      ) : null}
    </li>
  );
}

function KnowledgeMindmapView({ token, kbId }: { token: string; kbId: string }) {
  const [tree, setTree] = useState<MindmapNode | null>(null);
  const [fileCount, setFileCount] = useState(0);
  const [loading, setLoading] = useState(true);
  const [generating, setGenerating] = useState(false);
  const [error, setError] = useState('');
  const [query, setQuery] = useState('');
  const [collapsedPaths, setCollapsedPaths] = useState<Set<string>>(new Set());

  const loadMindmap = useCallback(async () => {
    if (!token || !kbId) return;
    setLoading(true);
    setError('');
    try {
      const payload = await fetchMindmap(token, kbId);
      setTree(payload.tree);
      setFileCount(payload.file_ids.length);
      setCollapsedPaths(new Set());
    } catch (err) {
      setError(err instanceof Error ? err.message : '加载知识导图失败');
    } finally {
      setLoading(false);
    }
  }, [kbId, token]);

  useEffect(() => {


    void loadMindmap();
  }, [loadMindmap]);

  const handleGenerate = async (incremental = false) => {
    if (!token || !kbId) return;
    setGenerating(true);
    setError('');
    try {
      const payload = incremental
        ? await generateMindmapIncremental(token, kbId)
        : await generateMindmap(token, kbId);
      setTree(payload.tree);
      setFileCount(payload.file_ids.length);
      setQuery('');
      setCollapsedPaths(new Set());
    } catch (err) {
      setError(err instanceof Error ? err.message : '生成知识导图失败');
    } finally {
      setGenerating(false);
    }
  };

  const filteredTree = useMemo(
    () => (tree && query.trim() ? filterMindmap(tree, query) : tree),
    [query, tree],
  );

  const togglePath = (path: string) => {
    setCollapsedPaths((current) => {
      const next = new Set(current);
      if (next.has(path)) next.delete(path);
      else next.add(path);
      return next;
    });
  };

  return (
    <section className="kb-mindmap" aria-label="知识导图">
      <div className="kb-mindmap-toolbar">
        <div className="kb-mindmap-search">
          <Search size={15} />
          <input
            value={query}
            onChange={(event) => {
              setQuery(event.target.value);
              setCollapsedPaths(new Set());
            }}
            placeholder="搜索导图节点..."
            aria-label="搜索导图节点"
          />
        </div>
        <div className="kb-mindmap-meta">
          {tree ? <span>节点 {countMindmapNodes(tree)}</span> : null}
          {tree ? <span>文件 {fileCount || countMindmapFiles(tree)}</span> : null}
        </div>
        <button
          className="kb-secondary-button"
          type="button"
          disabled={generating || loading}
          onClick={() => void handleGenerate(true)}
        >
          <RefreshCw size={15} /> {generating ? '更新中...' : '增量更新'}
        </button>
        <button
          className="kb-secondary-button"
          type="button"
          disabled={generating || loading}
          onClick={() => void handleGenerate()}
        >
          <ListTree size={15} /> 重新生成
        </button>
      </div>

      {loading ? (
        <div className="kb-mindmap-state">正在加载知识导图...</div>
      ) : (
        <>
          {error ? <div className="kb-modal-error">{error}</div> : null}
          {!error && filteredTree ? (
            <div className="kb-mindmap-canvas">
              <ul role="tree" aria-label="知识导图结构">
                <MindmapNodeView
                  node={filteredTree}
                  depth={0}
                  path="root"
                  collapsedPaths={collapsedPaths}
                  onToggle={togglePath}
                />
              </ul>
            </div>
          ) : null}
          {!error && !filteredTree ? (
            <div className="kb-mindmap-state">
              {query ? '未找到匹配的导图节点' : '暂无知识导图'}
            </div>
          ) : null}
        </>
      )}
    </section>
  );
}




type EmbeddingModelSelectProps = {
  models: EmbeddingModel[];
  value: string;
  loading: boolean;
  checking: boolean;
  onChange: (spec: string) => void;
  onOpen: () => void;
};

function EmbeddingModelSelect({ models, value, loading, checking, onChange, onOpen }: EmbeddingModelSelectProps) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const close = (event: MouseEvent) => {
      if (ref.current && !ref.current.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener('mousedown', close);
    return () => document.removeEventListener('mousedown', close);
  }, []);

  const selected = models.find((model) => model.spec === value) ?? null;
  const selectedAvailable = selected ? selected.available !== false : null;

  const toggle = () => {
    const next = !open;
    setOpen(next);
    if (next) onOpen();
  };

  return (
    <div className="kb-model-select" ref={ref}>
      <button
        type="button"
        className="kb-model-select-trigger"
        aria-haspopup="listbox"
        aria-expanded={open}
        onClick={toggle}
      >
        <span
          className={
            selected
              ? selectedAvailable
                ? 'kb-model-dot available'
                : 'kb-model-dot unavailable'
              : 'kb-model-dot idle'
          }
        />
        <span className="kb-model-select-value">
          {loading && models.length === 0
            ? '加载中...'
            : selected
              ? `${selected.display_name}（${selectedAvailable ? '可用' : '不可用'}）`
              : '请选择嵌入模型'}
        </span>
        <ChevronDown size={15} />
      </button>
      {open ? (
        <div className="kb-model-select-panel" role="listbox">
          {checking ? <div className="kb-model-checking">正在检测模型可用性...</div> : null}
          {models.map((model) => {
            const available = model.available !== false;
            return (
              <button
                key={model.spec}
                type="button"
                role="option"
                aria-selected={model.spec === value}
                className={available ? 'kb-model-option' : 'kb-model-option unavailable'}
                disabled={!available}
                onClick={() => {
                  onChange(model.spec);
                  setOpen(false);
                }}
              >
                <span className={available ? 'kb-model-dot available' : 'kb-model-dot unavailable'} />
                <span className="kb-model-option-name">{model.display_name}</span>
                <span className={available ? 'kb-model-state available' : 'kb-model-state unavailable'}>
                  {available ? '可用' : '不可用'}
                </span>
              </button>
            );
          })}
          {models.length === 0 && !checking ? (
            <div className="kb-model-checking">暂无可用的嵌入模型</div>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}




type KnowledgeBaseListViewProps = {
  token: string;
  onOpenDetail: (kbId: string) => void;
};

function KnowledgeBaseListView({ token, onOpenDetail }: KnowledgeBaseListViewProps) {
  const [databases, setDatabases] = useState<KnowledgeBase[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [success, setSuccess] = useState('');
  const [searchQuery, setSearchQuery] = useState('');
  const [createOpen, setCreateOpen] = useState(false);
  const [creating, setCreating] = useState(false);
  const [initializing, setInitializing] = useState(false);
  const [modalError, setModalError] = useState('');
  const [deleteTarget, setDeleteTarget] = useState<KnowledgeBase | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [editTarget, setEditTarget] = useState<KnowledgeBase | null>(null);
  const [editName, setEditName] = useState('');
  const [editDescription, setEditDescription] = useState('');
  const [editError, setEditError] = useState('');
  const [editing, setEditing] = useState(false);
  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [menuOpenId, setMenuOpenId] = useState('');
  const [optionsLoading, setOptionsLoading] = useState(false);
  const [embeddingModels, setEmbeddingModels] = useState<EmbeddingModel[]>([]);
  const [registeredUsers, setRegisteredUsers] = useState<RegisteredUser[]>([]);
  const [embeddingChecking, setEmbeddingChecking] = useState(false);
  const [embeddingModelSpec, setEmbeddingModelSpec] = useState('');
  const [chunkStrategy, setChunkStrategy] = useState<ChunkStrategy>('structured');
  const [parentContextMaxChars, setParentContextMaxChars] = useState('1600');
  const [parentContextHardMaxChars, setParentContextHardMaxChars] = useState('2200');
  const [retrievalContextMaxChars, setRetrievalContextMaxChars] = useState('240');
  const [retrievalContextHardMaxChars, setRetrievalContextHardMaxChars] = useState('400');
  const [shareLevel, setShareLevel] = useState<ShareLevel>('global');
  const [shareRoles, setShareRoles] = useState<string[]>([]);
  const [shareUsers, setShareUsers] = useState<string[]>([]);
  const menuRef = useRef<HTMLDivElement>(null);

  const refresh = useCallback(async () => {
    if (!token) return;
    setError('');
    try {
      setDatabases(await fetchKnowledgeBases(token));
    } catch (err) {
      setError(err instanceof Error ? err.message : '加载知识库失败');
    } finally {
      setLoading(false);
    }
  }, [token]);

  useEffect(() => {


    void refresh();
  }, [refresh]);

  useEffect(() => {
    const closeMenu = (event: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(event.target as Node)) setMenuOpenId('');
    };
    document.addEventListener('mousedown', closeMenu);
    return () => document.removeEventListener('mousedown', closeMenu);
  }, []);

  /** 打开创建弹窗时并行加载嵌入模型与用户列表。 */
  const loadCreateOptions = useCallback(async () => {
    if (!token) return;
    setOptionsLoading(true);
    try {
      const [models, users] = await Promise.all([
        fetchEmbeddingModels(token),
        fetchRegisteredUsers(token),
      ]);
      setEmbeddingModels(models);
      setRegisteredUsers(users);
      setEmbeddingModelSpec((current) => {
        if (current && models.some((model) => model.spec === current && model.available !== false)) {
          return current;
        }
        return models.find((model) => model.available !== false)?.spec || '';
      });
    } catch {

    } finally {
      setOptionsLoading(false);
    }
  }, [token]);

  /** 打开嵌入模型下拉时重新探测模型健康状态。 */
  const refreshEmbeddingHealth = useCallback(async () => {
    if (!token) return;
    setEmbeddingChecking(true);
    try {
      const models = await fetchEmbeddingModels(token);
      setEmbeddingModels(models);
      setEmbeddingModelSpec((current) => {
        if (current && models.some((model) => model.spec === current && model.available !== false)) {
          return current;
        }
        return models.find((model) => model.available !== false)?.spec || '';
      });
    } catch {

    } finally {
      setEmbeddingChecking(false);
    }
  }, [token]);

  const loadUsers = useCallback(async () => {
    if (!token) return;
    setOptionsLoading(true);
    try {
      setRegisteredUsers(await fetchRegisteredUsers(token));
    } catch {

    } finally {
      setOptionsLoading(false);
    }
  }, [token]);

  const filteredDatabases = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return databases;
    return databases.filter(
      (db) =>
        db.name.toLowerCase().includes(q) ||
        (db.description ?? '').toLowerCase().includes(q),
    );
  }, [databases, searchQuery]);

  /** 是否已存在系统知识库（常用知识库）：不存在时主操作从“新建”切换为“初始化”。 */
  const hasSystemKb = useMemo(() => databases.some((db) => db.is_system), [databases]);

  const selectedChunkStrategy = CHUNK_STRATEGIES.find((strategy) => strategy.value === chunkStrategy) ?? CHUNK_STRATEGIES[0];
  const embeddingError = embeddingModels.find((model) => model.available === false && model.error)?.error;

  const openCreate = () => {
    setName('');
    setDescription('');
    setError('');
    setModalError('');
    setChunkStrategy('structured');
    setParentContextMaxChars('1600');
    setParentContextHardMaxChars('2200');
    setRetrievalContextMaxChars('240');
    setRetrievalContextHardMaxChars('400');
    setShareLevel('global');
    setShareRoles([]);
    setShareUsers([]);
    setCreateOpen(true);
    void loadCreateOptions();
  };

  const handleCreate = async () => {
    if (!name.trim()) {
      setModalError('请输入知识库名称');
      return;
    }
    if (embeddingModels.length > 0 && !embeddingModelSpec) {
      setModalError('当前没有可用的嵌入模型，请稍后重试');
      return;
    }
    if (shareLevel === 'roles' && shareRoles.length === 0) {
      setModalError('请至少选择一个共享人群');
      return;
    }
    if (shareLevel === 'users' && shareUsers.length === 0) {
      setModalError('请至少选择一个指定用户');
      return;
    }
    const strategyParams = chunkStrategy === 'parent_child'
      ? [
          ['父上下文目标长度', parentContextMaxChars],
          ['父上下文硬上限', parentContextHardMaxChars],
        ] as const
      : chunkStrategy === 'context_retrieval'
        ? [
            ['上下文目标长度', retrievalContextMaxChars],
            ['上下文硬上限', retrievalContextHardMaxChars],
          ] as const
        : [];
    const parsedStrategyParams = strategyParams.map(([label, value]) => {
      const parsed = Number(value);
      if (!Number.isFinite(parsed) || parsed <= 0) {
        setModalError(`请输入有效的${label}`);
      }
      return Math.round(parsed);
    });
    if (parsedStrategyParams.length === 2 && parsedStrategyParams[1] <= parsedStrategyParams[0]) {
      setModalError('硬上限必须大于目标长度');
      return;
    }
    if (strategyParams.some(([, value]) => !Number.isFinite(Number(value)) || Number(value) <= 0)) return;
    if (!token) return;
    setCreating(true);
    setModalError('');
    const shareConfig = buildShareConfig(shareLevel, shareRoles, shareUsers);
    const chunkParserConfig: Record<string, number> = {};
    if (chunkStrategy === 'parent_child') {
      chunkParserConfig.parent_context_max_chars = parsedStrategyParams[0];
      chunkParserConfig.parent_context_hard_max_chars = parsedStrategyParams[1];
    }
    if (chunkStrategy === 'context_retrieval') {
      chunkParserConfig.retrieval_context_max_chars = parsedStrategyParams[0];
      chunkParserConfig.retrieval_context_hard_max_chars = parsedStrategyParams[1];
    }
    try {
      await createKnowledgeBase(token, {
        name: name.trim(),
        description: description.trim(),
        embedding_model_spec: embeddingModelSpec,
        additional_params: {
          chunk_strategy: chunkStrategy,
          ...(Object.keys(chunkParserConfig).length > 0
            ? { chunk_parser_config: chunkParserConfig }
            : {}),
        },
        share_config: shareConfig,
      });
      setCreateOpen(false);
      setSuccess(`知识库「${name.trim()}」创建成功`);
      await refresh();
    } catch (err) {
      setModalError(err instanceof Error ? err.message : '创建失败');
    } finally {
      setCreating(false);
    }
  };

  /** 一键初始化系统知识库（常用知识库）：幂等接口，存储失败时透出诊断信息但不视为请求失败。 */
  const handleInitSystemKb = async () => {
    if (!token) return;
    setInitializing(true);
    setError('');
    try {
      const result = await initializeSystemKnowledgeBase(token);
      if (result.storage_ready) {
        setSuccess(result.created
          ? `系统知识库「${result.kb.name}」初始化成功`
          : `系统知识库「${result.kb.name}」已就绪`);
      } else {
        setError(`系统知识库已就绪，但外部存储初始化失败：${result.storage_error || '未知原因'}`);
      }
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : '初始化知识库失败');
    } finally {
      setInitializing(false);
    }
  };

  /** 打开编辑弹窗：基础信息与共享配置可修改，索引相关配置保持创建时的值。 */
  const openEditDatabase = (kb: KnowledgeBase) => {
    setMenuOpenId('');
    setEditTarget(kb);
    setEditName(kb.name);
    setEditDescription(kb.description || '');
    const config = kb.share_config || {};
    const accessLevel = String(config.access_level || 'global');
    setShareLevel(SHARE_LEVELS.some((level) => level.value === accessLevel)
      ? accessLevel as ShareLevel
      : 'global');
    setShareRoles(Array.isArray(config.roles) ? config.roles.map(String) : []);
    setShareUsers(Array.isArray(config.user_ids) ? config.user_ids.map(String) : []);
    setEditError('');
    void loadUsers();
  };

  const handleEditConfirm = async () => {
    if (!editTarget || !token) return;
    if (!editName.trim()) {
      setEditError('请输入知识库名称');
      return;
    }
    if (shareLevel === 'roles' && shareRoles.length === 0) {
      setEditError('请至少选择一个共享人群');
      return;
    }
    if (shareLevel === 'users' && shareUsers.length === 0) {
      setEditError('请至少选择一个指定用户');
      return;
    }
    setEditing(true);
    setEditError('');
    try {
      await updateKnowledgeBase(token, editTarget.kb_id, {
        name: editName.trim(),
        description: editDescription.trim(),
        share_config: buildShareConfig(shareLevel, shareRoles, shareUsers),
      });
      setEditTarget(null);
      setSuccess(`知识库「${editName.trim()}」已更新`);
      await refresh();
    } catch (err) {
      setEditError(err instanceof Error ? err.message : '更新失败');
    } finally {
      setEditing(false);
    }
  };

  const removeDatabase = (kb: KnowledgeBase) => {
    setMenuOpenId('');
    setDeleteTarget(kb);
  };

  const handleDeleteConfirm = async () => {
    if (!deleteTarget || !token) return;
    setDeleting(true);
    setError('');
    try {
      await deleteKnowledgeBase(token, deleteTarget.kb_id);
      setSuccess(`知识库「${deleteTarget.name}」已删除`);
      setDeleteTarget(null);
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : '删除失败');
    } finally {
      setDeleting(false);
    }
  };

  return (
    <div className="kb-panel">
      <header className="task-panel-header">
        <div className="task-panel-title">
          <span className="task-panel-icon"><LibraryBig size={20} /></span>
          <div>
            <h2>知识库管理</h2>
            <p>创建并管理知识库，维护知识底座配置。</p>
          </div>
        </div>
      </header>
      {error ? <div className="admin-notice">{error}</div> : null}
      {success ? <div className="admin-notice success">{success}</div> : null}

      <div className="kb-toolbar">
        <div className="kb-search">
          <Search size={16} />
          <input
            value={searchQuery}
            onChange={(event) => setSearchQuery(event.target.value)}
            placeholder="搜索知识库..."
            aria-label="搜索知识库"
          />
        </div>
        {loading || hasSystemKb ? (
          <button className="kb-primary-button" type="button" onClick={openCreate}>
            <Plus size={16} /> 新建知识库
          </button>
        ) : (
          <button
            className="kb-primary-button"
            type="button"
            disabled={initializing}
            onClick={() => void handleInitSystemKb()}
          >
            <RefreshCw size={16} className={initializing ? 'kb-spin' : undefined} /> 初始化知识库
          </button>
        )}
      </div>

      {loading ? (
        <div className="kb-loading">正在加载知识库...</div>
      ) : filteredDatabases.length === 0 ? (
        <div className="kb-empty">
          <div className="kb-empty-icon"><LibraryBig size={34} /></div>
          <h2>{searchQuery ? '未找到匹配的知识库' : '暂无知识库'}</h2>
          <p>{searchQuery ? '换个关键词试试，或新建一个知识库。' : '创建知识库后，可以上传文件并配置检索、图谱和评估能力。'}</p>
          {!searchQuery ? (
            hasSystemKb ? (
              <button className="kb-primary-button" type="button" onClick={openCreate}>
                <Plus size={16} /> 创建知识库
              </button>
            ) : (
              <button
                className="kb-primary-button"
                type="button"
                disabled={initializing}
                onClick={() => void handleInitSystemKb()}
              >
                <RefreshCw size={16} className={initializing ? 'kb-spin' : undefined} /> 初始化知识库
              </button>
            )
          ) : null}
        </div>
      ) : (
        <div className="kb-card-grid">
          {filteredDatabases.map((db) => (
            <div
              key={db.kb_id}
              className="kb-card"
              role="button"
              tabIndex={0}
              onClick={() => onOpenDetail(db.kb_id)}
              onKeyDown={(event) => {
                if (event.key === 'Enter' || event.key === ' ') {
                  event.preventDefault();
                  onOpenDetail(db.kb_id);
                }
              }}
            >
              <div className="kb-card-header">
                <div className="kb-card-icon"><Database size={20} /></div>
                <div className="kb-card-title">
                  <strong title={db.name}>{db.name}</strong>
                  <span>{formatCreatedTime(db.created_at)}</span>
                </div>
                {db.is_system ? (
                  <span className="kb-card-tag system">系统知识库</span>
                ) : (
                  <div className="kb-card-menu" ref={menuOpenId === db.kb_id ? menuRef : undefined}>
                  <button
                    type="button"
                    className="kb-card-menu-trigger"
                    aria-label="更多操作"
                    onClick={(event) => {
                      event.stopPropagation();
                      setMenuOpenId((current) => (current === db.kb_id ? '' : db.kb_id));
                    }}
                  >
                    <MoreHorizontal size={18} />
                  </button>
                  {menuOpenId === db.kb_id ? (
                    <div className="kb-card-menu-panel" role="menu" onClick={(event) => event.stopPropagation()}>
                      <button type="button" role="menuitem" onClick={() => openEditDatabase(db)}>
                        <Pencil size={15} /> 编辑知识库
                      </button>
                      <button
                        type="button"
                        role="menuitem"
                        className="danger"
                        onClick={() => void removeDatabase(db)}
                      >
                        <Trash2 size={15} /> 删除知识库
                      </button>
                    </div>
                  ) : null}
                  </div>
                )}
              </div>
              <p className="kb-card-desc" title={db.description || undefined}>
                {db.description || '暂无描述'}
              </p>
              <div className="kb-card-tags">
                <span className="kb-card-tag"><FileText size={13} /> {KB_TYPE_LABEL}</span>
              </div>
            </div>
          ))}
        </div>
      )}

      {createOpen ? (
        <div className="kb-modal-backdrop">
          <div className="kb-modal" role="dialog" aria-modal="true" aria-label="新建知识库">
            <div className="kb-modal-header">
              <div>
                <span className="kb-modal-eyebrow">知识库管理</span>
                <h3>新建知识库</h3>
              </div>
              <button className="kb-modal-close" type="button" aria-label="关闭" onClick={() => setCreateOpen(false)}>
                <X size={18} />
              </button>
            </div>
            <div className="kb-modal-body">
              {modalError ? <div className="kb-modal-error">{modalError}</div> : null}
              <label className="kb-field">
                <span>知识库名称<span className="required-mark">*</span></span>
                <input
                  value={name}
                  onChange={(event) => setName(event.target.value)}
                  placeholder="请输入知识库名称"
                  autoFocus
                />
              </label>
              <label className="kb-field">
                <span>知识库描述</span>
                <textarea
                  value={description}
                  onChange={(event) => setDescription(event.target.value)}
                  placeholder="简要说明知识库的用途与内容范围（可选）"
                  rows={4}
                />
              </label>
              <div className="kb-form-grid kb-form-grid-main">
                <div className="kb-field">
                  <span>嵌入模型</span>
                  <EmbeddingModelSelect
                    models={embeddingModels}
                    value={embeddingModelSpec}
                    loading={optionsLoading}
                    checking={optionsLoading || embeddingChecking}
                    onChange={setEmbeddingModelSpec}
                    onOpen={() => void refreshEmbeddingHealth()}
                  />
                  {embeddingModels.length > 0 && !embeddingModelSpec ? (
                    <span className="kb-field-hint">当前没有可用的嵌入模型，无法创建知识库</span>
                  ) : null}
                  {embeddingError ? <span className="kb-field-hint kb-field-error">{embeddingError}</span> : null}
                </div>
                <div className="kb-field kb-chunk-field">
                  <span>分块策略</span>
                  <div className="kb-chunk-grid" role="radiogroup" aria-label="分块策略">
                    {CHUNK_STRATEGIES.map((strategy) => {
                      const Icon = CHUNK_STRATEGY_ICONS[strategy.value];
                      return (
                        <button
                          key={strategy.value}
                          type="button"
                          role="radio"
                          aria-checked={chunkStrategy === strategy.value}
                          className={chunkStrategy === strategy.value ? 'kb-chunk-option active' : 'kb-chunk-option'}
                          onClick={() => setChunkStrategy(strategy.value)}
                        >
                          <Icon size={15} />
                          <span>{strategy.label}</span>
                        </button>
                      );
                    })}
                  </div>
                  <span className="kb-field-hint">{selectedChunkStrategy.desc}</span>
                </div>
              </div>
              {chunkStrategy === 'parent_child' ? (
                <div className="kb-index-params-row">
                  <label className="kb-field">
                    <span>父上下文目标长度（字符）</span>
                    <input
                      type="number"
                      min={320}
                      max={8192}
                      value={parentContextMaxChars}
                      onChange={(event) => setParentContextMaxChars(event.target.value)}
                    />
                    <span className="kb-field-hint">子块命中后返回的章节级父上下文目标长度。</span>
                  </label>
                  <label className="kb-field">
                    <span>父上下文硬上限（字符）</span>
                    <input
                      type="number"
                      min={480}
                      max={12288}
                      value={parentContextHardMaxChars}
                      onChange={(event) => setParentContextHardMaxChars(event.target.value)}
                    />
                    <span className="kb-field-hint">父上下文最终保护上限，必须大于目标长度。</span>
                  </label>
                </div>
              ) : null}
              {chunkStrategy === 'context_retrieval' ? (
                <div className="kb-index-params-row">
                  <label className="kb-field">
                    <span>背景说明目标长度（字符）</span>
                    <input
                      type="number"
                      min={80}
                      max={2048}
                      value={retrievalContextMaxChars}
                      onChange={(event) => setRetrievalContextMaxChars(event.target.value)}
                    />
                    <span className="kb-field-hint">控制 LLM 为每个 chunk 生成的 2～3 句背景说明长度。</span>
                  </label>
                  <label className="kb-field">
                    <span>背景说明硬上限（字符）</span>
                    <input
                      type="number"
                      min={120}
                      max={4096}
                      value={retrievalContextHardMaxChars}
                      onChange={(event) => setRetrievalContextHardMaxChars(event.target.value)}
                    />
                    <span className="kb-field-hint">超长背景说明会截断；原文 chunk 不会被修改。</span>
                  </label>
                </div>
              ) : null}
              <div className="kb-config-lock-hint" role="note">
                嵌入模型与分块策略创建后不可修改，请在创建前确认配置。
              </div>
              <div className="kb-field">
                <span>共享配置</span>
                <div className="kb-share-cards" role="radiogroup" aria-label="共享配置">
                  {SHARE_LEVELS.map((level) => {
                    const Icon = level.icon;
                    return (
                      <button
                        key={level.value}
                        type="button"
                        role="radio"
                        aria-checked={shareLevel === level.value}
                        className={shareLevel === level.value ? 'kb-share-card active' : 'kb-share-card'}
                        onClick={() => setShareLevel(level.value)}
                      >
                        <span className="kb-share-card-header"><Icon size={18} /><strong>{level.label}</strong></span>
                        <span className="kb-share-card-desc">{level.desc}</span>
                      </button>
                    );
                  })}
                </div>
                {shareLevel === 'roles' ? (
                  <div className="kb-check-list">
                    {ROLE_OPTIONS.map((role) => (
                      <label key={role.value} className="kb-check-item">
                        <input
                          type="checkbox"
                          checked={shareRoles.includes(role.value)}
                          onChange={(event) => {
                            setShareRoles((current) =>
                              event.target.checked
                                ? [...current, role.value]
                                : current.filter((value) => value !== role.value),
                            );
                          }}
                        />
                        <span>{role.label}</span>
                      </label>
                    ))}
                  </div>
                ) : null}
                {shareLevel === 'users' ? (
                  <div className="kb-check-list">
                    {registeredUsers.length === 0 ? (
                      <p className="kb-check-empty">
                        {optionsLoading ? '用户列表加载中...' : '暂无已注册用户'}
                      </p>
                    ) : (
                      registeredUsers.map((user) => (
                        <label key={user.user_id} className="kb-check-item">
                          <input
                            type="checkbox"
                            checked={shareUsers.includes(user.user_id)}
                            onChange={(event) => {
                              setShareUsers((current) =>
                                event.target.checked
                                  ? [...current, user.user_id]
                                  : current.filter((value) => value !== user.user_id),
                              );
                            }}
                          />
                          <span>{user.display_name}</span>
                          <span className="kb-check-sub">（{user.username}）</span>
                        </label>
                      ))
                    )}
                  </div>
                ) : null}
              </div>
            </div>
            <div className="kb-modal-footer">
              <button className="kb-secondary-button" type="button" onClick={() => setCreateOpen(false)}>
                取消
              </button>
              <button
                className="kb-primary-button"
                type="button"
                disabled={creating}
                onClick={() => void handleCreate()}
              >
                {creating ? '创建中...' : '创建'}
              </button>
            </div>
          </div>
        </div>
      ) : null}

      {editTarget ? (
        <div className="kb-modal-backdrop">
          <div className="kb-modal" role="dialog" aria-modal="true" aria-label="编辑知识库">
            <div className="kb-modal-header">
              <div>
                <span className="kb-modal-eyebrow">知识库管理</span>
                <h3>编辑知识库</h3>
              </div>
              <button className="kb-modal-close" type="button" aria-label="关闭" onClick={() => setEditTarget(null)}>
                <X size={18} />
              </button>
            </div>
            <div className="kb-modal-body">
              {editError ? <div className="kb-modal-error">{editError}</div> : null}
              <label className="kb-field">
                <span>知识库名称<span className="required-mark">*</span></span>
                <input
                  value={editName}
                  onChange={(event) => setEditName(event.target.value)}
                  placeholder="请输入知识库名称"
                  autoFocus
                />
              </label>
              <label className="kb-field">
                <span>知识库描述</span>
                <textarea
                  value={editDescription}
                  onChange={(event) => setEditDescription(event.target.value)}
                  placeholder="简要说明知识库的用途与内容范围（可选）"
                  rows={4}
                />
              </label>
              <div className="kb-field">
                <span>共享配置</span>
                <div className="kb-share-cards" role="radiogroup" aria-label="共享配置">
                  {SHARE_LEVELS.map((level) => {
                    const Icon = level.icon;
                    return (
                      <button
                        key={level.value}
                        type="button"
                        role="radio"
                        aria-checked={shareLevel === level.value}
                        className={shareLevel === level.value ? 'kb-share-card active' : 'kb-share-card'}
                        onClick={() => setShareLevel(level.value)}
                      >
                        <span className="kb-share-card-header"><Icon size={18} /><strong>{level.label}</strong></span>
                        <span className="kb-share-card-desc">{level.desc}</span>
                      </button>
                    );
                  })}
                </div>
                {shareLevel === 'roles' ? (
                  <div className="kb-check-list">
                    {ROLE_OPTIONS.map((role) => (
                      <label key={role.value} className="kb-check-item">
                        <input
                          type="checkbox"
                          checked={shareRoles.includes(role.value)}
                          onChange={(event) => {
                            setShareRoles((current) =>
                              event.target.checked
                                ? [...current, role.value]
                                : current.filter((value) => value !== role.value),
                            );
                          }}
                        />
                        <span>{role.label}</span>
                      </label>
                    ))}
                  </div>
                ) : null}
                {shareLevel === 'users' ? (
                  <div className="kb-check-list">
                    {registeredUsers.length === 0 ? (
                      <p className="kb-check-empty">
                        {optionsLoading ? '用户列表加载中...' : '暂无已注册用户'}
                      </p>
                    ) : (
                      registeredUsers.map((user) => (
                        <label key={user.user_id} className="kb-check-item">
                          <input
                            type="checkbox"
                            checked={shareUsers.includes(user.user_id)}
                            onChange={(event) => {
                              setShareUsers((current) =>
                                event.target.checked
                                  ? [...current, user.user_id]
                                  : current.filter((value) => value !== user.user_id),
                              );
                            }}
                          />
                          <span>{user.display_name}</span>
                          <span className="kb-check-sub">（{user.username}）</span>
                        </label>
                      ))
                    )}
                  </div>
                ) : null}
              </div>
            </div>
            <div className="kb-modal-footer">
              <button className="kb-secondary-button" type="button" onClick={() => setEditTarget(null)}>
                取消
              </button>
              <button
                className="kb-primary-button"
                type="button"
                disabled={editing}
                onClick={() => void handleEditConfirm()}
              >
                {editing ? '保存中...' : '保存'}
              </button>
            </div>
          </div>
        </div>
      ) : null}

      {deleteTarget ? (
        <div className="kb-modal-backdrop">
          <div className="kb-modal kb-modal-confirm" role="alertdialog" aria-modal="true" aria-label="删除知识库">
            <div className="kb-modal-header">
              <div>
                <span className="kb-modal-eyebrow">知识库管理</span>
                <h3>删除知识库</h3>
              </div>
              <button className="kb-modal-close" type="button" aria-label="关闭" onClick={() => setDeleteTarget(null)}>
                <X size={18} />
              </button>
            </div>
            <div className="kb-modal-body">
              <p className="kb-modal-confirm-text">
                确定要删除知识库「{deleteTarget.name}」吗？此操作不可撤销。
              </p>
            </div>
            <div className="kb-modal-footer">
              <button className="kb-secondary-button" type="button" onClick={() => setDeleteTarget(null)}>
                取消
              </button>
              <button
                className="kb-primary-button kb-danger-button"
                type="button"
                disabled={deleting}
                onClick={() => void handleDeleteConfirm()}
              >
                {deleting ? '删除中...' : '删除'}
              </button>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}




type KnowledgeBaseDetailViewProps = {
  token: string;
  kbId: string;
  onBack: () => void;
};

function KnowledgeBaseDetailView({ token, kbId, onBack }: KnowledgeBaseDetailViewProps) {
  const [database, setDatabase] = useState<KnowledgeBase | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [activeTab, setActiveTab] = useState<TabKey>('documents');

  const refresh = useCallback(async () => {
    if (!token || !kbId) return;
    setError('');
    try {
      setDatabase(await fetchKnowledgeBase(token, kbId));
    } catch (err) {
      setError(err instanceof Error ? err.message : '加载知识库详情失败');
    } finally {
      setLoading(false);
    }
  }, [token, kbId]);

  useEffect(() => {


    void refresh();
  }, [refresh]);

  return (
    <div className="kb-panel">
      {error ? <div className="admin-notice">{error}</div> : null}

      <div className="kb-detail-topbar">
        <button className="kb-back-button" type="button" onClick={onBack} aria-label="返回知识库列表">
          <ArrowLeft size={16} /> <span>返回</span>
        </button>
        <div className="kb-detail-title">
          <div className="kb-card-icon"><Database size={18} /></div>
          <div>
            <h1>{database?.name || '知识库加载中'}</h1>
          </div>
        </div>
      </div>

      {loading ? (
        <div className="kb-loading">正在加载知识库信息...</div>
      ) : (
        <>
          <nav className="kb-tab-bar" role="tablist" aria-label="知识库功能导航">
            {tabs.map((tab) => {
              const Icon = tab.icon;
              return (
                <button
                  key={tab.key}
                  type="button"
                  role="tab"
                  className={tab.key === activeTab ? 'kb-tab-item active' : 'kb-tab-item'}
                  aria-selected={tab.key === activeTab}
                  onClick={() => setActiveTab(tab.key)}
                >
                  <Icon size={17} /> <span>{tab.label}</span>
                </button>
              );
            })}
          </nav>
          <main className="kb-tab-content">
            <TabErrorBoundary>
              {activeTab === 'documents' ? <DocumentManager token={token} kbId={kbId} isSystemKB={database?.is_system === true} /> : null}
              {activeTab === 'search' ? <RetrievalTester token={token} kbId={kbId} /> : null}
              {activeTab === 'graph' ? <KnowledgeGraphView token={token} kbId={kbId} /> : null}
              {activeTab === 'mindmap' ? <KnowledgeMindmapView token={token} kbId={kbId} /> : null}
              {activeTab === 'evaluation' ? <EvaluationView token={token} kbId={kbId} /> : null}
            </TabErrorBoundary>
          </main>
        </>
      )}
    </div>
  );
}




function KnowledgeBasePanel({ user, onDetailChange }: KnowledgeBasePanelProps) {
  const token = user.token || '';
  const [detailKbId, setDetailKbId] = useState<string | null>(null);

  useEffect(() => () => onDetailChange(null), [onDetailChange]);

  const openDetail = (kbId: string) => {
    setDetailKbId(kbId);
    onDetailChange(kbId);
  };

  const closeDetail = () => {
    setDetailKbId(null);
    onDetailChange(null);
  };

  if (detailKbId) {
    return <KnowledgeBaseDetailView token={token} kbId={detailKbId} onBack={closeDetail} />;
  }
  return <KnowledgeBaseListView token={token} onOpenDetail={openDetail} />;
}

export default KnowledgeBasePanel;
