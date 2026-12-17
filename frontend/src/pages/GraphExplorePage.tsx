import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ArrowLeft, ChevronLeft, GitBranch, Layers, Loader2, RefreshCw, Search, X } from 'lucide-react';
import type { UserSession } from '../types';
import { roleLabels } from '../types';
import { zhEntityType } from '../graphType';
import {
  fetchConfiguredGraphDatabases,
  fetchGraphFull,
  fetchPublicEntityNeighbors,
  fetchPublicGraphComponent,
  fetchPublicGraphDatabases,
  fetchPublicGraphOverview,
  fetchPublicGraphSearch,
  fetchPublicGraphSubgraph,
  fetchPublicGraphSuggest,
  fetchPublicRelationDetail,
  type GraphFullEdge,
  type GraphFullNode,
  type GraphOverview,
  type GraphEntity,
  type GraphSuggestItem,
  type GraphTriple,
  type PublicGraphDatabase,
} from '../api';


import type { CosmosGraphCanvasHandle } from '../components/CosmosGraphCanvas';
import { getMaxRenderNodes, isDesktopGraphDevice, type GraphDataInput } from '../components/graphVisual';
import GraphDetailPanel, { type GraphDetailItem } from '../components/GraphDetailPanel';
import GraphSearchBox from '../components/GraphSearchBox';

const CosmosGraphCanvas = lazy(() => import('../components/CosmosGraphCanvas'));

/**
 * 游客端/研究员/讲解员共用的知识图谱探索页（U-KG-02 / R-KG-02）。
 * typeahead 按名/别名实时召回可见实体（ES 快路径），选中即定位聚焦；
 * 画布为 cosmos.gl GPU 渲染：桌面端大图谱自动分页拉取全量数据（万级实体），
 * 移动端保持连通块总览（代表节点）→ 点击下钻连通块 → 返回总览。
 * 支持类型筛选、节点/边详情与逐层展开。
 */

type GraphExplorePageProps = {
  user: UserSession;
  onBack: () => void;
  onLogout: () => void;
};

type ViewMode = 'graph' | 'overview' | 'component' | 'full' | 'neighbors';

function errorMessage(err: unknown, fallback: string): string {
  if (err instanceof Error && err.message) return err.message;
  return fallback;
}

function toGraphData(nodes: GraphEntity[], edges: GraphTriple[]): GraphDataInput {
  return {
    nodes: nodes.map((node) => ({
      id: node.entity_id,
      name: node.name,
      type: node.label ? zhEntityType(node.label) : '实体',

      degree: node.degree,
      properties: { aliases: node.aliases, attributes: node.attributes },
      original: node,
    })),
    edges: edges.map((edge) => ({
      id: edge.triple_id,
      source_id: edge.source_entity_id,
      target_id: edge.target_entity_id,
      type: edge.relation_type ?? '相关',
      properties: { content: edge.content, claim_type: edge.claim_type },
      original: edge,
    })),
  };
}

/** 全量分页载荷（轻量：无 attributes/content）→ 画布输入 */
function fullToGraphData(nodes: GraphFullNode[], edges: GraphFullEdge[]): GraphDataInput {
  return {
    nodes: nodes.map((node) => ({
      id: node.entity_id,
      name: node.name,
      type: node.label ? zhEntityType(node.label) : '实体',
      properties: { aliases: node.aliases },
      original: node,
    })),
    edges: edges.map((edge) => ({
      id: edge.triple_id,
      source_id: edge.source_entity_id,
      target_id: edge.target_entity_id,
      type: edge.relation_type ?? '相关',
      properties: { claim_type: edge.claim_type, review_status: edge.review_status },
      original: edge,
    })),
  };
}

/** 总览模式：只渲染各连通块代表节点（无边），degree 用后端提供的真实度数驱动尺寸；
 * weight=连通块规模驱动径向布局（最重要的连通块居中） */
function overviewToGraphData(payload: GraphOverview): GraphDataInput {
  return {
    nodes: payload.nodes.map((node) => ({
      id: node.entity_id,
      name: node.name,
      type: node.label ? zhEntityType(node.label) : '实体',
      degree: node.degree ?? 0,
      weight: node.component_size,
      properties: {
        aliases: node.aliases,
        attributes: node.attributes,
        component_size: node.component_size,
        component_edges: node.component_edges,
      },
      original: node,
    })),
    edges: [],
  };
}

export default function GraphExplorePage({ user, onBack, onLogout }: GraphExplorePageProps) {
  const token = user.token ?? '';
  const [databases, setDatabases] = useState<PublicGraphDatabase[]>([]);
  const [selectedKbId, setSelectedKbId] = useState('');
  const [keyword, setKeyword] = useState('');
  const [graphData, setGraphData] = useState<GraphDataInput>({ nodes: [], edges: [] });
  const [typeFilter, setTypeFilter] = useState('');
  const [loading, setLoading] = useState(true);
  const [searching, setSearching] = useState(false);
  const [initialLoading, setInitialLoading] = useState(false);
  const [error, setError] = useState('');
  const [success, setSuccess] = useState('');
  const [detailItem, setDetailItem] = useState<GraphDetailItem | null>(null);
  const [detailType, setDetailType] = useState<'node' | 'edge' | null>(null);
  const [detailOpen, setDetailOpen] = useState(false);

  const [viewMode, setViewMode] = useState<ViewMode>('graph');
  const [componentEntry, setComponentEntry] = useState('');
  const [overview, setOverview] = useState<GraphOverview | null>(null);

  const [subgraphMeta, setSubgraphMeta] = useState<{ truncated: boolean; component_size?: number } | null>(null);

  const [fullLoading, setFullLoading] = useState(false);
  const [fullProgress, setFullProgress] = useState({ nodes: 0, edges: 0 });

  const [focusTargetId, setFocusTargetId] = useState('');
  const graphRef = useRef<CosmosGraphCanvasHandle>(null);

  const fullSeqRef = useRef(0);
  const aliveRef = useRef(true);

  const fullCacheRef = useRef<{ kbId: string; nodes: GraphFullNode[]; edges: GraphFullEdge[] } | null>(null);

  const neighborsOriginRef = useRef<{ mode: ViewMode; componentEntry: string }>({ mode: 'graph', componentEntry: '' });

  const viewModeRef = useRef<ViewMode>('graph');

  useEffect(() => {
    viewModeRef.current = viewMode;
  }, [viewMode]);

  useEffect(() => {
    aliveRef.current = true;
    return () => {
      aliveRef.current = false;
      fullSeqRef.current += 1;
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      setLoading(true);
      setError('');
      try {
        let payload = await fetchConfiguredGraphDatabases(token);
        let dbList = payload.databases ?? [];
        if (dbList.length === 0) {
          payload = await fetchPublicGraphDatabases(token);
          dbList = payload.databases ?? [];
        }
        if (cancelled) return;
        setDatabases(dbList);
        if (dbList.length > 0) setSelectedKbId(dbList[0].kb_id);
      } catch (err) {
        if (!cancelled) setError(errorMessage(err, '加载知识库失败'));
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [token]);

  const enterComponent = useCallback(async (entityId: string) => {
    if (!selectedKbId || !token) return;
    setInitialLoading(true);
    setError('');
    setSuccess('');
    try {
      const graph = await fetchPublicGraphComponent(token, selectedKbId, entityId);
      setGraphData(toGraphData(graph.nodes ?? [], graph.edges ?? []));
      setSubgraphMeta({ truncated: graph.truncated, component_size: graph.component_size });
      setViewMode('component');
      setComponentEntry(entityId);
      setTypeFilter('');
      setDetailOpen(false);
    } catch (err) {
      setError(errorMessage(err, '加载连通块失败'));
    } finally {
      setInitialLoading(false);
    }
  }, [selectedKbId, token]);


  const loadFullGraph = useCallback(async (kbId: string, auto = false) => {
    if (!kbId || !token) return;
    const seq = ++fullSeqRef.current;
    setFullLoading(true);
    setFullProgress({ nodes: 0, edges: 0 });
    setError('');
    try {
      const { nodes, edges } = await fetchGraphFull(token, kbId, {
        onProgress: (loaded) => {
          if (seq === fullSeqRef.current) setFullProgress(loaded);
        },
        isCancelled: () => !aliveRef.current || seq !== fullSeqRef.current,
      });
      if (!aliveRef.current || seq !== fullSeqRef.current) return;
      if (nodes.length === 0) {
        if (!auto) setSuccess('该知识库暂无可见图谱数据');
        return;
      }

      fullCacheRef.current = { kbId, nodes, edges };
      if (auto && viewModeRef.current !== 'overview') return;
      setGraphData(fullToGraphData(nodes, edges));
      setSubgraphMeta(null);
      setViewMode('full');
      setComponentEntry('');
      setTypeFilter('');
      setFocusTargetId('');
    } catch (err) {
      if (aliveRef.current && seq === fullSeqRef.current) {
        setError(errorMessage(err, '加载全量图谱失败'));
      }
    } finally {
      if (aliveRef.current && seq === fullSeqRef.current) setFullLoading(false);
    }
  }, [token]);

  const restoreFullMode = useCallback(() => {
    const cache = fullCacheRef.current;
    if (!cache || cache.kbId !== selectedKbId) return false;
    setGraphData(fullToGraphData(cache.nodes, cache.edges));
    setSubgraphMeta(null);
    setViewMode('full');
    setComponentEntry('');
    setFocusTargetId('');
    return true;
  }, [selectedKbId]);

  const loadSubgraph = useCallback(async (kbId: string, isCancelled?: () => boolean) => {
    if (!kbId || !token) return;
    setInitialLoading(true);
    setError('');
    setSuccess('');
    try {



      const [sub, prefetchedOverview] = await Promise.all([
        fetchPublicGraphSubgraph(token, kbId),
        fetchPublicGraphOverview(token, kbId).catch(() => null),
      ]);
      if (isCancelled?.()) return;


      const oversized = sub.truncated || (sub.nodes ?? []).length > getMaxRenderNodes();
      if (!oversized) {
        setGraphData(toGraphData(sub.nodes ?? [], sub.edges ?? []));
        setSubgraphMeta({ truncated: sub.truncated });
        setOverview(null);
        setViewMode('graph');
        setComponentEntry('');
        return;
      }
      const overviewPayload = prefetchedOverview ?? (await fetchPublicGraphOverview(token, kbId));
      if (isCancelled?.()) return;
      setOverview(overviewPayload);
      setGraphData({ nodes: [], edges: [] });
      setSubgraphMeta(null);
      setViewMode('overview');
      setComponentEntry('');
      if (isDesktopGraphDevice()) void loadFullGraph(kbId, true);
    } catch (err) {
      if (!isCancelled?.()) setError(errorMessage(err, '加载图谱失败'));
    } finally {
      if (!isCancelled?.()) setInitialLoading(false);
    }
  }, [token, loadFullGraph]);

  useEffect(() => {
    if (!selectedKbId || !token) return;
    if (!databases.some((db) => db.kb_id === selectedKbId)) return;
    let cancelled = false;
    void loadSubgraph(selectedKbId, () => cancelled);
    return () => {
      cancelled = true;
    };
  }, [selectedKbId, databases, token, loadSubgraph]);

  const focusEntityInCanvas = useCallback((entityId: string, name: string) => {
    setFocusTargetId(entityId);
    graphRef.current?.focusNode(entityId);
    setSuccess(name ? `已定位实体：${name}` : '已定位实体');
  }, []);


  const focusEntityNeighborhood = useCallback(async (entityId: string, name?: string) => {
    if (!token || !selectedKbId) return;
    setSearching(true);
    setError('');
    setSuccess('');
    try {
      const limit = Math.min(150, getMaxRenderNodes());
      const sub = await fetchPublicEntityNeighbors(token, entityId, 2, limit, selectedKbId);
      setGraphData(toGraphData(sub.nodes ?? [], sub.edges ?? []));
      setSubgraphMeta(null);
      setViewMode('graph');
      setComponentEntry('');
      setTypeFilter('');
      setDetailOpen(false);
      setFocusTargetId(entityId);
      setSuccess(name ? `已定位实体：${name}` : '已定位实体');
    } catch (err) {
      setError(errorMessage(err, '定位实体失败'));
    } finally {
      setSearching(false);
    }
  }, [token, selectedKbId]);


  const expandNeighbors = useCallback(
    async (entityId: string) => {
      if (!selectedKbId || !token) return;

      if (viewModeRef.current !== 'neighbors') {
        neighborsOriginRef.current = { mode: viewModeRef.current, componentEntry };
      }
      setSearching(true);
      setError('');
      setSuccess('');
      try {
        const limit = Math.min(150, getMaxRenderNodes());
        const sub = await fetchPublicEntityNeighbors(token, entityId, 1, limit, selectedKbId);
        setGraphData(toGraphData(sub.nodes ?? [], sub.edges ?? []));
        setSubgraphMeta(null);
        setViewMode('neighbors');
        setComponentEntry('');
        setTypeFilter('');
        setDetailOpen(false);
        setFocusTargetId(entityId);
      } catch (err) {
        setError(errorMessage(err, '展开相邻节点失败'));
      } finally {
        setSearching(false);
      }
    },
    [selectedKbId, token, componentEntry],
  );


  const handleSuggestSelect = useCallback((item: GraphSuggestItem) => {
    setError('');
    setSuccess('');
    if (viewMode === 'neighbors') {
      void expandNeighbors(item.entity_id);
      return;
    }
    if (graphData.nodes.some((node) => node.id === item.entity_id)) {
      focusEntityInCanvas(item.entity_id, item.name);
      return;
    }
    void focusEntityNeighborhood(item.entity_id, item.name);
  }, [viewMode, graphData, expandNeighbors, focusEntityInCanvas, focusEntityNeighborhood]);

  const runSearch = useCallback(async () => {
    const q = keyword.trim();
    if (!q || !selectedKbId || !token) return;
    setSearching(true);
    setError('');
    setSuccess('');
    try {

      if (viewMode === 'full') {
        const suggest = await fetchPublicGraphSuggest(token, q, selectedKbId, 5).catch(() => [] as GraphSuggestItem[]);
        const hit = suggest.find((item) => item.entity_id);
        const node = hit ? graphData.nodes.find((n) => n.id === hit.entity_id) : undefined;
        if (node) {
          focusEntityInCanvas(node.id, node.name);
          return;
        }
      }
      const result = await fetchPublicGraphSearch(token, q, selectedKbId);
      const seedEntityIds: string[] = [];
      for (const row of result.results) {
        const itemType = String(row.item_type ?? '');
        if (itemType === 'entity') {
          if (row.id) seedEntityIds.push(String(row.id));
        } else if (itemType === 'triple') {
          if (row.source_id) seedEntityIds.push(String(row.source_id));
          if (row.target_id) seedEntityIds.push(String(row.target_id));
        }
      }
      const uniqueIds = Array.from(new Set(seedEntityIds)).slice(0, 5);
      if (uniqueIds.length === 0) {

        if (viewMode === 'graph') setGraphData({ nodes: [], edges: [] });
        setSuccess('未找到匹配的实体或关系');
        return;
      }

      if (viewMode === 'overview' || viewMode === 'component') {
        const firstName = String(
          result.results.find((row) => String(row.item_type ?? '') === 'entity' && String(row.id ?? '') === uniqueIds[0])?.name ?? '',
        );
        await focusEntityNeighborhood(uniqueIds[0], firstName || undefined);
        return;
      }

      const neighborLimit = Math.min(150, getMaxRenderNodes());
      const subgraphs = await Promise.all(
        uniqueIds.map((id) => fetchPublicEntityNeighbors(token, id, 2, neighborLimit, selectedKbId)),
      );
      const nodeById = new Map<string, GraphEntity>();
      const edgeById = new Map<string, GraphTriple>();
      for (const sub of subgraphs) {
        for (const node of sub.nodes) nodeById.set(node.entity_id, node);
        for (const edge of sub.edges) edgeById.set(edge.triple_id, edge);
      }
      setGraphData(toGraphData(Array.from(nodeById.values()), Array.from(edgeById.values())));
      setViewMode('graph');
      setDetailOpen(false);
      setFocusTargetId(uniqueIds[0]);
      setSuccess(`已展示 ${nodeById.size} 个实体、${edgeById.size} 条关系`);
    } catch (err) {
      setError(errorMessage(err, '图谱搜索失败'));
    } finally {
      setSearching(false);
    }
  }, [keyword, selectedKbId, token, viewMode, graphData, focusEntityNeighborhood, focusEntityInCanvas]);

  const highlightKeywords = useMemo(() => (keyword.trim() ? [keyword.trim()] : []), [keyword]);

  const overviewData = useMemo<GraphDataInput>(
    () => (overview ? overviewToGraphData(overview) : { nodes: [], edges: [] }),
    [overview],
  );
  const baseData = viewMode === 'overview' ? overviewData : graphData;

  const typeOptions = useMemo(() => {
    const set = new Set<string>();
    for (const node of baseData.nodes) if (node.type) set.add(node.type);
    return Array.from(set).sort();
  }, [baseData]);

  const filteredData = useMemo<GraphDataInput>(() => {
    if (!typeFilter) return baseData;
    const nodes = baseData.nodes.filter((node) => node.type === typeFilter);
    const nodeIds = new Set(nodes.map((node) => node.id));
    const edges = baseData.edges.filter(
      (edge) => nodeIds.has(edge.source_id) && nodeIds.has(edge.target_id),
    );
    return { nodes, edges };
  }, [baseData, typeFilter]);


  const handleNodeClick = (nodeData: unknown) => {
    const g6Node = nodeData as { id?: string; data?: { label?: string; original?: unknown } };
    setDetailItem({ id: g6Node?.id ?? '', data: { label: g6Node?.data?.label, original: g6Node?.data?.original } });
    setDetailType('node');
    setDetailOpen(true);
  };


  const handleNodeDblClick = (nodeData: unknown) => {
    const g6Node = nodeData as { id?: string };
    if (viewMode === 'overview' && g6Node?.id) {
      void enterComponent(g6Node.id);
      return;
    }
    if (viewMode === 'neighbors' && g6Node?.id) {
      void expandNeighbors(g6Node.id);
      return;
    }
    if (g6Node?.id) graphRef.current?.focusNode(g6Node.id);
  };


  const backFromNeighbors = () => {
    setDetailOpen(false);
    setDetailItem(null);
    setDetailType(null);
    graphRef.current?.clearFocus();
    setFocusTargetId('');
    setTypeFilter('');
    const origin = neighborsOriginRef.current;
    if (origin.mode === 'full' && restoreFullMode()) return;
    if (origin.mode === 'component' && origin.componentEntry) {
      void enterComponent(origin.componentEntry);
      return;
    }
    if (overview) {

      if (restoreFullMode()) return;
      setGraphData({ nodes: [], edges: [] });
      setSubgraphMeta(null);
      setViewMode('overview');
      return;
    }
    if (selectedKbId) void loadSubgraph(selectedKbId);
  };


  const backFromComponent = () => {
    setDetailOpen(false);
    setDetailItem(null);
    setDetailType(null);
    graphRef.current?.clearFocus();
    setComponentEntry('');
    setTypeFilter('');
    if (restoreFullMode()) return;
    if (overview) {
      setGraphData({ nodes: [], edges: [] });
      setSubgraphMeta(null);
      setViewMode('overview');
      return;
    }
    if (selectedKbId) void loadSubgraph(selectedKbId);
  };

  const exitFullMode = () => {
    fullSeqRef.current += 1;
    setFullLoading(false);
    setFocusTargetId('');
    setTypeFilter('');
    setDetailOpen(false);
    setDetailItem(null);
    setDetailType(null);
    graphRef.current?.clearFocus();
    setGraphData({ nodes: [], edges: [] });
    if (overview) {
      setViewMode('overview');
      return;
    }
    if (selectedKbId) void loadSubgraph(selectedKbId);
  };

  const handleEdgeClick = (edgeData: unknown) => {
    const g6Edge = edgeData as { id?: string; data?: { label?: string; original?: unknown } };
    setDetailItem({ id: g6Edge?.id ?? '', data: { label: g6Edge?.data?.label, original: g6Edge?.data?.original } });
    setDetailType('edge');
    setDetailOpen(true);
  };

  const handleCanvasClick = () => {
    setDetailOpen(false);
    setDetailItem(null);
    setDetailType(null);
    graphRef.current?.clearFocus();
  };

  const loadEdgeDetail = useCallback(
    async (tripleId: string) => {
      if (!token) return null;
      try {
        return (await fetchPublicRelationDetail(token, tripleId)) as unknown as Record<string, unknown>;
      } catch {
        return null;
      }
    },
    [token],
  );

  const searchPlaceholder = viewMode === 'full'
    ? '搜索实体，选中或回车定位'
    : viewMode === 'graph'
      ? '搜索实体，例如：项目A、产品B'
      : '搜索实体，选中或回车定位';

  const fullCacheReady = fullCacheRef.current?.kbId === selectedKbId;

  return (
    <main className="graph-explore">
      <header className="graph-explore-header">
        <button type="button" className="graph-explore-back" onClick={onBack} aria-label="返回首页">
          <ArrowLeft size={18} />
        </button>
        <div className="graph-explore-title">
          <GitBranch size={20} />
          <div>
            <strong>知识图谱探索</strong>
            <span>{roleLabels[user.role]} · 仅展示当前权限可见的已审核数据</span>
          </div>
        </div>
        <div className="graph-explore-header-actions">
          <select
            value={selectedKbId}
            onChange={(event) => {

              fullSeqRef.current += 1;
              fullCacheRef.current = null;
              setSelectedKbId(event.target.value);
              setGraphData({ nodes: [], edges: [] });
              setTypeFilter('');
              setOverview(null);
              setSubgraphMeta(null);
              setFullLoading(false);
              setFocusTargetId('');
              setViewMode('graph');
              setComponentEntry('');
            }}
            aria-label="选择知识库"
            disabled={databases.length === 0}
          >
            {databases.map((db) => (
              <option key={db.kb_id} value={db.kb_id}>{db.name}</option>
            ))}
          </select>
          <GraphSearchBox
            value={keyword}
            onChange={setKeyword}
            fetchSuggest={(q) => (selectedKbId && token ? fetchPublicGraphSuggest(token, q, selectedKbId) : Promise.resolve([]))}
            onSelect={handleSuggestSelect}
            onSearch={() => void runSearch()}
            placeholder={searchPlaceholder}
            searching={searching}
            disabled={!selectedKbId || loading}
          />
          <button type="button" className="graph-explore-search-btn" onClick={() => void runSearch()} disabled={searching || !keyword.trim() || !selectedKbId}>
            <Search size={15} /> 搜索
          </button>
          <button type="button" className="graph-explore-icon-btn graph-explore-refresh-btn" title="刷新图谱" aria-label="刷新图谱" disabled={!selectedKbId || initialLoading || fullLoading} onClick={() => {

            setKeyword('');
            setTypeFilter('');
            setSuccess('');
            setFocusTargetId('');
            if (viewMode === 'component' && componentEntry) void enterComponent(componentEntry);
            else if (viewMode === 'full') void loadFullGraph(selectedKbId);
            else if (selectedKbId) void loadSubgraph(selectedKbId);
          }}>
            <RefreshCw size={16} className={initialLoading || fullLoading ? 'spin' : ''} /> 刷新
          </button>
          <button type="button" className="graph-explore-icon-btn" onClick={onLogout} aria-label="退出登录">
            <X size={16} />
          </button>
        </div>
      </header>

      <div className="graph-explore-toolbar">
        {viewMode === 'component' ? (
          <button
            type="button"
            className="graph-explore-icon-btn graph-explore-back-mode"
            title={overview && !fullCacheReady ? '返回连通块总览' : '返回完整图谱'}
            aria-label={overview && !fullCacheReady ? '返回连通块总览' : '返回完整图谱'}
            disabled={initialLoading}
            onClick={backFromComponent}
          >
            <ChevronLeft size={15} />
            {overview && !fullCacheReady ? '总览' : '返回全图'}
          </button>
        ) : null}
        {viewMode === 'full' ? (
          <button
            type="button"
            className="graph-explore-icon-btn graph-explore-back-mode"
            title="退出全量模式"
            aria-label="退出全量模式"
            disabled={fullLoading}
            onClick={exitFullMode}
          >
            <ChevronLeft size={15} />
            退出全量
          </button>
        ) : null}
        {/* 桌面端全量入口：GPU 渲染整库图谱（万级实体）；移动端保持连通块总览导航。
            缓存命中瞬时恢复（邻域/连通块返回场景），未加载过才整库分页拉取 */}
        {isDesktopGraphDevice() && viewMode !== 'full' ? (
          <button
            type="button"
            className="graph-explore-icon-btn graph-explore-back-mode"
            title="GPU 全量渲染整库图谱"
            aria-label="全量图谱"
            disabled={!selectedKbId || fullLoading}
            onClick={() => {
              if (restoreFullMode()) return;
              void loadFullGraph(selectedKbId);
            }}
          >
            <Layers size={15} />
            全量图谱
          </button>
        ) : null}
        {typeOptions.length > 0 ? (
          <label className="graph-explore-filter">
            <span>实体类型</span>
            <select value={typeFilter} onChange={(event) => setTypeFilter(event.target.value)} aria-label="实体类型筛选">
              <option value="">全部</option>
              {typeOptions.map((type) => (
                <option key={type} value={type}>{type}</option>
              ))}
            </select>
          </label>
        ) : null}
        {viewMode === 'overview' && overview ? (
          <span className="graph-explore-counts">
            {overview.totals.components} 个连通块 · {overview.totals.entities} 实体 / {overview.totals.triples} 关系
          </span>
        ) : baseData.nodes.length > 0 ? (
          <span className="graph-explore-counts">
            {baseData.nodes.length} 实体 · {baseData.edges.length} 关系
          </span>
        ) : null}
      </div>

      {error ? <div className="graph-explore-notice error">{error}</div> : null}
      {success ? <div className="graph-explore-notice success">{success}</div> : null}
      {viewMode === 'overview' && overview && !initialLoading ? (
        <div className="graph-explore-notice mode">
          图谱规模较大（{overview.totals.entities} 个实体 / {overview.totals.triples} 条关系 / {overview.totals.components} 个连通块），
          已按连通块总览展示：单击入口节点查看详情，双击进入其所在连通块，或在上方搜索框选中实体直接定位。
          {isDesktopGraphDevice() && fullLoading ? ' 桌面端正在后台加载全量图谱，完成后自动切换为整库 GPU 渲染。' : ''}
        </div>
      ) : null}
      {viewMode === 'full' && !fullLoading ? (
        <div className="graph-explore-notice mode">
          全量模式（GPU 渲染）：整库 {baseData.nodes.length} 实体 / {baseData.edges.length} 关系。
          悬停查看名称，点击节点查看详情并显示其直接相连的关系线与节点名称，双击居中放大；可在上方搜索框选中实体直接定位。
        </div>
      ) : null}
      {viewMode === 'component' && !initialLoading ? (
        <div className="graph-explore-notice mode">
          {subgraphMeta?.truncated ? (
            <>
              该连通块共 {subgraphMeta.component_size ?? baseData.nodes.length} 个实体，规模超出单次渲染上限，
              当前展示其中连接最多的 {Math.min(baseData.nodes.length, getMaxRenderNodes())} 个实体 / {baseData.edges.length} 条关系。
              可点击实体后选择「展开邻居」继续探索，或使用上方搜索定位其他实体。
            </>
          ) : (
            <>该连通块共 {baseData.nodes.length} 个实体 / {baseData.edges.length} 条关系，点击节点后显示其直接相连的关系线。</>
          )}
          {overview ? '点击「总览」返回入口节点视图。' : '点击「返回全图」回到完整图谱。'}
        </div>
      ) : null}
      {viewMode === 'neighbors' && !initialLoading ? (
        <div className="graph-explore-notice mode">
          已展开当前实体及其相邻实体（共 {baseData.nodes.length} 个实体 / {baseData.edges.length} 条关系）；
          点击节点查看详情，双击相邻节点可跳转展开其邻域。
          <button type="button" className="graph-notice-back" onClick={backFromNeighbors}>
            返回上一级
          </button>
        </div>
      ) : null}

      <div className="graph-explore-canvas">
        {loading ? <div className="graph-explore-empty">正在加载知识库...</div> : null}
        {!loading && databases.length === 0 ? (
          <div className="graph-explore-empty">
            <GitBranch size={28} />
            <p>暂无可浏览的知识图谱数据</p>
            <span>请先在管理后台完成图谱抽取与审核。</span>
          </div>
        ) : null}
        {!loading && databases.length > 0 && initialLoading && baseData.nodes.length === 0 ? (
          <div className="graph-explore-empty">
            <Loader2 className="spin" size={28} />
            <p>正在加载图谱节点与关系...</p>
          </div>
        ) : null}
        {/* 画布常驻挂载：下钻/返回切换时保留旧图避免闪烁，数据到达后由画布内部重建 */}
        {!loading && databases.length > 0 ? (
          <Suspense fallback={null}>
            <CosmosGraphCanvas
              ref={graphRef}
              graphData={filteredData}
              highlightKeywords={highlightKeywords}
              focusNodeId={viewMode === 'component' ? componentEntry : focusTargetId || undefined}
              focusFitToView={viewMode === 'component'}
              showAllNodeLabels={viewMode === 'neighbors'}
              showEdgeLabels={viewMode === 'neighbors'}
              layoutMode={viewMode === 'overview' ? 'radial' : 'auto'}
              totalNodes={
                viewMode === 'overview' && overview
                  ? overview.totals.entities
                  : viewMode === 'component'
                    ? subgraphMeta?.component_size
                    : undefined
              }
              totalEdges={viewMode === 'overview' && overview ? overview.totals.triples : undefined}
              onNodeClick={handleNodeClick}
              onNodeDblClick={handleNodeDblClick}
              onEdgeClick={handleEdgeClick}
              onCanvasClick={handleCanvasClick}
            />
          </Suspense>
        ) : null}
        {/* 全量分页加载进度：覆盖在当前视图上方，完成后自动切换 */}
        {fullLoading ? (
          <div className="graph-fullprogress" role="status">
            <Loader2 className="spin" size={16} />
            <span>正在加载全量图谱：{fullProgress.nodes} 实体 / {fullProgress.edges} 关系</span>
          </div>
        ) : null}
        {!loading && !initialLoading && !fullLoading && databases.length > 0 && baseData.nodes.length === 0 ? (
          <div className="graph-explore-hint">该知识库暂无可见图谱数据，可输入关键词尝试定位实体。</div>
        ) : null}
      </div>

      <GraphDetailPanel
        visible={detailOpen}
        type={detailType}
        item={detailItem}
        onClose={handleCanvasClick}
        onExpandNeighbors={(entityId) => void expandNeighbors(entityId)}
        loadEdgeDetail={loadEdgeDetail}
      />
    </main>
  );
}
