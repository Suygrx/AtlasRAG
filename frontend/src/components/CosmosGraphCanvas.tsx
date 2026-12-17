import { forwardRef, useEffect, useImperativeHandle, useMemo, useRef, useState, type ReactNode } from 'react';
import { Graph as CosmosGraph, type GraphConfig } from '@cosmos.gl/graph';
import { Eraser, Maximize2, ZoomIn, ZoomOut } from 'lucide-react';
import { zhEntityType } from '../graphType';
import {
  EDGE_LABEL_COLORS,
  NODE_LABEL_COLORS,
  assignComboCenters,
  hashString,
  hubGalaxyPositions,
  normalizeRelationZh,
  radialPositions,
  sunflowerOffset,
  type GraphDataInput,
  type GraphEdgeInput,
  type GraphNodeInput,
} from './graphVisual';


export type { GraphDataInput, GraphNodeInput, GraphEdgeInput } from './graphVisual';

/**
 * 通用知识图谱画布（cosmos.gl，WebGL/GPU 渲染）。
 * 面向万级实体全量展示：GPU 实例化绘制点线，主线程零整图重绘。
 * 交互与 G6 版 GraphCanvas 对齐：类型配色、度数尺寸、点击邻域高亮、
 * 悬停/枢纽标签、类型图例、工具栏（缩放/适应/清除高亮）、Esc 清除、双击居中。
 * 全部视图使用确定性布局（枢纽星系/径向/类型分区，黄金角螺旋铺开），
 * 布局稳定且零迭代开销；度数顶级实体以超大尺寸 + 常显标签突出。
 */

export type CosmosGraphCanvasHandle = {
  fitView: () => void;
  focusNode: (id: string) => void;
  clearFocus: () => void;
};

export type CosmosGraphCanvasProps = {
  graphData: GraphDataInput;
  /** 按度数缩放节点尺寸，凸显枢纽实体（默认开启；连通块总览等无边视图由后端度数驱动） */
  sizeByDegree?: boolean;
  /** 渲染完成后聚焦该节点（连通块入口种子 / typeahead 选中定位） */
  focusNodeId?: string;
  /** 聚焦模式：true=整图适配到屏幕范围并将目标节点平移居中（连通块入口）；
   * false=放大到目标节点的局部邻域（typeahead 选中定位）。默认 false */
  focusFitToView?: boolean;
  /** 显示全部节点名称（展开邻域等小规模视图；默认仅枢纽常显 + 悬停跟随） */
  showAllNodeLabels?: boolean;
  /** 显示全部边的关系名称标签（展开邻域等小规模视图，沿边中点定位） */
  showEdgeLabels?: boolean;
  /** 布局模式：auto=枢纽星系（度数枢纽居中、邻居领域聚集，无合格枢纽回退类型分区）；
   * radial=按权重（连通块规模）降序自中心向外的确定性径向布局（连通块总览） */
  layoutMode?: 'auto' | 'radial';
  /** 统计面板总数上下文：显示「当前/总数」（如总览代表节点 vs 整库实体、截断连通块） */
  totalNodes?: number;
  /** 统计面板关系总数上下文（与 totalNodes 同理） */
  totalEdges?: number;
  /** 关键词命中实体描边（搜索高亮） */
  highlightKeywords?: string[];
  top?: ReactNode;
  bottom?: ReactNode;
  children?: ReactNode;
  onNodeClick?: (nodeData: unknown) => void;
  /** 双击节点（总览模式由页面下钻连通块；其他模式页面可自行缩放居中） */
  onNodeDblClick?: (nodeData: unknown) => void;
  onEdgeClick?: (edgeData: unknown) => void;
  onCanvasClick?: () => void;
  onRendered?: () => void;
};


const LARGE_GRAPH_NODES = 2000;

const HUB_LABEL_COUNT = 20;

const HUB_LABEL_MIN_NODES = 60;


const FOCUS_LABEL_LIMIT = 150;

const MIN_ZOOM = 0.05;
const MAX_ZOOM = 20;
const ZOOM_STEP = 1.25;

const CONNECTION_HIGHLIGHT_COLOR = '#f59e0b';
const KEYWORD_OUTLINE_COLOR = '#ef4444';

function hexToRgba(hex: string, alpha = 1): [number, number, number, number] {
  const raw = hex.replace('#', '');
  const full = raw.length === 3 ? raw.split('').map((c) => c + c).join('') : raw;
  const value = Number.parseInt(full, 16);
  if (!Number.isFinite(value)) return [0.7, 0.7, 0.7, alpha];
  return [((value >> 16) & 255) / 255, ((value >> 8) & 255) / 255, (value & 255) / 255, alpha];
}

function getCSSVariable(name: string, fallback = ''): string {
  const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return value || fallback;
}

function getPaletteColor(label: string, colors: string[]): string {
  return colors[hashString(label) % colors.length];
}

function nodeColorOf(node: GraphNodeInput): string {
  return getPaletteColor(zhEntityType(node?.type) || '实体', NODE_LABEL_COLORS);
}

function edgeColorOf(edge: GraphEdgeInput): string {
  return getPaletteColor(edge?.type || 'RELATED_TO', EDGE_LABEL_COLORS);
}


function typePartitionPositions(nodes: GraphNodeInput[]): Float32Array {
  const positions = new Float32Array(nodes.length * 2);
  if (nodes.length === 0) return positions;

  const spacing = Math.max(4, 3600 / (2 * Math.sqrt(nodes.length)));
  const typeOf = (node: GraphNodeInput) => zhEntityType(node?.type) || '实体';
  const counts = new Map<string, number>();
  for (const node of nodes) {
    const type = typeOf(node);
    counts.set(type, (counts.get(type) ?? 0) + 1);
  }
  const radiusByKey = new Map<string, number>();
  for (const [type, count] of counts) {
    radiusByKey.set(type, spacing * Math.sqrt(Math.max(count - 1, 1)) + spacing * 2);
  }
  const centers = assignComboCenters([...counts.keys()].sort(), radiusByKey);
  const counters = new Map<string, number>();
  for (let i = 0; i < nodes.length; i += 1) {
    const type = typeOf(nodes[i]);
    const center = centers.get(type) ?? { x: 0, y: 0 };
    const index = counters.get(type) ?? 0;
    counters.set(type, index + 1);
    const offset = sunflowerOffset(index, spacing);
    positions[i * 2] = center.x + offset.x;
    positions[i * 2 + 1] = center.y + offset.y;
  }
  return positions;
}

type PreparedEdge = {
  edge: GraphEdgeInput;
  sourceIndex: number;
  targetIndex: number;
};

type PreparedData = {
  nodes: GraphNodeInput[];
  edges: PreparedEdge[];
  indexById: Map<string, number>;
  degrees: number[];
  positions: Float32Array;
  colors: Float32Array;
  sizes: Float32Array;
  links: Float32Array;
  linkColors: Float32Array;
  nodeColorById: Map<string, string>;
};

export const CosmosGraphCanvas = forwardRef<CosmosGraphCanvasHandle, CosmosGraphCanvasProps>(
  function CosmosGraphCanvas(
    {
      graphData,
      sizeByDegree = true,
      focusNodeId,
      focusFitToView = false,
      showAllNodeLabels = false,
      showEdgeLabels = false,
      layoutMode = 'auto',
      totalNodes,
      totalEdges,
      highlightKeywords = [],
      top,
      bottom,
      children,
      onNodeClick,
      onNodeDblClick,
      onEdgeClick,
      onCanvasClick,
      onRendered,
    },
    ref,
  ) {
    const containerRef = useRef<HTMLDivElement>(null);
    const graphRef = useRef<CosmosGraph | null>(null);
    const readyRef = useRef(false);
    const mountedRef = useRef(false);
    const propsRef = useRef({ sizeByDegree, focusNodeId, highlightKeywords });
    propsRef.current = { sizeByDegree, focusNodeId, highlightKeywords };
    const handlersRef = useRef({ onNodeClick, onNodeDblClick, onEdgeClick, onCanvasClick, onRendered });
    handlersRef.current = { onNodeClick, onNodeDblClick, onEdgeClick, onCanvasClick, onRendered };

    const dataRef = useRef<PreparedData | null>(null);

    const pendingApplyRef = useRef(false);

    const [hoverIndex, setHoverIndex] = useState(-1);

    const [hoverLinkIndex, setHoverLinkIndex] = useState(-1);


    const [focusIndex, setFocusIndex] = useState(-1);

    const focusIndexRef = useRef(-1);
    focusIndexRef.current = focusIndex;

    const showAllLinksRef = useRef(showEdgeLabels);
    showAllLinksRef.current = showEdgeLabels;

    const [hubIndices, setHubIndices] = useState<number[]>([]);

    const [zoomLevel, setZoomLevel] = useState(1);
    const zoomFrameRef = useRef(0);

    const labelElsRef = useRef(new Map<number, HTMLDivElement>());

    const edgeLabelElsRef = useRef(new Map<number, HTMLDivElement>());
    const labelRafRef = useRef(0);

    const [activeStatsPanel, setActiveStatsPanel] = useState<'node' | 'edge' | ''>('');

    const prepared = useMemo<PreparedData>(() => {
      const nodes = graphData?.nodes ?? [];
      const edges = graphData?.edges ?? [];
      const indexById = new Map<string, number>();
      nodes.forEach((node, i) => indexById.set(String(node.id), i));

      const degrees = new Array<number>(nodes.length).fill(0);
      nodes.forEach((node, i) => {
        degrees[i] = Number(node.degree ?? 0);
      });
      const validEdges: PreparedEdge[] = [];
      for (const edge of edges) {
        const s = indexById.get(String(edge.source_id));
        const t = indexById.get(String(edge.target_id));
        if (s === undefined || t === undefined) continue;
        validEdges.push({ edge, sourceIndex: s, targetIndex: t });
        degrees[s] += 1;
        degrees[t] += 1;
      }


      const radial = layoutMode === 'radial';
      const positions = radial
        ? radialPositions(nodes, degrees)
        : (hubGalaxyPositions(nodes, degrees, validEdges) ?? typePartitionPositions(nodes));
      const colors = new Float32Array(nodes.length * 4);
      const sizes = new Float32Array(nodes.length);
      const nodeColorById = new Map<string, string>();
      const isLarge = nodes.length > LARGE_GRAPH_NODES;
      const maxDegree = degrees.reduce((max, d) => Math.max(max, d), 0);

      const largeRank = isLarge
        ? new Map<number, number>(
            nodes
              .map((_, i) => i)
              .sort((a, b) => degrees[b] - degrees[a] || a - b)
              .map((index, rank) => [index, rank] as const),
          )
        : null;
      nodes.forEach((node, i) => {
        const color = nodeColorOf(node);
        nodeColorById.set(String(node.id), color);
        const [r, g, b, a] = hexToRgba(color, 0.92);
        colors[i * 4] = r;
        colors[i * 4 + 1] = g;
        colors[i * 4 + 2] = b;
        colors[i * 4 + 3] = a;
        if (isLarge) {


          const rank = largeRank?.get(i) ?? -1;
          if (!sizeByDegree) {
            sizes[i] = 4;
          } else if (rank >= 0 && rank < 3) {
            sizes[i] = 18;
          } else if (rank >= 3 && rank < 30) {
            sizes[i] = 14 - (rank - 3) * 0.15;
          } else {
            sizes[i] = 4 + Math.min(Math.sqrt(degrees[i] / Math.max(maxDegree, 1)) * 6, 6);
          }
        } else if (sizeByDegree) {
          sizes[i] = 8 + Math.min(Math.sqrt(degrees[i]) * 3, 16);
        } else {
          sizes[i] = 10;
        }
      });
      const links = new Float32Array(validEdges.length * 2);
      const linkColors = new Float32Array(validEdges.length * 4);
      const linkAlpha = isLarge ? 0.45 : 0.8;
      validEdges.forEach((preparedEdge, i) => {
        links[i * 2] = preparedEdge.sourceIndex;
        links[i * 2 + 1] = preparedEdge.targetIndex;
        const [r, g, b, a] = hexToRgba(edgeColorOf(preparedEdge.edge), linkAlpha);
        linkColors[i * 4] = r;
        linkColors[i * 4 + 1] = g;
        linkColors[i * 4 + 2] = b;
        linkColors[i * 4 + 3] = a;
      });
      return {
        nodes,
        edges: validEdges,
        indexById,
        degrees,
        positions,
        colors,
        sizes,
        links,
        linkColors,
        nodeColorById,
      };
    }, [graphData, sizeByDegree, layoutMode]);




    const applyLinkVisibility = (focusedIndex: number, showAll: boolean, repaint = true) => {
      const graph = graphRef.current;
      const data = dataRef.current;
      if (!graph || !data) return;
      if (showAll) {
        graph.setLinkColors(data.linkColors);
      } else {
        const colors = new Float32Array(data.linkColors);
        data.edges.forEach((preparedEdge, i) => {
          const connected =
            focusedIndex >= 0 &&
            (preparedEdge.sourceIndex === focusedIndex || preparedEdge.targetIndex === focusedIndex);
          if (!connected) colors[i * 4 + 3] = 0;
        });
        graph.setLinkColors(colors);
      }

      if (repaint) graph.render(undefined, 0);
    };

    const focusNeighborhood = (index: number) => {
      const graph = graphRef.current;
      const data = dataRef.current;
      if (!graph || !data || index < 0 || index >= data.nodes.length) return;
      const neighbors = graph.getNeighboringPointIndices(index);
      const linkIndices: number[] = [];
      data.edges.forEach((preparedEdge, i) => {
        if (preparedEdge.sourceIndex === index || preparedEdge.targetIndex === index) linkIndices.push(i);
      });
      graph.setConfigPartial({
        highlightedPointIndices: [index, ...neighbors],
        highlightedLinkIndices: linkIndices,
        focusedPointIndex: index,
      });
      setFocusIndex(index);

      applyLinkVisibility(index, showAllLinksRef.current);
    };

    const clearNeighborhood = () => {
      const graph = graphRef.current;
      if (!graph) return;
      graph.setConfigPartial({
        highlightedPointIndices: undefined,
        highlightedLinkIndices: undefined,
        focusedPointIndex: undefined,
      });
      setFocusIndex(-1);
      applyLinkVisibility(-1, showAllLinksRef.current);
    };

    const focusNodeById = (id: string) => {
      const data = dataRef.current;
      if (!data) return;
      const index = data.indexById.get(String(id));
      if (index === undefined) return;
      focusNeighborhood(index);
      graphRef.current?.zoomToPointByIndex(index, 600, 3, true, false);
    };


    const fitCenterOnNode = (id: string) => {
      const data = dataRef.current;
      const graph = graphRef.current;
      if (!data || !graph) return;
      const index = data.indexById.get(String(id));
      if (index === undefined) return;
      focusNeighborhood(index);
      graph.fitView(0, 0.12, false);


      window.setTimeout(() => {
        const current = graphRef.current;
        if (!current || current !== graph) return;
        current.zoomToPointByIndex(index, 500, current.getZoomLevel(), true, false);
      }, 60);
    };

    const applyData = () => {
      const graph = graphRef.current;
      if (!graph || !readyRef.current || !mountedRef.current) return;
      dataRef.current = prepared;

      graph.setConfigPartial({
        highlightedPointIndices: undefined,
        highlightedLinkIndices: undefined,
        focusedPointIndex: undefined,
        outlinedPointIndices: undefined,
      });
      setFocusIndex(-1);
      graph.setPointPositions(prepared.positions);
      graph.setPointColors(prepared.colors);
      graph.setPointSizes(prepared.sizes);
      graph.setLinks(prepared.links);

      applyLinkVisibility(-1, showAllLinksRef.current, false);

      graph.render(0);

      window.setTimeout(() => {
        if (graphRef.current !== graph || dataRef.current !== prepared) return;
        graph.fitView(400, 0.08, false);
        handlersRef.current.onRendered?.();
      }, 60);

      if (prepared.nodes.length >= HUB_LABEL_MIN_NODES) {
        const order = prepared.nodes
          .map((_, i) => i)
          .sort((a, b) => prepared.degrees[b] - prepared.degrees[a])
          .slice(0, HUB_LABEL_COUNT);
        setHubIndices(order);
      } else {
        setHubIndices([]);
      }
    };

    useEffect(() => {
      mountedRef.current = true;
      const container = containerRef.current;
      if (!container) return;
      const zoomUpdate = (k: number) => {
        if (zoomFrameRef.current) return;
        zoomFrameRef.current = requestAnimationFrame(() => {
          zoomFrameRef.current = 0;
          setZoomLevel((prev) => (Math.abs(prev - k) > 0.005 ? k : prev));
        });
      };
      const config: GraphConfig = {
        backgroundColor: getCSSVariable('--graph-bg-container', '#ffffff') || '#ffffff',
        onPointClick: (index, _position, event) => {
          const data = dataRef.current;
          if (!data) return;
          const node = data.nodes[index];
          if (!node) return;

          if ((event as MouseEvent).detail === 2) {
            handlersRef.current.onNodeDblClick?.({
              id: String(node.id),
              data: { label: node.name, original: (node as { original?: unknown }).original ?? node },
            });
            return;
          }
          focusNeighborhood(index);
          handlersRef.current.onNodeClick?.({
            id: String(node.id),
            data: { label: node.name, original: (node as { original?: unknown }).original ?? node },
          });
        },
        onLinkClick: (linkIndex) => {
          const data = dataRef.current;
          const preparedEdge = data?.edges[linkIndex];
          if (!preparedEdge) return;

          if (!showAllLinksRef.current) {
            const fi = focusIndexRef.current;
            if (fi < 0 || (preparedEdge.sourceIndex !== fi && preparedEdge.targetIndex !== fi)) return;
          }
          handlersRef.current.onEdgeClick?.({
            id: String(preparedEdge.edge.id),
            data: {
              label: normalizeRelationZh(preparedEdge.edge.type ?? ''),
              original: (preparedEdge.edge as { original?: unknown }).original ?? preparedEdge.edge,
            },
          });
        },
        onBackgroundClick: () => {
          clearNeighborhood();
          handlersRef.current.onCanvasClick?.();
        },
        onPointMouseOver: (index) => setHoverIndex(index),
        onPointMouseOut: () => setHoverIndex(-1),
        onLinkMouseOver: (linkIndex) => {

          const edge = dataRef.current?.edges[linkIndex];
          if (!edge) return;
          if (!showAllLinksRef.current) {
            const fi = focusIndexRef.current;
            if (fi < 0 || (edge.sourceIndex !== fi && edge.targetIndex !== fi)) return;
          }
          setHoverLinkIndex(linkIndex);
        },
        onLinkMouseOut: () => setHoverLinkIndex(-1),
        onZoom: (event) => zoomUpdate((event as { transform?: { k?: number } }).transform?.k ?? 1),

        pointDefaultSize: 6,
        pointOpacity: 1,
        pointGreyoutOpacity: 0.08,
        linkGreyoutOpacity: 0.04,
        linkDefaultWidth: 1.5,
        linkOpacity: 1,
        renderHoveredPointRing: true,
        hoveredPointRingColor: '#44403c',
        focusedPointRingColor: CONNECTION_HIGHLIGHT_COLOR,
        outlinedPointRingColor: KEYWORD_OUTLINE_COLOR,

        enableZoom: true,
        enableDrag: false,
        pixelRatio: Math.min(window.devicePixelRatio || 1, 2),

        enableSimulation: false,
      };
      let graph: CosmosGraph | null = null;
      try {
        graph = new CosmosGraph(container, config);
        graphRef.current = graph;
        void graph.ready.then(() => {
          if (graphRef.current !== graph || !mountedRef.current) return;
          readyRef.current = true;
          if (pendingApplyRef.current) {
            pendingApplyRef.current = false;
            applyData();
          }
        });
      } catch (err) {

        console.warn('知识图谱 GPU 画布初始化失败:', err);
        graphRef.current = null;
      }
      return () => {
        mountedRef.current = false;
        readyRef.current = false;
        graphRef.current = null;
        pendingApplyRef.current = false;
        try {
          graph?.destroy();
        } catch {

        }
        if (zoomFrameRef.current) {
          cancelAnimationFrame(zoomFrameRef.current);
          zoomFrameRef.current = 0;
        }
      };

    }, []);

    useEffect(() => {
      if (prepared.nodes.length === 0) {
        dataRef.current = prepared;
        setHubIndices([]);
        return;
      }
      if (!readyRef.current) {
        pendingApplyRef.current = true;
        return;
      }
      applyData();


    }, [prepared]);

    useEffect(() => {
      if (!focusNodeId || !readyRef.current) return;


      const timer = window.setTimeout(
        () => (focusFitToView ? fitCenterOnNode(focusNodeId) : focusNodeById(focusNodeId)),
        focusFitToView ? 800 : 400,
      );
      return () => window.clearTimeout(timer);


    }, [focusNodeId, focusFitToView, prepared]);

    useEffect(() => {
      const graph = graphRef.current;
      const data = dataRef.current;
      if (!graph || !readyRef.current || !data) return;
      const keywords = (highlightKeywords ?? []).map((k) => k.trim().toLowerCase()).filter(Boolean);
      if (keywords.length === 0) {
        graph.setConfigPartial({ outlinedPointIndices: undefined });
        return;
      }
      const outlined: number[] = [];
      data.nodes.forEach((node, i) => {
        const name = String(node.name ?? '').toLowerCase();
        if (keywords.some((k) => name.includes(k))) outlined.push(i);
      });
      graph.setConfigPartial({
        outlinedPointIndices: outlined.length > 0 ? outlined : undefined,
        outlinedPointRingColor: KEYWORD_OUTLINE_COLOR,
      });
    }, [highlightKeywords, prepared]);




    const labelItems = useMemo(() => {

      if (showAllNodeLabels) {
        return prepared.nodes.map((_, index) => ({ index, kind: 'all' as const }));
      }
      if (focusIndex >= 0) {
        const neighborSet = new Set<number>();
        for (const preparedEdge of prepared.edges) {
          if (preparedEdge.sourceIndex === focusIndex) neighborSet.add(preparedEdge.targetIndex);
          else if (preparedEdge.targetIndex === focusIndex) neighborSet.add(preparedEdge.sourceIndex);
        }
        if (neighborSet.size > 0) {
          const items: Array<{ index: number; kind: 'hub' | 'hover' }> = [
            { index: focusIndex, kind: 'hub' },
          ];
          for (const index of neighborSet) {
            if (items.length >= 1 + FOCUS_LABEL_LIMIT) break;
            items.push({ index, kind: 'hub' });
          }
          if (hoverIndex >= 0 && hoverIndex !== focusIndex && !neighborSet.has(hoverIndex)) {
            items.push({ index: hoverIndex, kind: 'hover' });
          }
          return items;
        }
      }
      const items: Array<{ index: number; kind: 'hub' | 'hover' }> = hubIndices.map((index) => ({
        index,
        kind: 'hub' as const,
      }));
      if (hoverIndex >= 0 && !hubIndices.includes(hoverIndex)) {
        items.push({ index: hoverIndex, kind: 'hover' });
      }
      return items;
    }, [showAllNodeLabels, prepared, hubIndices, hoverIndex, focusIndex]);


    const edgeLabelIndices = useMemo(() => {
      if (showEdgeLabels) return prepared.edges.map((_, i) => i);
      if (hoverLinkIndex >= 0 && focusIndex >= 0) {
        const hovered = prepared.edges[hoverLinkIndex];
        if (hovered && (hovered.sourceIndex === focusIndex || hovered.targetIndex === focusIndex)) {
          return [hoverLinkIndex];
        }
      }
      return [];
    }, [showEdgeLabels, prepared, hoverLinkIndex, focusIndex]);


    useEffect(() => {
      const graph = graphRef.current;
      if (!graph || !readyRef.current) return;
      const indices = labelItems.map((item) => item.index);
      for (const i of edgeLabelIndices) {
        const edge = prepared.edges[i];
        if (!edge) continue;
        indices.push(edge.sourceIndex, edge.targetIndex);
      }
      graph.trackPointPositionsByIndices(indices);
      if (labelItems.length === 0) labelElsRef.current.clear();
      if (edgeLabelIndices.length === 0) edgeLabelElsRef.current.clear();
    }, [labelItems, edgeLabelIndices, prepared]);


    useEffect(() => {
      const tick = () => {
        labelRafRef.current = requestAnimationFrame(tick);
        const graph = graphRef.current;
        if (!graph || !readyRef.current) return;
        const data = dataRef.current;
        if (labelElsRef.current.size === 0 && edgeLabelElsRef.current.size === 0) return;
        const positions = graph.getTrackedPointPositionsMap();
        for (const [index, el] of labelElsRef.current) {
          const pos = positions.get(index);
          if (!pos) {
            el.style.display = 'none';
            continue;
          }
          const [sx, sy] = graph.spaceToScreenPosition(pos);
          el.style.display = 'block';
          el.style.transform = `translate(-50%, -100%) translate(${sx}px, ${sy - 8}px)`;
        }
        if (data) {
          for (const [linkIndex, el] of edgeLabelElsRef.current) {
            const preparedEdge = data.edges[linkIndex];
            const src = preparedEdge ? positions.get(preparedEdge.sourceIndex) : undefined;
            const dst = preparedEdge ? positions.get(preparedEdge.targetIndex) : undefined;
            if (!src || !dst) {
              el.style.display = 'none';
              continue;
            }
            const [sx1, sy1] = graph.spaceToScreenPosition(src);
            const [sx2, sy2] = graph.spaceToScreenPosition(dst);
            el.style.display = 'block';
            el.style.transform = `translate(-50%, -50%) translate(${(sx1 + sx2) / 2}px, ${(sy1 + sy2) / 2}px)`;
          }
        }
      };
      labelRafRef.current = requestAnimationFrame(tick);
      return () => {
        if (labelRafRef.current) cancelAnimationFrame(labelRafRef.current);
        labelRafRef.current = 0;
      };
    }, []);

    useEffect(() => {
      const handleKeyDown = (event: KeyboardEvent) => {
        if (event.key !== 'Escape') return;
        const target = event.target as HTMLElement | null;
        if (
          target &&
          (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT' || target.isContentEditable)
        ) {
          return;
        }
        clearNeighborhood();
      };
      window.addEventListener('keydown', handleKeyDown);
      return () => window.removeEventListener('keydown', handleKeyDown);
    }, []);

    useImperativeHandle(ref, () => ({
      fitView: () => graphRef.current?.fitView(300, 0.08, false),
      focusNode: (id: string) => focusNodeById(id),
      clearFocus: () => clearNeighborhood(),
    }));

    const handleZoomIn = () => {
      const graph = graphRef.current;
      if (!graph) return;
      graph.zoom(Math.min((graph.getZoomLevel() || 1) * ZOOM_STEP, MAX_ZOOM), 200, false);
    };
    const handleZoomOut = () => {
      const graph = graphRef.current;
      if (!graph) return;
      graph.zoom(Math.max((graph.getZoomLevel() || 1) / ZOOM_STEP, MIN_ZOOM), 200, false);
    };
    const handleZoomReset = () => graphRef.current?.setZoomLevel(1, 200, false);
    const handleFitView = () => graphRef.current?.fitView(300, 0.08, false);
    const handleClearHighlight = () => {
      clearNeighborhood();
      graphRef.current?.setConfigPartial({ outlinedPointIndices: undefined });
    };

    const nodeTypeStats = useMemo(() => {
      const counts = new Map<string, { count: number; color: string }>();
      for (const node of prepared.nodes) {
        const type = zhEntityType(node?.type) || '实体';
        const entry = counts.get(type);
        if (entry) entry.count += 1;
        else counts.set(type, { count: 1, color: nodeColorOf(node) });
      }
      return Array.from(counts, ([name, { count, color }]) => ({ name, count, color })).sort(
        (a, b) => b.count - a.count || a.name.localeCompare(b.name),
      );
    }, [prepared]);

    const edgeTypeStats = useMemo(() => {
      const counts = new Map<string, { count: number; color: string }>();
      for (const { edge } of prepared.edges) {
        const type = normalizeRelationZh(edge?.type ?? '');
        const entry = counts.get(type);
        if (entry) entry.count += 1;
        else counts.set(type, { count: 1, color: edgeColorOf(edge) });
      }
      return Array.from(counts, ([name, { count, color }]) => ({ name, count, color })).sort(
        (a, b) => b.count - a.count || a.name.localeCompare(b.name),
      );
    }, [prepared]);

    const activeTypeStats = activeStatsPanel === 'node' ? nodeTypeStats : edgeTypeStats;
    const hasNodes = prepared.nodes.length > 0;

    return (
      <div className="graph-canvas-container">
        <div
          className="graph-canvas"
          ref={containerRef}
          style={{ display: hasNodes ? 'block' : 'none' }}
        />
        {/* 标签层：悬停跟随 + 枢纽常显（absolute 定位，rAF 更新坐标） */}
        <div className="cosmos-label-layer" aria-hidden="true">
          {labelItems.map((item) => {
            const node = prepared.nodes[item.index];
            if (!node) return null;
            return (
              <div
                key={`${item.kind}-${item.index}`}
                ref={(el) => {
                  if (el) labelElsRef.current.set(item.index, el);
                  else labelElsRef.current.delete(item.index);
                }}
                className={`cosmos-node-label ${item.kind === 'hover' ? 'hover' : 'hub'}`}
                style={{ color: prepared.nodeColorById.get(String(node.id)) ?? '#57534e' }}
              >
                {node.name}
              </div>
            );
          })}
          {edgeLabelIndices.map((linkIndex) => {
            const preparedEdge = prepared.edges[linkIndex];
            if (!preparedEdge) return null;
            const relation = normalizeRelationZh(preparedEdge.edge.type ?? '');
            if (!relation) return null;
            return (
              <div
                key={`edge-${linkIndex}`}
                ref={(el) => {
                  if (el) edgeLabelElsRef.current.set(linkIndex, el);
                  else edgeLabelElsRef.current.delete(linkIndex);
                }}
                className="cosmos-edge-label"
              >
                {relation}
              </div>
            );
          })}
        </div>
        <div className="slots">
          {top ? <div className="overlay top">{top}</div> : null}
          <div className="canvas-content">{children}</div>
          {hasNodes ? (
            <div className="graph-stats-wrapper">
              {activeStatsPanel ? (
                <div className="floating-panel type-stats-card">
                  <div className="panel-header">
                    <span className="panel-title">{activeStatsPanel === 'node' ? '实体类型' : '关系类型'}</span>
                  </div>
                  <div className="panel-body">
                    <div className="type-stats-list">
                      {activeTypeStats.map((item) => (
                        <div key={item.name} className="type-stats-row" title={`${item.name}: ${item.count}`}>
                          <span className="type-color" style={{ backgroundColor: item.color }} />
                          <span className="type-name">{item.name}</span>
                          <span className="type-count">{item.count}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              ) : null}
              <div className="floating-panel graph-stats-panel">
                <button
                  type="button"
                  className={activeStatsPanel === 'node' ? 'stat-item active' : 'stat-item'}
                  title={
                    totalNodes != null && totalNodes > prepared.nodes.length
                      ? `当前展示 ${prepared.nodes.length} / 共 ${totalNodes}（超限时按度数保留连接最多的实体）`
                      : `实体 ${prepared.nodes.length}`
                  }
                  onClick={() => setActiveStatsPanel((value) => (value === 'node' ? '' : 'node'))}
                >
                  <span className="stat-label">实体</span>
                  <span className="stat-value">
                    {prepared.nodes.length}
                    {totalNodes != null && totalNodes > prepared.nodes.length ? `/${totalNodes}` : ''}
                  </span>
                </button>
                <button
                  type="button"
                  className={activeStatsPanel === 'edge' ? 'stat-item active' : 'stat-item'}
                  title={
                    totalEdges != null && totalEdges > prepared.edges.length
                      ? `当前展示 ${prepared.edges.length} / 共 ${totalEdges}`
                      : `关系 ${prepared.edges.length}`
                  }
                  onClick={() => setActiveStatsPanel((value) => (value === 'edge' ? '' : 'edge'))}
                >
                  <span className="stat-label">关系</span>
                  <span className="stat-value">
                    {prepared.edges.length}
                    {totalEdges != null && totalEdges > prepared.edges.length ? `/${totalEdges}` : ''}
                  </span>
                </button>
              </div>
            </div>
          ) : null}
          {hasNodes ? (
            <div className="graph-toolbar-wrapper">
              <div className="floating-panel graph-zoom-toolbar" role="toolbar" aria-label="图谱视图控制">
                <button
                  type="button"
                  className="graph-tool-btn"
                  title="放大"
                  aria-label="放大"
                  disabled={zoomLevel >= MAX_ZOOM}
                  onClick={handleZoomIn}
                >
                  <ZoomIn size={15} />
                </button>
                <button
                  type="button"
                  className="graph-tool-btn graph-zoom-value"
                  title="重置缩放为 100%"
                  onClick={handleZoomReset}
                >
                  {Math.round(zoomLevel * 100)}%
                </button>
                <button
                  type="button"
                  className="graph-tool-btn"
                  title="缩小"
                  aria-label="缩小"
                  disabled={zoomLevel <= MIN_ZOOM}
                  onClick={handleZoomOut}
                >
                  <ZoomOut size={15} />
                </button>
                <div className="graph-tool-divider" />
                <button type="button" className="graph-tool-btn" title="适应画布" onClick={handleFitView}>
                  <Maximize2 size={14} />
                </button>
                <button type="button" className="graph-tool-btn" title="清除高亮（Esc）" onClick={handleClearHighlight}>
                  <Eraser size={14} />
                </button>
              </div>
            </div>
          ) : null}
          {bottom ? <div className="overlay bottom">{bottom}</div> : null}
        </div>
      </div>
    );
  },
);

export default CosmosGraphCanvas;
