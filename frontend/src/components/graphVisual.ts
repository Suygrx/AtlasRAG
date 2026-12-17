/**
 * 知识图谱可视化共享工具（与渲染引擎解耦）。
 * 类型定义、类型配色、关系汉化、确定性布局与设备判定在此唯一维护，
 * 供页面与 GPU 渲染引擎（CosmosGraphCanvas）共同引用；
 * 引擎模块本身由页面按需懒加载，此文件保持零重依赖。
 */

export type GraphNodeInput = {
  id: string;
  name: string;
  type?: string;
  /** 外部度数：无边视图（连通块总览）由后端提供代表节点真实度数，用于尺寸与枢纽判定 */
  degree?: number;
  /** 径向布局权重（连通块总览=所在连通块规模）：越大越靠近中心 */
  weight?: number;
  properties?: Record<string, unknown>;
  original?: unknown;
};

export type GraphEdgeInput = {
  id: string;
  source_id: string;
  target_id: string;
  type?: string;
  properties?: Record<string, unknown>;
  original?: unknown;
};

export type GraphDataInput = {
  nodes: GraphNodeInput[];
  edges: GraphEdgeInput[];
};

export const NODE_LABEL_COLORS = [
  '#3996ae', '#5ad8a6', '#f6bd16', '#f27c7c', '#9581cc',
  '#6dc8ec', '#ff9d4d', '#92d050', '#e885ba',
];
export const EDGE_LABEL_COLORS = [
  '#99add1', '#3996ae', '#13c2c2', '#faad14', '#f27c7c',
  '#9581cc', '#52c41a', '#ff9d4d',
];



export const MAX_RENDER_NODES_DESKTOP = 1000;
export const MAX_RENDER_NODES_MOBILE = 100;

export function getMaxRenderNodes(): number {
  if (typeof window === 'undefined') return MAX_RENDER_NODES_DESKTOP;
  const coarse = window.matchMedia?.('(pointer: coarse)')?.matches ?? false;
  return coarse || window.innerWidth <= 960 ? MAX_RENDER_NODES_MOBILE : MAX_RENDER_NODES_DESKTOP;
}

export function isDesktopGraphDevice(): boolean {
  if (typeof window === 'undefined') return true;
  const coarse = window.matchMedia?.('(pointer: coarse)')?.matches ?? false;
  return !coarse && window.innerWidth > 960;
}

const RELATION_ZH_MAP: Record<string, string> = {
  RELATED_TO: '相关',
  FOUND_IN: '发现于',
  EXCAVATED_AT: '发现于',
  DISCOVERED_AT: '发现于',
  BELONGS_TO: '属于',
  BELONGS_TO_PERIOD: '属于',
  PART_OF: '属于',
  HAS_PART: '包含',
  LOCATED_IN: '位于',
  APPEARS_IN: '出现于',
  MENTIONS: '提及',
  MENTIONED_IN: '提及于',
  CITED_IN: '引用于',
  HAS_EVIDENCE: '有证据',
  USED_FOR: '用于',
  MADE_OF: '由…制成',
  HAS_ATTRIBUTE: '具有属性',
  SAME_AS: '等同于',
  PRECEDES: '早于',
  FOLLOWS: '晚于',
  BUILT_IN: '建于',
  IN_PERIOD: '处于',
  OCCUPIED_BY: '被占据',
};

export function normalizeRelationZh(value: string): string {
  const raw = String(value ?? '').trim();
  if (!raw) return '相关';

  if (/[\u4e00-\u9fff]/.test(raw)) return raw;
  const key = raw
    .replace(/[^a-z0-9_\u4e00-\u9fff]+/gi, '_')
    .replace(/^_+|_+$/g, '')
    .toUpperCase();
  return RELATION_ZH_MAP[key] || '相关';
}

export function hashString(value: string): number {
  let hash = 0;
  for (let i = 0; i < value.length; i += 1) {
    hash = (hash << 5) - hash + value.charCodeAt(i);
    hash |= 0;
  }
  return Math.abs(hash);
}




const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));

const COMBO_GAP = 140;

export function sunflowerOffset(index: number, spacing: number): { x: number; y: number } {
  const angle = index * GOLDEN_ANGLE;
  const radius = spacing * Math.sqrt(index);
  return {
    x: Math.round(radius * Math.cos(angle)),
    y: Math.round(radius * Math.sin(angle)),
  };
}


export function assignComboCenters(
  keys: string[],
  radiusByKey: Map<string, number>,
): Map<string, { x: number; y: number }> {
  const centers = new Map<string, { x: number; y: number }>();
  if (keys.length === 0) return centers;
  if (keys.length === 1) {
    centers.set(keys[0], { x: 0, y: 0 });
    return centers;
  }
  const maxRadius = Math.max(...keys.map((key) => radiusByKey.get(key) ?? 0));
  const minAdjacent = 2 * maxRadius + COMBO_GAP;
  const ringRadius = Math.max(
    minAdjacent / (2 * Math.sin(Math.PI / keys.length)),
    maxRadius + COMBO_GAP,
  );
  keys.forEach((key, i) => {
    const angle = (2 * Math.PI * i) / keys.length - Math.PI / 2;
    centers.set(key, {
      x: Math.round(ringRadius * Math.cos(angle)),
      y: Math.round(ringRadius * Math.sin(angle)),
    });
  });
  return centers;
}



const TARGET_GRAPH_RADIUS = 1800;

function clampPositionsRadius(positions: Float32Array): Float32Array {
  let maxRadius = 0;
  for (let i = 0; i < positions.length; i += 2) {
    const radius = Math.hypot(positions[i], positions[i + 1]);
    if (radius > maxRadius) maxRadius = radius;
  }
  if (maxRadius > TARGET_GRAPH_RADIUS) {
    const scale = TARGET_GRAPH_RADIUS / maxRadius;
    for (let i = 0; i < positions.length; i += 1) positions[i] *= scale;
  }
  return positions;
}




const RADIAL_SPACING = 56;

export function radialPositions(nodes: GraphNodeInput[], degrees: number[]): Float32Array {
  const positions = new Float32Array(nodes.length * 2);
  if (nodes.length === 0) return positions;
  const weightOf = (i: number) => Number(nodes[i].weight ?? degrees[i] ?? 0);
  const order = nodes.map((_, i) => i).sort((a, b) => weightOf(b) - weightOf(a) || a - b);
  order.forEach((nodeIndex, spiralIndex) => {
    const offset = sunflowerOffset(spiralIndex, RADIAL_SPACING);
    positions[nodeIndex * 2] = offset.x;
    positions[nodeIndex * 2 + 1] = offset.y;
  });
  return clampPositionsRadius(positions);
}







const HUB_MIN_DEGREE = 2;
const HUB_COUNT_MIN = 8;
const HUB_COUNT_MAX = 128;

export function hubGalaxyPositions(
  nodes: GraphNodeInput[],
  degrees: number[],
  links: Array<{ sourceIndex: number; targetIndex: number }>,
): Float32Array | null {
  const n = nodes.length;
  if (n === 0 || links.length === 0) return null;

  const adjCount = new Uint32Array(n);
  for (const link of links) {
    adjCount[link.sourceIndex] += 1;
    adjCount[link.targetIndex] += 1;
  }
  const offsets = new Uint32Array(n + 1);
  for (let i = 0; i < n; i += 1) offsets[i + 1] = offsets[i] + adjCount[i];
  const adjacency = new Int32Array(offsets[n]);
  const cursor = Uint32Array.from(offsets.subarray(0, n));
  for (const link of links) {
    adjacency[cursor[link.sourceIndex]] = link.targetIndex;
    cursor[link.sourceIndex] += 1;
    adjacency[cursor[link.targetIndex]] = link.sourceIndex;
    cursor[link.targetIndex] += 1;
  }

  const candidates: number[] = [];
  for (let i = 0; i < n; i += 1) {
    if (degrees[i] >= HUB_MIN_DEGREE) candidates.push(i);
  }
  if (candidates.length === 0) return null;
  candidates.sort((a, b) => degrees[b] - degrees[a] || a - b);
  const hubCount = Math.min(
    Math.max(Math.round(Math.sqrt(n) / 2), HUB_COUNT_MIN),
    HUB_COUNT_MAX,
    candidates.length,
  );


  const owner = new Int32Array(n).fill(-1);
  const queue = new Int32Array(n);
  const hubSeeds: number[] = [];
  const territoryMembers: number[][] = [];
  const enqueueTerritory = (seed: number) => {
    const territoryIndex = hubSeeds.length;
    hubSeeds.push(seed);
    territoryMembers.push([]);
    owner[seed] = seed;
    let head = 0;
    let tail = 0;
    queue[tail++] = seed;
    while (head < tail) {
      const u = queue[head++];
      if (u !== seed) territoryMembers[territoryIndex].push(u);
      for (let p = offsets[u]; p < offsets[u + 1]; p += 1) {
        const v = adjacency[p];
        if (owner[v] === -1) {
          owner[v] = seed;
          queue[tail++] = v;
        }
      }
    }
  };
  for (let i = 0; i < hubCount; i += 1) enqueueTerritory(candidates[i]);

  for (let i = hubCount; i < candidates.length; i += 1) {
    if (owner[candidates[i]] === -1) enqueueTerritory(candidates[i]);
  }

  for (let i = 0; i < n; i += 1) {
    if (owner[i] === -1 && adjCount[i] > 0) enqueueTerritory(i);
  }

  const isolated: number[] = [];
  for (let i = 0; i < n; i += 1) {
    if (owner[i] === -1) isolated.push(i);
  }


  const spacing = Math.max(4, 3600 / (2 * Math.sqrt(n)));
  const gap = Math.max(56, spacing * 3);
  type Territory = { seed: number; members: number[]; size: number; radius: number };
  const territories: Territory[] = hubSeeds.map((seed, i) => {
    const size = 1 + territoryMembers[i].length;
    return {
      seed,
      members: territoryMembers[i],
      size,
      radius: spacing * Math.sqrt(Math.max(size - 1, 1)) + spacing * 2.5,
    };
  });
  territories.sort((a, b) => b.size - a.size || a.seed - b.seed);

  const positions = new Float32Array(n * 2);
  const placeTerritory = (territory: Territory, cx: number, cy: number) => {

    positions[territory.seed * 2] = cx;
    positions[territory.seed * 2 + 1] = cy;
    territory.members.forEach((member, j) => {
      const offset = sunflowerOffset(j + 1, spacing);
      positions[member * 2] = cx + offset.x;
      positions[member * 2 + 1] = cy + offset.y;
    });
  };

  placeTerritory(territories[0], 0, 0);
  let innerEdge = territories[0].radius + gap;
  let ring = 1;
  let next = 1;
  while (next < territories.length) {

    const taken: Territory[] = [];
    let maxRadius = 0;
    let arc = 0;
    while (next < territories.length) {
      const t = territories[next];
      const newMax = Math.max(maxRadius, t.radius);
      const candArc = arc + (taken.length > 0 ? gap : 0) + 2 * t.radius;
      if (taken.length === 0 || candArc <= 2 * Math.PI * (innerEdge + newMax)) {
        taken.push(t);
        maxRadius = newMax;
        arc = candArc;
        next += 1;
      } else {
        break;
      }
    }
    const ringDistance = innerEdge + maxRadius;
    const startAngle = ring * GOLDEN_ANGLE;
    const weights = taken.map((t) => 2 * t.radius + gap);
    const totalWeight = weights.reduce((sum, w) => sum + w, 0);
    let acc = 0;
    taken.forEach((t, j) => {
      const angle = startAngle + ((acc + weights[j] / 2) * 2 * Math.PI) / totalWeight;
      acc += weights[j];
      placeTerritory(
        t,
        Math.round(ringDistance * Math.cos(angle)),
        Math.round(ringDistance * Math.sin(angle)),
      );
    });
    innerEdge = ringDistance + maxRadius + gap;
    ring += 1;
  }

  if (isolated.length > 0) {
    const baseIndex = Math.ceil((innerEdge / spacing) ** 2);
    isolated.forEach((nodeIndex, j) => {
      const offset = sunflowerOffset(baseIndex + j, spacing);
      positions[nodeIndex * 2] = offset.x;
      positions[nodeIndex * 2 + 1] = offset.y;
    });
  }
  return clampPositionsRadius(positions);
}
