/**
 * 图谱实体类型（后端存储为英文）→ 中文展示名。
 * 供探索页/管理页/详情/画布统一使用，避免各处在英文与中文间不一致。
 */
const GRAPH_ENTITY_TYPE_ZH: Record<string, string> = {
  artifact: '藏品',
  concept: '概念',
  site: '项目',
  location: '地点',
  period: '时期',
  feature: '遗迹',
  phase: '阶段',
  person: '人物',
  organization: '机构',
  identifier: '编号',
  material: '材质',
  culture: '文化',
  claim: '论断',
  document: '文献',
  other: '其他',
};

export function zhEntityType(type?: string | null): string {
  const raw = String(type ?? '').trim();
  if (!raw) return '实体';

  if (/[\u4e00-\u9fff]/.test(raw)) return raw;
  return GRAPH_ENTITY_TYPE_ZH[raw.toLowerCase()] ?? raw;
}
