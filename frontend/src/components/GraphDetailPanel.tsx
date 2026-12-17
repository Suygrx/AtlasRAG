import { useEffect, useMemo, useState } from 'react';
import { zhEntityType } from '../graphType';
import { GitBranch, X } from 'lucide-react';

/**
 * 图谱节点/边详情抽屉。移植自 Yuxi 项目的 GraphDetailPanel.vue。
 * item 为 G6 节点/边数据：{ id, data: { label, original, ... } }，
 * original 为调用方映射时挂载的原始业务对象（GraphEntity / GraphTriple）。
 * 子图载荷为轻量三元组（无 content/evidence）时，通过 loadEdgeDetail 按需加载完整详情。
 */

export type GraphDetailItem = {
  id: string;
  data?: {
    label?: string;
    original?: unknown;
    [key: string]: unknown;
  };
};

export type GraphDetailPanelProps = {
  visible: boolean;
  type: 'node' | 'edge' | null;
  item: GraphDetailItem | null;
  onClose: () => void;
  onExpandNeighbors?: (entityId: string) => void;
  /** 边详情按需加载：子图轻量载荷不含 content/evidence 时由调用方提供 */
  loadEdgeDetail?: (tripleId: string) => Promise<Record<string, unknown> | null>;
};

const TRUNCATE_LIMIT = 100;

type Row = { label: string; value: unknown };

function TruncatedText({ text }: { text: string }) {
  if (text.length <= TRUNCATE_LIMIT) {
    return <span className="graph-detail-value-text">{text}</span>;
  }
  return (
    <details className="graph-detail-expand">
      <summary>展开全文（{text.length} 字）</summary>
      <span className="graph-detail-value-text">{text}</span>
    </details>
  );
}

function DetailRow({ label, value }: Row) {
  if (value === null || value === undefined || value === '') return null;
  return (
    <div className="graph-detail-row">
      <span className="graph-detail-label">{label}</span>
      <span className="graph-detail-value">
        {typeof value === 'object' ? (
          <pre className="graph-detail-pre">{JSON.stringify(value, null, 2)}</pre>
        ) : (
          <TruncatedText text={String(value)} />
        )}
      </span>
    </div>
  );
}

/** 轻量载荷判断：子图 slim 边不带 content/evidence 字段，需要按需补载 */
function isSlimEdge(original: Record<string, unknown> | null): boolean {
  if (!original) return false;
  return original.content === undefined && original.evidence === undefined;
}

export default function GraphDetailPanel({ visible, type, item, onClose, onExpandNeighbors, loadEdgeDetail }: GraphDetailPanelProps) {
  const original = useMemo(() => (item?.data?.original ?? null) as Record<string, unknown> | null, [item]);
  const [edgeDetail, setEdgeDetail] = useState<Record<string, unknown> | null>(null);
  const [edgeDetailLoading, setEdgeDetailLoading] = useState(false);
  const [edgeDetailError, setEdgeDetailError] = useState('');

  useEffect(() => {
    setEdgeDetail(null);
    setEdgeDetailError('');
    if (!visible || type !== 'edge' || !item) return;
    const tripleId = String(item.id ?? '');
    if (!tripleId || !loadEdgeDetail || !isSlimEdge(original)) return;
    let cancelled = false;
    setEdgeDetailLoading(true);
    loadEdgeDetail(tripleId)
      .then((detail) => {
        if (!cancelled) setEdgeDetail(detail ?? null);
      })
      .catch(() => {
        if (!cancelled) setEdgeDetailError('详情加载失败，请重试');
      })
      .finally(() => {
        if (!cancelled) setEdgeDetailLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [visible, type, item, original, loadEdgeDetail]);

  if (!visible || !item || !type) return null;

  const isNode = type === 'node';
  const label = item.data?.label ?? item.id;

  const edgeSource = (original && (edgeDetail ?? original)) as Record<string, unknown> | null;

  const rows: Row[] = [];
  let entityId = '';
  if (isNode && original) {
    entityId = String(original.entity_id ?? item.id);
    rows.push(
      { label: '名称', value: original.name ?? label },
      { label: '实体 ID', value: entityId },
      { label: '类型', value: original.label ? zhEntityType(String(original.label)) : '实体' },
      { label: '别名', value: Array.isArray(original.aliases) && original.aliases.length ? original.aliases.join('、') : '' },
      { label: '属性', value: Array.isArray(original.attributes) && original.attributes.length ? original.attributes : '' },
      { label: '审核状态', value: original.review_status },
    );
  } else if (edgeSource) {
    const source = edgeSource.source as Record<string, unknown> | undefined;
    const target = edgeSource.target as Record<string, unknown> | undefined;
    const sourceName = String(source?.name ?? edgeSource.source_name ?? edgeSource.source_entity_id ?? '');
    const targetName = String(target?.name ?? edgeSource.target_name ?? edgeSource.target_entity_id ?? '');
    rows.push(
      { label: '关系类型', value: edgeSource.relation_type ?? label },
      { label: '内容', value: edgeSource.content ?? '' },
      { label: '方向', value: `${sourceName} → ${targetName}` },
      { label: '主张类型', value: edgeSource.claim_type ?? '' },
      { label: '审核状态', value: edgeSource.review_status },
    );
  }

  const evidence = isNode ? [] : Array.isArray(edgeSource?.evidence) ? (edgeSource!.evidence as Record<string, unknown>[]) : [];

  return (
    <aside className="graph-detail-panel" role="dialog" aria-modal="true" aria-label={isNode ? '实体详情' : '关系详情'}>
      <div className="graph-detail-header">
        <span className="graph-detail-title">
          {isNode ? <span className="graph-detail-type-badge node">实体</span> : <span className="graph-detail-type-badge edge">关系</span>}
          <span className="graph-detail-title-text">{label}</span>
        </span>
        <button type="button" className="graph-detail-close" aria-label="关闭详情" onClick={onClose}>
          <X size={16} />
        </button>
      </div>
      <div className="graph-detail-body">
        {rows.map((row) => <DetailRow key={row.label} label={row.label} value={row.value} />)}
        {!isNode && edgeDetailLoading ? <div className="graph-detail-loading">正在加载证据详情...</div> : null}
        {!isNode && edgeDetailError ? <div className="graph-detail-error">{edgeDetailError}</div> : null}
        {!isNode && evidence.length > 0 ? (
          <div className="graph-detail-section">
            <span className="graph-detail-label">证据（{evidence.length}）</span>
            <div className="graph-detail-evidence-list">
              {evidence.map((itemRow) => (
                <div key={String(itemRow.evidence_id ?? '')} className="graph-detail-evidence-item">
                  <div className="graph-detail-evidence-source">
                    <GitBranch size={13} />
                    <span>{String(itemRow.source_file ?? itemRow.document_id ?? '')}</span>
                    {itemRow.page_start !== undefined && itemRow.page_end !== undefined ? (
                      <span>第 {String(itemRow.page_start)}-{String(itemRow.page_end)} 页</span>
                    ) : null}
                  </div>
                  <TruncatedText text={String(itemRow.source_text ?? '')} />
                </div>
              ))}
            </div>
          </div>
        ) : null}
        {isNode && onExpandNeighbors && entityId ? (
          <button type="button" className="graph-detail-expand-neighbors" onClick={() => onExpandNeighbors(entityId)}>
            <GitBranch size={14} /> 展开相邻节点
          </button>
        ) : null}
      </div>
    </aside>
  );
}
