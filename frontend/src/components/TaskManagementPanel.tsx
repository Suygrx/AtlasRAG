import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ListChecks, RefreshCw, Trash2, TriangleAlert,
} from 'lucide-react';
import {
  deletePlatformTask, fetchPlatformTasks,
  type PlatformTaskListResponse, type PlatformTask,
} from '../api';

const TASK_PAGE_SIZE = 100;

type TaskManagementPanelProps = {
  token: string;
};

const TASK_TYPE_LABELS: Record<string, string> = {

  parse: '解析',
  index: '入库',
  graph_extract: '图谱抽取',
  graph_vector_index: '图谱向量索引',
  chunk_document: '分块入库',
  extract_headings: '标题提取',
  quality_check: '质量检查',
  fix_headings: '标题修正',
  clean_markdown: '清洗 Markdown',
  annotate_document_metadata: '文档元数据标注',
  annotate_chunks: '分块标注',
  sync_metadata_changes: '元数据同步',

  run_evaluation: 'RAG 评估',
  generate_benchmark_dataset: '评估题生成',
};

const DOCUMENT_STATUS_LABELS: Record<string, string> = {
  pending: '待执行',
  queued: '排队中',
  running: '执行中',
  retrying: '重试中',
  success: '成功',
  failed: '失败',
  skipped: '已跳过',
};

const EVALUATION_STATUS_LABELS: Record<string, string> = {
  queued: '排队中',
  running: '评估中',
  completed: '已完成',
  failed: '评估失败',
  pending: '排队中',
};

const ROLLBACK_LABELS: Record<string, string> = {
  parse_failed: '解析失败',
  index_failed: '入库失败',
};

function isEvaluationTask(task: PlatformTask): boolean {
  return task.task_kind === 'evaluation_run' || task.task_kind === 'evaluation_generate';
}

function taskTypeLabel(taskType: string): string {
  return TASK_TYPE_LABELS[taskType] || taskType;
}

function taskStatusLabel(task: PlatformTask): string {
  if (isEvaluationTask(task)) {
    return EVALUATION_STATUS_LABELS[task.status] || task.status;
  }
  return DOCUMENT_STATUS_LABELS[task.status] || task.status;
}

function statusTone(status: string): string {
  if (['success', 'skipped', 'completed'].includes(status)) return 'ok';
  if (status === 'queued') return 'queued';
  if (['pending', 'running', 'retrying'].includes(status)) return 'running';
  if (status === 'failed') return 'failed';
  return 'idle';
}

function formatTime(value?: string | null): string {
  if (!value) return '-';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return '-';
  const pad = (num: number) => String(num).padStart(2, '0');
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

function StatusPill({ task }: { task: PlatformTask }) {
  return <span className={`kb-status-pill ${statusTone(task.status)}`}>{taskStatusLabel(task)}</span>;
}

function TaskManagementPanel({ token }: TaskManagementPanelProps) {
  const [tasks, setTasks] = useState<PlatformTask[]>([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(1);
  const [runningCount, setRunningCount] = useState(0);
  const [evaluationRunningCount, setEvaluationRunningCount] = useState(0);
  const [statusCounts, setStatusCounts] = useState({
    all: 0, active: 0, success: 0, completed: 0, failed: 0, skipped: 0,
  });
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [success, setSuccess] = useState('');
  const [statusFilter, setStatusFilter] = useState<'all' | 'active' | 'success' | 'completed' | 'failed' | 'skipped'>('all');
  const loadSeqRef = useRef(0);

  const applyPayload = useCallback((payload: PlatformTaskListResponse) => {
    setTasks(payload.tasks);
    setTotal(payload.total);
    setRunningCount(payload.running_count);
    setEvaluationRunningCount(payload.evaluation_running_count ?? 0);
    setStatusCounts(payload.status_counts ?? {
      all: payload.total, active: 0, success: 0, completed: 0, failed: 0, skipped: 0,
    });
  }, []);

  const load = useCallback(async (showLoading = false) => {
    const requestSeq = ++loadSeqRef.current;
    if (showLoading) setLoading(true);
    setError('');
    try {
      const payload = await fetchPlatformTasks(token, {
        status: statusFilter === 'all' ? undefined : statusFilter,
        page,
        page_size: TASK_PAGE_SIZE,
      });
      if (requestSeq === loadSeqRef.current) applyPayload(payload);
    } catch (err) {
      if (requestSeq === loadSeqRef.current) {
        setError(err instanceof Error ? err.message : '任务列表加载失败');
      }
    } finally {
      if (showLoading && requestSeq === loadSeqRef.current) setLoading(false);
    }
  }, [token, applyPayload, statusFilter, page]);

  useEffect(() => {
    void load(true);
  }, [load]);

  useEffect(() => {
    const timer = window.setInterval(() => {
      void load().catch(() => {

      });
    }, 5000);
    return () => window.clearInterval(timer);
  }, [load]);

  const remove = async (task: PlatformTask) => {
    if (busy) return;
    const label = taskTypeLabel(task.task_type);
    const isEvaluation = isEvaluationTask(task);
    const isRunning = task.status === 'running';
    const confirmText = isRunning
      ? `该${label}任务正在执行，删除将终止执行，确定删除「${task.document_title}」吗？`
      : `确定删除该${label}任务「${task.document_title}」吗？`;
    if (!window.confirm(confirmText)) return;
    setBusy(true);
    setError('');
    setSuccess('');
    try {
      const result = await deletePlatformTask(token, task.task_id);
      const rollbackText = !isEvaluation && result.rollback_status
        ? `，文档状态已回滚为${ROLLBACK_LABELS[result.rollback_status] || result.rollback_status}`
        : '';
      const statusText = result.task_status === 'failed' ? '，任务已标记为失败' : '';
      setSuccess(`任务已删除${statusText}${rollbackText}。`);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : '删除任务失败');
      await load();
    } finally {
      setBusy(false);
    }
  };

  const queuedCount = statusCounts.active - runningCount - evaluationRunningCount;
  const historyCount = statusCounts.all - statusCounts.active;

  const totalPages = Math.max(1, Math.ceil(total / TASK_PAGE_SIZE));
  const visibleTasks = tasks;

  useEffect(() => {
    if (!loading && total > 0 && page > totalPages) setPage(totalPages);
  }, [loading, total, totalPages, page]);

  return (
    <section className="task-panel">
      <header className="task-panel-header">
        <div className="task-panel-title">
          <span className="task-panel-icon"><ListChecks size={20} /></span>
          <div>
            <h2>任务管理</h2>
            <p>查看平台全部任务（文档处理 + RAG 评估）的执行状态；文档任务按串行队列执行，存在执行中任务时新任务排队等待，执行完成后自动开始。</p>
          </div>
        </div>
        <div className="task-panel-actions">
          <label className="task-filter">
            状态
            <select
              value={statusFilter}
              onChange={(event) => {
                setStatusFilter(event.target.value as typeof statusFilter);
                setPage(1);
              }}
            >
              <option value="all">全部任务（{statusCounts.all}）</option>
              <option value="active">待执行队列（{statusCounts.active}）</option>
              <option value="success">成功（{statusCounts.success}）</option>
              <option value="completed">已完成（{statusCounts.completed}）</option>
              <option value="failed">失败（{statusCounts.failed}）</option>
              <option value="skipped">已跳过（{statusCounts.skipped}）</option>
            </select>
          </label>
          <span className="task-summary">执行中 {runningCount + evaluationRunningCount} · 排队 {queuedCount} · 历史 {historyCount}</span>
          <button type="button" className="task-refresh-button" onClick={() => void load(true)} disabled={loading || busy}>
            <RefreshCw size={15} className={loading ? 'spin' : ''} />
            {loading ? '加载中...' : '刷新'}
          </button>
        </div>
      </header>

      {success ? <div className="model-toast success">{success}</div> : null}
      {error ? <div className="model-toast error"><TriangleAlert size={15} />{error}</div> : null}

      <div className="task-queue-notice">
        文档任务（解析/入库/图谱等）按串行队列执行，可删除；RAG 评估任务（评估运行/评估题生成）实时展示状态，可删除以终止执行。删除执行中的任务会终止执行并标记为失败，后续排队任务自动开始执行。
      </div>

      <div className="admin-table-wrap task-table-wrap">
        <table className="admin-table task-table">
          <thead>
            <tr>
              <th>任务</th>
              <th>任务类型</th>
              <th>任务状态</th>
              <th>提交人</th>
              <th>提交时间</th>
              <th>操作</th>
            </tr>
          </thead>
          <tbody>
            {visibleTasks.map((task) => {
              return (
                <tr key={task.task_id}>
                  <td>
                    <div className="kb-table-title">{task.document_title || task.document_id}</div>
                    <div className="kb-table-caption">{task.task_id}</div>
                  </td>
                  <td>{taskTypeLabel(task.task_type)}</td>
                  <td>
                    <StatusPill task={task} />
                    {task.warning_message ? (
                      <div className="task-warning-message" title={task.warning_message}>{task.warning_message}</div>
                    ) : null}
                  </td>
                  <td>{task.created_by || '-'}</td>
                  <td>{formatTime(task.created_at)}</td>
                  <td className="admin-row-actions">
                    <button
                      type="button"
                      className="task-delete-button"
                      disabled={busy}
                      title={task.status === 'running' ? '删除并终止执行中的任务' : '删除任务'}
                      onClick={() => void remove(task)}
                    >
                      <Trash2 size={14} />
                      删除
                    </button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <div className="kb-pagination task-pagination">
        <span>{total ? `第 ${(page - 1) * TASK_PAGE_SIZE + 1}-${Math.min(page * TASK_PAGE_SIZE, total)} 条，共 ${total} 条` : '共 0 条'}</span>
        <button type="button" disabled={loading || busy || page <= 1} onClick={() => setPage((value) => Math.max(1, value - 1))}>
          上一页
        </button>
        <span>{page} / {totalPages}</span>
        <button type="button" disabled={loading || busy || page >= totalPages} onClick={() => setPage((value) => Math.min(totalPages, value + 1))}>
          下一页
        </button>
      </div>
      {!loading && visibleTasks.length === 0 ? (
        <div className="task-empty">
          <span>{statusFilter === 'all' ? '暂无任务' : '当前状态下没有任务'}</span>
          <p className="task-empty-hint">提交解析、入库或 RAG 评估任务后，可在这里查看执行状态与结果。</p>
        </div>
      ) : null}
    </section>
  );
}

export default TaskManagementPanel;
