import {
  Children,
  cloneElement,
  createContext,
  createElement,
  isValidElement,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type MouseEvent as ReactMouseEvent,
  type ReactElement,
  type ReactNode,
} from 'react';
import ReactMarkdown, { type Components } from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  ArrowUp, Atom, Bot, BookOpen, Brain, Check, ChevronDown, Clock3, Copy, FileText, Landmark,
  LayoutDashboard, Loader2, LogOut, Menu, MessageCircleMore, MoreHorizontal, Network, Pencil, Pin,
  Plus, RotateCcw, Search, Send, Settings2, Square, ThumbsDown, ThumbsUp, Trash2, UserRound, X,
} from 'lucide-react';
import {
  deleteAllChatSessions,
  deleteAllMemories,
  deleteMemory,
  fetchActiveChatTurn,
  fetchChatSessionMessages,
  fetchChatSessions,
  getChatRoleContract,
  listMemories,
  reattachChatTurn,
  resumeChat,
  streamChat,
  submitMessageFeedback,
  updateMemoryPreferences,
  type ActiveTurnInfo,
  type ChatRoleContract,
  type ChatSessionMessage,
  type ChatStreamEvent,
  type ToolResultSummary,
} from '../api';
import { roleLabels } from '../types';
import type { MemoryItem, MemoryPreference, UserSession } from '../types';

type Citation = {
  chunk_id?: string;
  document_id?: string;
  source?: string;
  title?: string;
  section?: string;
  content?: string;
  matched_content?: string;
  candidate_type?: string;
  triple_id?: string;
  triple_statement?: string | null;
  graph_confidence?: number | null;
  claim_type?: string | null;
  corroboration_score?: number | null;
  corroboration_basis?: string | null;
  graph_has_conflict?: boolean;
  graph_conflict_reason?: string | null;
  page_start?: number;
  page_end?: number;


  marker?: number;
};







type CitationMarkerContextValue = {
  citations?: Citation[];
  messageId: string;
  onJump: (marker: number) => void;
};

const CitationMarkerContext = createContext<CitationMarkerContextValue>({
  messageId: '',
  onJump: () => {},
});

const CITATION_MARKER_PATTERN = /\[(\d{1,2})\]/g;

const SKIP_MARKER_TAGS = new Set(['code', 'pre']);

function renderCitationMarkersInText(text: string, ctx: CitationMarkerContextValue): Array<string | ReactElement> {
  const knownMarkers = new Set(
    (ctx.citations || []).map((citation) => citation.marker).filter((m): m is number => m != null),
  );
  if (!knownMarkers.size) return [text];
  const parts: Array<string | ReactElement> = [];
  let lastIndex = 0;
  let seq = 0;
  CITATION_MARKER_PATTERN.lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = CITATION_MARKER_PATTERN.exec(text)) !== null) {
    const marker = Number(match[1]);
    if (!knownMarkers.has(marker)) continue; // 不在引用列表中的 [N] 保持原文
    if (match.index > lastIndex) parts.push(text.slice(lastIndex, match.index));
    parts.push(
      <button
        key={`citation-marker-${seq++}`}
        type="button"
        className="citation-marker"
        title={`查看引用来源 [${marker}]`}
        onClick={(event) => {
          event.stopPropagation();
          ctx.onJump(marker);
        }}
      >
        {marker}
      </button>,
    );
    lastIndex = match.index + match[0].length;
  }
  if (lastIndex < text.length) parts.push(text.slice(lastIndex));
  return parts.length ? parts : [text];
}

function injectCitationMarkers(children: ReactNode, ctx: CitationMarkerContextValue): ReactNode {
  if (!ctx.citations?.length) return children;
  return Children.map(children, (child) => {
    if (typeof child === 'string') return renderCitationMarkersInText(child, ctx);
    if (isValidElement(child)) {
      const elementType = child.type;
      if (typeof elementType === 'string' && SKIP_MARKER_TAGS.has(elementType)) return child;
      const props = child.props as { children?: ReactNode };
      if (props.children != null) {
        return cloneElement(child as ReactElement<{ children?: ReactNode }>, undefined, injectCitationMarkers(props.children, ctx));
      }
    }
    return child;
  });
}

function makeMarkerComponent(tag: 'p' | 'li' | 'td' | 'th' | 'blockquote' | 'h1' | 'h2' | 'h3' | 'h4') {
  const MarkerBlock = ({ children }: { children?: ReactNode }) => {
    const ctx = useContext(CitationMarkerContext);
    return createElement(tag, null, injectCitationMarkers(children, ctx));
  };
  MarkerBlock.displayName = `MarkerBlock(${tag})`;
  return MarkerBlock;
}

const MARKDOWN_COMPONENTS: Components = {
  p: makeMarkerComponent('p'),
  li: makeMarkerComponent('li'),
  td: makeMarkerComponent('td'),
  th: makeMarkerComponent('th'),
  blockquote: makeMarkerComponent('blockquote'),
  h1: makeMarkerComponent('h1'),
  h2: makeMarkerComponent('h2'),
  h3: makeMarkerComponent('h3'),
  h4: makeMarkerComponent('h4'),
};

type ToolStep = {
  tool: string;

  label?: string;
  status: 'running' | 'done';
  duration_ms?: number;
  hit_count?: number | null;


  use_graph?: boolean;
  input?: Record<string, unknown>;
  result?: ToolResultSummary | null;


  draft?: string;


  summary?: string;
};

type Message = {
  id: string;
  role: 'assistant' | 'user';
  content: string;
  citations?: Citation[];
  toolSteps?: ToolStep[];
  streaming?: boolean;
  error?: string;

  confirm?: ConfirmState;

  feedback?: 'like' | 'dislike';
};

/** 点踩表单的原因码（与后端 FEEDBACK_REASON_CODES 对齐；新增码须两端同步）。 */
const FEEDBACK_REASON_OPTIONS: Array<{ code: string; label: string }> = [
  { code: 'answer_wrong', label: '答案内容有误' },
  { code: 'citation_broken', label: '引用标注错误/无法查看来源' },
  { code: 'off_topic', label: '答非所问' },
  { code: 'incomplete', label: '内容不完整/太浅' },
  { code: 'outdated', label: '信息过时' },
  { code: 'other', label: '其他' },
];

/** 记忆类型的中文标签（展示兜底）。
 *
 * 服务端 v2 响应已带 `type_label`，正常情况下走服务端值；这里的映射只为
 * v1 旧数据（memory_type 可能是 preference/semantic/episodic）与字段缺失时兜底，
 * 因此只保留展示所需的三个键 + 历史值 `preference` 的等价映射。
 */
const MEMORY_TYPE_LABELS: Record<string, string> = {
  semantic: '事实',
  episodic: '经历',
  procedural: '流程',
  preference: '事实',
};

/** 两组待确认子句（原文，未被改写）。 */
type ConfirmGroups = { retrieval: string[]; non_retrieval: string[] };

/** 用户回应三态（与服务端 `normalize_confirm_answer` 对齐）。 */
type ConfirmAnswer = 'yes' | 'no' | 'timeout';

/**
 * 确认卡片状态机：
 * `asking`（等用户）→ `answering`（已提交，服务端在处理）→ `asking`（被否决后重拆又挂起）
 * 或 `resolved`（终态：确认/超时/兜底/重复）。
 */
type ConfirmState = {
  token: string;
  round: number;
  maxRounds: number;
  timeoutSeconds: number;
  groups: ConfirmGroups;
  /** 指代消解后的分组展示文本（服务端下发；缺失/不完整时逐条回退 `groups` 原文）。 */
  resolvedGroups?: ConfirmGroups;
  confidence: number;
  reason: string;
  /** 进度条终点（epoch ms）。仅 `asking` 有意义。 */
  deadline: number;
  /** 用户已提交的回应。 */
  answer?: ConfirmAnswer;
  /** 服务端下发的终态动作。 */
  action?: string;
  /** 上一轮（已被否决）的分组，用于重拆前后对照展示。 */
  previous?: ConfirmGroups;
  status: 'asking' | 'answering' | 'resolved';
};

/** 一次流式请求的落点：事件写进哪条助手消息（会话 ID 走 ref，避免闭包读到旧值）。 */
type StreamTarget = { assistantId: string; isNewConversation: boolean };

type Conversation = { id: string; title: string; updatedAt: string; preview: string; pinned?: boolean };

const fallbackQuestions = [
  { question_id: 'fallback-site', category: '通用', question: '资料中有哪些核心观点？' },
  { question_id: 'fallback-discovery', category: '通用', question: '请比较不同文档的结论' },
];

type ChatIdentity = 'visitor' | 'researcher' | 'docent';

const adminIdentityOptions: Array<{
  value: ChatIdentity;
  label: string;
  icon: typeof UserRound;
  disabled: boolean;
}> = [
  { value: 'visitor', label: '游客', icon: UserRound, disabled: false },
  { value: 'researcher', label: '研究人员', icon: Atom, disabled: false },
  { value: 'docent', label: '讲解员', icon: Landmark, disabled: true },
];

type ChatPageProps = {
  user: UserSession;
  onUserChange: (user: UserSession) => void;
  onLogout: () => void;
  onOpenAdmin: () => void;
  onOpenGraph: () => void;
};

const toolLabels: Record<string, string> = {
  context_resolve: '指代补全',
  intent_gate: '问题检索路由',

  intent_confirm: '问题拆分确认',
  planner: '问题分类路由',
  classification: '问题分类路由',
  workflow: '复杂工作流',
  query_rewrite: '查询改写',
  list_kbs: '列出知识库',
  search_documents: '检索文献',
  open_document: '翻阅原文',
  find_in_document: '精确定位',
  search_files: '搜索文件',
  graph_query: '查询图谱',
  image_search: '搜索图片',
  quality_gate: '质量门控',
  light_gate: '相关性轻门控',
  agenda_advance: '推进检索组',
  evidence_export: '导出证据',
  skills: '技能加载',
  final_answer: '生成回答',

  sub_query_plan: '子问题分解',
  sub_query: '子问题取证',
  evidence_aggregate: '证据聚合',
  evidence_pool: '证据池',

  reflection: '答案复核',
};


const toolLabel = (step: { tool: string; label?: string }): string =>
  step.label || toolLabels[step.tool] || step.tool;

const initialMessages: Message[] = [{
  id: 'm1', role: 'assistant',
  content: '欢迎使用AtlasRAG问答系统。你可以直接提问，我会根据你的登录角色返回可访问范围内的答案，并尽量附上来源。',
}];

function buildToolStepsFromTrace(trace?: Record<string, unknown>): ToolStep[] {
  if (!trace) return [];
  const rawSteps = trace.steps;
  const steps: ToolStep[] = [];
  if (Array.isArray(rawSteps)) {
    for (const raw of rawSteps) {
      const event = raw as Record<string, unknown>;
      if (event.type === 'tool_start') {
        steps.push({
          tool: String(event.tool),
          status: 'running',
          use_graph: typeof event.use_graph === 'boolean' ? event.use_graph : undefined,
          input: (event.input || {}) as Record<string, unknown>,
        });
      } else if (event.type === 'tool_end') {
        let target = -1;
        for (let i = steps.length - 1; i >= 0; i -= 1) {
          if (steps[i].tool === String(event.tool) && steps[i].status === 'running') {
            target = i;
            break;
          }
        }
        if (target >= 0) {
          steps[target] = {
            ...steps[target],
            status: 'done',
            duration_ms: typeof event.duration_ms === 'number' ? event.duration_ms : undefined,
            hit_count: typeof event.hit_count === 'number' ? event.hit_count : null,
            use_graph: typeof event.use_graph === 'boolean' ? event.use_graph : steps[target].use_graph,
            result: (event.result as ToolResultSummary | null) || null,
          };
        }
      }
    }
  }

  const plan = trace.tool_plan as Record<string, unknown> | undefined;
  if (plan) {
    const planner = steps.find((step) => step.tool === 'planner');
    if (planner) {
      planner.input = {
        ...(planner.input || {}),
        route: plan.route,
        query: plan.query,
        reason: plan.reason,
        confidence: plan.confidence,
        source: plan.source,
      };
    }
  }

  const gateInfo = trace.intent_gate as Record<string, unknown> | undefined;
  if (gateInfo && typeof gateInfo.decision === 'string') {
    steps.unshift({
      tool: 'intent_gate',
      status: 'done',
      input: {
        decision: gateInfo.decision,
        confidence: gateInfo.confidence,
        reason: gateInfo.reason,
        source: gateInfo.source,
        split: gateInfo.split,
      },
    });
  }


  const resolveInfo = trace.context_resolution as Record<string, unknown> | undefined;
  if (resolveInfo && typeof resolveInfo.resolved_question === 'string' && resolveInfo.resolved_question) {
    steps.unshift({
      tool: 'context_resolve',
      status: 'done',
      input: { original: resolveInfo.original, resolved_question: resolveInfo.resolved_question },
    });
  }


  const confirmInfo = trace.intent_confirm as Record<string, unknown> | undefined;
  if (confirmInfo && typeof confirmInfo.action === 'string') {
    const groups = (confirmInfo.groups || {}) as { retrieval?: unknown; non_retrieval?: unknown };
    const confirmStep: ToolStep = {
      tool: 'intent_confirm',
      status: 'done',
      input: {
        action: confirmInfo.action,
        answer: confirmInfo.answer,
        round: confirmInfo.round,
        max_rounds: confirmInfo.max_rounds,
        wait_ms: confirmInfo.wait_ms,
        groups: {
          retrieval: Array.isArray(groups.retrieval) ? groups.retrieval : [],
          non_retrieval: Array.isArray(groups.non_retrieval) ? groups.non_retrieval : [],
        },

        resolved_groups: confirmInfo.resolved_groups,
      },
    };

    const gateIndex = steps.findIndex((step) => step.tool === 'intent_gate');
    steps.splice(gateIndex >= 0 ? gateIndex + 1 : 0, 0, confirmStep);
  }

  const classificationInfo = trace.workflow as Record<string, unknown> | undefined;
  if (classificationInfo && classificationInfo.workflow) {
    const planner = steps.find((step) => step.tool === 'planner');
    if (planner) {
      planner.input = {
        ...(planner.input || {}),
        classification: {
          workflow: classificationInfo.workflow,
          confidence: classificationInfo.confidence,
          reason: classificationInfo.reason,
          source: classificationInfo.source,
          sub_queries: classificationInfo.sub_queries,
          synthesis: classificationInfo.synthesis,
          depth: classificationInfo.depth,
        },
      };
    }
  }
  const qualityGates = trace.quality_gates;
  if (Array.isArray(qualityGates) && qualityGates.length > 0) {
    const last = qualityGates[qualityGates.length - 1] as Record<string, unknown>;
    const gate = steps.find((step) => step.tool === 'quality_gate');
    if (gate) {
      gate.input = {
        ...(gate.input || {}),
        quality: last.quality,
        sufficient: last.sufficient,
        next_tool: last.next_tool,
        reason: last.reason,
        source: last.source,
      };
    }
  }


  return steps.map((step) => (step.status === 'running' ? { ...step, status: 'done' } : step));
}

const qtypeLabels: Record<string, string> = {
  simple: '简单检索',
  chain: '链式多跳',
  parallel: '并列多子问题',
  aggregate: '聚合统计',
  composite: '综合研究',
  meta: '元对话（无需检索）',
};

function formatConfidence(value: unknown): string {


  if (typeof value !== 'number' || !Number.isFinite(value)) return '';
  const band = value >= 0.9 ? '高' : value >= 0.6 ? '中' : '低';
  return `判定置信：${band}（内部判定分 ${value.toFixed(2)}）`;
}

function gateDecisionLabel(decision: unknown): string {
  if (decision === 'yes') return '判定需要检索文献';
  if (decision === 'no') return '判定无需检索，直接对话回答';
  if (decision === 'mixed') return '判定为混合问题（部分检索 + 部分对话）';
  return `路由结论：${String(decision ?? '未知')}`;
}


const confirmActionLabels: Record<string, string> = {
  accepted: '已确认问题拆分，按该分组继续取证',
  timeout: '未回应，按原分组继续取证',
  resplit: '用户否决，已重新拆分问题',
  fallback: '重新拆分已达上限，改为整条检索',
  duplicate: '该确认已被处理（重复提交）',
  reject: '重新拆分已达上限，未作答',
};

const confirmLiveLabels: Record<string, string> = {
  accepted: '已确认，正在按该拆分继续取证…',
  timeout: '已超时，按原分组继续取证…',
  resplit: '正在按你的意见重新拆分…',
  fallback: '重新拆分已达上限，改为整条检索继续作答…',
  duplicate: '该确认已处理（重复提交已忽略）',
  reject: '重新拆分已达上限，本次未作答',
  abandoned: '已切换会话，本次确认作废（该轮不再作答）',
};

function subQueryLine(prefix: string, item: unknown): string {
  if (typeof item === 'string') return `${prefix}${item}`;
  if (item && typeof item === 'object') {
    const record = item as Record<string, unknown>;
    const query = typeof record.query === 'string' ? record.query : JSON.stringify(record);


    const graph =
      record.needs_graph === true ? '（开启图谱检索）'
      : record.needs_graph === false ? '（不开启图谱检索）'
      : '';
    return `${prefix}${query}${graph}`;
  }
  return '';
}

/**
 * 流式中、正文还没开始时的答案区占位文案。
 *
 * 跟随当前正在跑的阶段，而不是一律说"正在分析问题"：答案复核实测占总耗时一半（45s），
 * 那半分钟里若仍显示"正在分析问题"，用户会以为系统在前面某一步卡住了。
 */
function streamingPlaceholder(steps: ToolStep[]): string {
  const running = [...steps].reverse().find((step) => step.status === 'running');
  switch (running?.tool) {
    case 'reflection':
      return '正在复核答案...';
    case 'final_answer':
      return '正在生成回答...';
    case 'evidence_aggregate':
      return '正在聚合取证结果...';
    case 'sub_query':
      return '正在逐个子问题取证...';
    case 'search_documents':
    case 'open_document':
    case 'find_in_document':
    case 'graph_query':
    case 'image_search':
      return '正在检索资料...';
    default:
      return '正在分析问题...';
  }
}

function describeThinkingStep(step: ToolStep, agendaMode = false): { title: string; details: string[] } {
  const input = step.input || {};
  const query = input.query as string | undefined;
  const details: string[] = [];
  switch (step.tool) {
    case 'context_resolve': {


      const original = typeof input.original === 'string' ? input.original : undefined;
      const resolved = input.resolved_question as string | undefined;
      if (original) details.push(`原句：${original}`);
      if (resolved) details.push(`补全后：${resolved}`);
      return { title: '把追问补全为完整问题', details };
    }
    case 'intent_gate': {

      const split = (input.split || {}) as Record<string, unknown>;

      const clauseDisplay = (input.clause_display || {}) as Record<string, string>;
      const displayClause = (item: unknown) => {
        const raw = String(item ?? '');
        return clauseDisplay[raw] || raw;
      };


      const title = input.decision === undefined ? '正在判定问题检索路由' : gateDecisionLabel(input.decision);
      const confidence = formatConfidence(input.confidence);
      if (confidence) details.push(`${confidence} · 判定来源：${input.source === 'model' ? '模型' : '规则兜底'}`);
      if (input.reason) details.push(String(input.reason));
      const retrieval = split.retrieval_subqueries as string[] | undefined;
      const nonRetrieval = split.non_retrieval_subqueries as string[] | undefined;
      if (Array.isArray(retrieval) && retrieval.length) {
        details.push(retrieval.map((item, i) => subQueryLine(`检索组${i + 1}：`, displayClause(item))).filter(Boolean).join('\n'));
      }
      if (Array.isArray(nonRetrieval) && nonRetrieval.length) {
        details.push(nonRetrieval.map((item, i) => subQueryLine(`对话组${i + 1}：`, displayClause(item))).filter(Boolean).join('\n'));
      }
      return { title, details };
    }
    case 'intent_confirm': {

      const action = String(input.action || '');
      const groups = (input.groups || {}) as { retrieval?: string[]; non_retrieval?: string[] };

      const resolved = input.resolved_groups as { retrieval?: string[]; non_retrieval?: string[] } | undefined;
      const show = (list: string[], resolvedList?: string[]) => (item: string) => {
        const i = list.indexOf(item);
        return (resolvedList && i >= 0 && resolvedList.length === list.length ? resolvedList[i] : null) || item;
      };
      const retrieval = groups.retrieval || [];
      const nonRetrieval = groups.non_retrieval || [];
      const round = typeof input.round === 'number' ? input.round : undefined;
      const waitMs = typeof input.wait_ms === 'number' ? input.wait_ms : undefined;
      if (waitMs != null) details.push(`等待回应 ${(waitMs / 1000).toFixed(1)} 秒`);
      if (round) details.push(`共重新拆分 ${round} 次（上限 ${String(input.max_rounds ?? 3)} 次）`);
      retrieval.forEach((item, i) => details.push(subQueryLine(`检索组${i + 1}：`, show(retrieval, resolved?.retrieval)(item))));
      nonRetrieval.forEach((item, i) => details.push(subQueryLine(`对话组${i + 1}：`, show(nonRetrieval, resolved?.non_retrieval)(item))));
      return { title: confirmActionLabels[action] || '混合问题拆分确认', details };
    }
    case 'planner': {

      const classification = input.classification as Record<string, unknown> | undefined;
      const route = input.route as string | undefined;
      const qtype = classification?.workflow as string | undefined;
      const qtypeLabel = qtype ? (qtypeLabels[qtype] || qtype) : undefined;
      const titleParts: string[] = [];
      if (qtypeLabel) titleParts.push(`判定为「${qtypeLabel}」型`);
      if (route) titleParts.push(`走「${toolLabels[route] || route}」路径`);
      const title = titleParts.length ? `问题分类路由：${titleParts.join('，')}` : '问题分类路由';
      if (classification?.reason) details.push(String(classification.reason));
      const confidence = formatConfidence(input.confidence ?? classification?.confidence);




      const clsSource = classification?.source as string | undefined
        ?? (typeof input.source === 'string' ? input.source : undefined);
      const sourceLabel = clsSource === 'llm' || clsSource === 'model' ? '模型'
        : clsSource === 'heuristic' ? '规则兜底'
        : clsSource ? '分类器' : undefined;
      if (confidence && sourceLabel) details.push(`${confidence} · 判定来源：${sourceLabel}`);

      if (classification?.depth === 'detailed') details.push('深度档：detailed（要求展开，已按侧面并行取证）');
      const subQueries = Array.isArray(classification?.sub_queries) ? (classification.sub_queries as unknown[]) : [];
      subQueries.forEach((item, i) => {
        const line = subQueryLine(`子问题${i + 1}：`, item);
        if (line) details.push(line);
      });
      const synthesis = classification?.synthesis as string | undefined;
      if (synthesis) details.push(`聚合规则：${synthesis}`);
      if (query && route && route !== 'direct' && route !== 'list_kbs') details.push(`检索词：${query}`);
      if (input.reason && !classification?.reason) details.push(String(input.reason));
      return { title, details };
    }
    case 'query_rewrite': {
      const rewritten = (query || input.rewritten_query) as string | undefined;
      if (rewritten) details.push(`改写后：${rewritten}`);
      const keywords = input.search_keywords as string[] | undefined;
      if (Array.isArray(keywords) && keywords.length) details.push(`检索关键词：${keywords.join('、')}`);
      return { title: '把问题改写为更利于检索的表达', details };
    }
    case 'search_documents': {
      if (query) details.push(`查询：${query}`);

      if (step.use_graph === true) details.push('检索通道：三路召回（向量 + 关键词 + 图谱）');
      else if (step.use_graph === false) details.push('检索通道：二路召回（向量 + 关键词）');
      const kbId = input.kb_id as string | undefined;
      const materialType = input.material_type as string | undefined;
      const year = input.year as string | number | undefined;
      const filters: string[] = [];
      if (kbId) filters.push(`知识库 ${kbId}`);
      if (materialType) filters.push(`类型 ${materialType}`);
      if (year != null && year !== '') filters.push(`年份 ${year}`);
      if (filters.length) details.push(`过滤条件：${filters.join(' · ')}`);
      return { title: `检索文献${step.hit_count != null ? `，命中 ${step.hit_count} 条` : ''}`, details };
    }
    case 'graph_query':
      if (query) details.push(`查询：${query}`);
      return { title: `查询知识图谱${step.hit_count != null ? `，命中 ${step.hit_count} 条` : ''}`, details };
    case 'workflow': {
      const workflowName = input.workflow as string | undefined;
      const workflowLabel = workflowName ? (qtypeLabels[workflowName] || workflowName) : undefined;
      return { title: `启动${workflowLabel ? `「${workflowLabel}」` : ''}工作流，分步取证`, details };
    }
    case 'light_gate': {

      const quality = typeof input.quality === 'number' ? input.quality : undefined;
      const sufficient = Boolean(input.sufficient);
      details.push(
        `证据相关性 ${quality != null ? quality.toFixed(2) : '-'}，${
          sufficient ? '证据足够，直接进入答案合成' : '证据不足，升级为链式多跳继续取证'
        }`,
      );
      if (input.reason) details.push(String(input.reason));
      return { title: '相关性轻门控', details };
    }
    case 'quality_gate': {




      const quality = input.quality as number | undefined;
      const sufficient = Boolean(input.sufficient);
      const isFallback = input.source === 'fallback';
      const reason = input.reason ? String(input.reason) : '';

      const isBudget = isFallback && reason.includes('预算');
      if (isBudget) {
        details.push('已达工具调用预算，停止检索');
      } else if (isFallback) {
        details.push('门控模型不可用，按兜底策略放行（未做真实质量评估）');
      } else if (quality != null) {
        details.push(`证据质量 ${quality.toFixed(2)}`);
      }
      if (isBudget) {
        details.push('证据不足但预算已耗尽，带缺口进入答案合成');
      } else if (sufficient || input.next_tool === 'finish') {
        details.push(agendaMode ? '本检索组证据足够，收尾该组，继续下一组' : '证据充分，进入答案合成');
      } else {
        details.push('证据不足，继续取证');
      }


      const cannedReason = !isBudget && reason === '质量门控不可用，使用已有证据合成并保留不确定性';
      if (reason && !cannedReason && !isBudget) details.push(reason);
      return { title: '质量门控', details };
    }
    case 'agenda_advance': {
      const idx = input.index as number | undefined;
      const total = input.total as number | undefined;
      if (input.query) details.push(`下一跳：${String(input.query)}`);
      if (input.completed_reason) details.push(`上一组收尾：${String(input.completed_reason)}`);
      return { title: `推进检索组${idx != null && total != null ? ` ${idx}/${total}` : ''}`, details };
    }
    case 'sub_query_plan': {

      const items = (input.items as string[] | undefined) || [];
      const mode = typeof input.mode === 'string' ? input.mode : '';
      if (items.length) {
        details.push(items.map((item, i) => `子问题${i + 1}：${item}`).join('\n'));
      }
      return { title: `拆出 ${items.length} 个子问题${mode ? `（${mode === 'answer' ? '逐组取证并作答' : '并行取证'}）` : ''}`, details };
    }
    case 'sub_query': {



      const qtype = typeof input.qtype === 'string' ? input.qtype : '';
      const capabilityLabels: Record<string, string> = {
        retrieve: '单跳检索',
        hops: '多跳取证',
        aggregate: '聚合流水线',
        simple: '单跳检索',
        chain: '多跳取证',
        parallel: '并行取证',
      };
      if (qtype && capabilityLabels[qtype]) details.push(`取证方式：${capabilityLabels[qtype]}`);
      if (query) details.push(`检索：${query}`);
      const hits = typeof input.hit_count === 'number' ? input.hit_count : null;
      if (hits != null) details.push(`命中 ${hits} 条`);
      const subAnswer = typeof input.answer === 'string' ? input.answer : '';
      if (subAnswer) details.push(`子结论：${subAnswer}`);
      return { title: step.status === 'running' ? '正在取证该子问题' : '该子问题取证完成', details };
    }
    case 'evidence_aggregate': {


      const stageLabels: Record<string, string> = {
        collect: '收集候选片段',
        extract: '分批结构化抽取',
        'extract-done': '抽取完成，核对有效条目',
        aggregate: '确定性聚合（排序/计数/截断）',
        'sub-answer': '生成该子问题的子结论',
        plan: '生成取证计划',
        replan: '按证据缺口追加取证步骤',
        verify: '计划校验',
        'shadow-plan': '影子规划对比（不改变本次回答）',
      };
      const stage = typeof input.stage === 'string' ? input.stage : '';
      if (stage) details.push(stageLabels[stage] || stage);

      if (stage === 'plan' && typeof input.steps === 'number') {
        const caps = Array.isArray(input.capabilities) ? (input.capabilities as string[]) : [];
        const capText = caps.length ? `（${caps.join(' / ')}）` : '';
        const planSource = typeof input.source === 'string' ? input.source : '';
        const sourceText = planSource === 'model' ? '［来源：模型规划］' : planSource === 'classifier' ? '［来源：分类器基线］' : '';
        details.push(`取证计划 ${input.steps} 步${capText}${sourceText}`);

        const stepDetails = Array.isArray(input.steps_detail)
          ? (input.steps_detail as Array<{ id: number; capability: string; query: string; purpose?: string; depends_on?: number[] }>)
          : [];
        for (const s of stepDetails) {
          const deps = s.depends_on && s.depends_on.length ? `（依赖步骤 ${s.depends_on.join('、')}）` : '';
          const purpose = s.purpose ? ` —— ${s.purpose}` : '';
          details.push(`步骤 ${s.id}［${s.capability}］${s.query}${deps}${purpose}`);
        }
        if (typeof input.dep_edges === 'number' && input.dep_edges > 0) {
          details.push(`步骤依赖边 ${input.dep_edges} 条（有依赖串行、无依赖并行）`);
        }
      }

      if (stage === 'replan' && typeof input.round === 'number') {
        details.push(`第 ${input.round} 轮 replan，追加 ${String(input.appended ?? 0)} 步取证`);
        const appendedSteps = Array.isArray(input.appended_steps)
          ? (input.appended_steps as Array<{ id: number; capability: string; query: string }>)
          : [];
        for (const s of appendedSteps) {
          details.push(`新增步骤 ${s.id}［${s.capability}］${s.query}`);
        }
      }


      if (stage === 'shadow-plan') {
        const planSteps = typeof input.plan_steps === 'number' ? input.plan_steps : undefined;
        const legacySteps = typeof input.legacy_steps === 'number' ? input.legacy_steps : undefined;
        const planCaps = Array.isArray(input.plan_capabilities) ? (input.plan_capabilities as string[]) : [];
        const capText = planCaps.length ? `（${planCaps.join(' / ')}）` : '';
        const source = typeof input.plan_source === 'string' ? input.plan_source : '';
        const sourceText = source === 'model' ? '［来源：模型］' : source === 'classifier' ? '［来源：分类器基线］' : '';
        if (planSteps != null) details.push(`模型计划 ${planSteps} 步${capText}${sourceText}`);
        if (legacySteps != null) details.push(`本次实际执行 ${legacySteps} 步（分类器分解，无依赖编排与 replan）`);
        const depEdges = typeof input.plan_dep_edges === 'number' ? input.plan_dep_edges : 0;
        if (depEdges > 0) details.push(`模型计划含依赖边 ${depEdges} 条（切到 active 档才会按依赖执行）`);
      }
      if (typeof input.batches === 'number' && typeof input.batch === 'number') {
        details.push(`抽取批次 ${input.batch}/${input.batches}`);
      }
      if (typeof input.chunks === 'number') details.push(`候选片段 ${input.chunks} 条（${String(input.rounds ?? '-')} 轮检索）`);
      if (typeof input.records === 'number') details.push(`有效条目 ${input.records} 条，无效 ${String(input.invalid ?? 0)} 条`);
      if (typeof input.total === 'number') details.push(`聚合结果：${String(input.op || '计数')}，共 ${input.total} 条`);
      return { title: '聚合与规划取证结果', details };
    }
    case 'evidence_pool': {
      const ratio = typeof input.ratio === 'number' ? input.ratio : undefined;
      if (typeof input.chars_before === 'number') details.push(`压缩前 ${input.chars_before} 字`);
      if (ratio != null) details.push(`压缩比 ${(ratio * 100).toFixed(0)}%`);
      return { title: '证据池按子问题分组压缩', details };
    }
    case 'reflection': {

      const round = typeof input.round === 'number' ? input.round : undefined;
      if (round != null) details.push(`第 ${round + 1} 轮评审`);
      if (typeof input.issues === 'number') {
        details.push(`发现问题 ${input.issues} 个（高优先级 ${String(input.high ?? 0)} 个）`);
      }
      if (input.degraded) {
        details.push('评审降级：调用超时或输出不可解析，本轮未产生修订');
      } else if (typeof input.verdict === 'string' && input.verdict) {
        details.push(`评审结论：${input.verdict === 'revise' ? '需要修订' : input.verdict === 'pass' ? '无需修订' : input.verdict}`);
      }
      if (input.reason) details.push(String(input.reason));
      return { title: '复核答案（草稿 → 评审 → 修订）', details };
    }
    case 'open_document': {
      const docId = input.document_id as string | undefined;
      return { title: `翻阅原文${docId ? `：${docId.slice(0, 20)}` : ''}`, details };
    }
    case 'find_in_document':
      if (query) details.push(`定位：${query}`);
      return { title: '在原文中精确定位相关段落', details };
    case 'image_search':
      return { title: '查找相关图片资料', details };
    case 'list_kbs':
      return { title: '查看可用的知识库', details };
    case 'search_files':
      return { title: '搜索相关文件', details };
    case 'final_answer':
      return { title: '综合证据，生成最终回答', details };
    default:
      return { title: toolLabel(step), details };
  }
}

function describeThinkingResult(step: ToolStep) {
  const result = step.result;
  if (!result) return null;
  if (step.tool === 'reflection') {


    return step.summary ? (
      <div className="thinking-result">
        <span className="thinking-result-item" title={step.summary}>{step.summary}</span>
      </div>
    ) : null;
  }
  if (result.result_type === 'search' && result.previews?.length) {
    return (
      <div className="thinking-result">
        {result.previews.slice(0, 5).map((p, i) => (
          <span key={i} className="thinking-result-item" title={p.snippet || undefined}>
            {p.page_start != null ? `第${p.page_start}页 · ` : ''}{p.title || p.snippet?.slice(0, 40)}
            {!p.page_start && p.snippet ? <em className="thinking-result-snippet">{p.snippet.slice(0, 50)}</em> : null}
          </span>
        ))}
        {result.previews.length > 5 ? (
          <span className="thinking-result-count">等 {result.previews.length} 条</span>
        ) : null}
      </div>
    );
  }
  if (result.result_type === 'graph' && result.previews?.length) {
    return (
      <div className="thinking-result">
        <span className="thinking-result-count">实体 {result.entity_count} · 关系 {result.triple_count}</span>
        {result.previews.slice(0, 4).map((p, i) => (
          <span key={i} className="thinking-result-item" title={p.description || p.triple_statement || undefined}>
            {p.candidate_type === 'graph_triple' && p.triple_statement ? p.triple_statement.slice(0, 60) : (p.name || p.title)}
          </span>
        ))}
      </div>
    );
  }
  if (result.result_type === 'find') {
    return (
      <div className="thinking-result">
        <span className="thinking-result-count">共 {result.total_matches} 处匹配</span>
        {result.snippet ? <span className="thinking-result-item">{result.snippet.slice(0, 120)}…</span> : null}
      </div>
    );
  }
  if (result.snippet) {
    return (
      <div className="thinking-result">
        <span className="thinking-result-item">{result.snippet.slice(0, 120)}…</span>
      </div>
    );
  }
  if (result.hit_count != null) {
    return <div className="thinking-result"><span className="thinking-result-count">{result.hit_count} 条结果</span></div>;
  }
  return null;
}

/**
 * 简化版「深度思考」的正文构建（仅非管理员：研究人员 / 游客 / 讲解员）。
 *
 * 与详细版共用同一个 `describeThinkingStep`（单一事实源），差别只在**排版**：
 * 详细版是带图标 / 标题 / 明细 / 证据胶囊的结构化步骤清单；本版把同样的内容摊平成
 * 浅显的连续小字，读起来像一段正在生长的思考，而不是一张执行记录。
 * **信息不裁剪**——工具调用、检索式、命中数、判定依据、命中片段全部保留。
 */
/** 结果摘录的纯文本化（与 `describeThinkingResult` 同源同义，只换产出形态）。 */
function thinkingResultText(step: ToolStep): string | null {
  const result = step.result;
  if (!result) return null;
  if (step.tool === 'reflection') return step.summary || null;
  if (result.result_type === 'search' && result.previews?.length) {
    const items = result.previews.slice(0, 5).map((p) =>
      `${p.page_start != null ? `第${p.page_start}页 · ` : ''}${p.title || (p.snippet ? p.snippet.slice(0, 40) : '')}`,
    );
    const more = result.previews.length > 5 ? ` 等 ${result.previews.length} 条` : '';
    return `命中资料：${items.join('；')}${more}`;
  }
  if (result.result_type === 'graph' && result.previews?.length) {
    const items = result.previews.slice(0, 4).map((p) =>
      p.candidate_type === 'graph_triple' && p.triple_statement ? p.triple_statement.slice(0, 60) : (p.name || p.title || ''),
    );
    return `实体 ${result.entity_count} · 关系 ${result.triple_count}：${items.join('；')}`;
  }
  if (result.result_type === 'find') {
    return `共 ${result.total_matches} 处匹配${result.snippet ? `：${result.snippet.slice(0, 120)}…` : ''}`;
  }
  if (result.snippet) return `${result.snippet.slice(0, 120)}…`;
  if (result.hit_count != null) return `${result.hit_count} 条结果`;
  return null;
}

/** 把所有步骤按时序摊平成思考文本行（连续重复行合并）。 */
function buildThinkingContent(steps: ToolStep[]): string[] {
  const agendaMode = steps.some((step) => step.tool === 'agenda_advance');
  const lines: string[] = [];
  const push = (raw: string) => {
    const text = raw.trim();
    if (!text) return;
    if (lines.length && lines[lines.length - 1] === text) return;
    lines.push(text);
  };
  for (const step of steps) {
    const running = step.status === 'running';
    const { title, details } = describeThinkingStep(step, agendaMode);
    const duration = step.status === 'done' && step.duration_ms != null
      ? `（${step.duration_ms >= 1000 ? `${(step.duration_ms / 1000).toFixed(1)} 秒` : `${Math.round(step.duration_ms)} 毫秒`}）`
      : '';
    push(`· ${title}${duration}`);
    details.filter(Boolean).forEach((line) => push(line));

    if (!running) {
      const resultText = thinkingResultText(step);
      if (resultText) push(resultText);
    }
  }
  return lines;
}

/** 思考用时：累加各阶段后端下发的 duration_ms（历史消息同样带该字段）。 */
function simpleThinkingDurationMs(steps: ToolStep[]): number {
  return steps.reduce((sum, step) => sum + (typeof step.duration_ms === 'number' ? step.duration_ms : 0), 0);
}

/**
 * 逐字揭示（打字机）：把「事件到达就整块跳出」变成连续的小字流式。
 *
 * 两个必须处理的细节：
 * ① 历史消息（非进行中）直接全量显示，不重新打字——否则回看旧会话会看到整段重播；
 * ② 文本会随事件**改写**而非仅追加（例：某步由「检索文献」补全为「检索文献，命中 27 条」）。
 *    因为输出恒为 `当前文本.slice(0, 已揭示长度)`，切片一定是当下文本的合法前缀，
 *    不会出现新旧句子拼接错乱；改写只会让"已揭示"的那部分直接换成新措辞，进度不倒退。
 */
function useTypewriter(text: string, active: boolean): string {

  const [shown, setShown] = useState(() => text.length);
  useEffect(() => {



    if (!active) {
      setShown((current) => (current < text.length ? text.length : current));
      return undefined;
    }
    if (shown >= text.length) return undefined;

    const step = Math.max(6, Math.ceil(text.length / 200));
    const timer = window.setTimeout(() => {
      setShown((current) => Math.min(text.length, current + step));
    }, 45);
    return () => window.clearTimeout(timer);
  }, [active, shown, text]);
  return active ? text.slice(0, Math.min(shown, text.length)) : text;
}

/**
 * 简化版「深度思考」面板（非管理员）。
 *
 * 视觉与交互对齐主流「深度思考」：折叠条 + 灰色小字正文，流式追加、带光标。
 * 折叠判定用三态 `override`（`expandedThinking[id]` 的原始值）：
 * - `undefined`（用户没点过）→ 进行中默认展开，结束后自动折叠（把答案顶上来）；
 * - `true` / `false` → 完全尊重用户的选择（进行中也能手动收起）。
 */
function SimpleThinkingPanel({
  steps,
  streaming,
  override,
  onToggle,
}: {
  steps: ToolStep[];
  streaming: boolean;
  override: boolean | undefined;
  onToggle: () => void;
}) {
  const bodyRef = useRef<HTMLDivElement | null>(null);
  const hasRunning = steps.some((step) => step.status === 'running');
  const active = streaming || hasRunning;
  const lines = buildThinkingContent(steps);
  const isEmpty = lines.length === 0;
  const fullText = lines.join('\n');
  const visible = useTypewriter(fullText, active);

  useEffect(() => {
    const el = bodyRef.current;
    if (!el) return;
    if (el.scrollHeight - el.scrollTop - el.clientHeight < 32) el.scrollTop = el.scrollHeight;
  }, [visible, active]);

  if (isEmpty && !streaming) return null;
  const collapsed = override === undefined ? !active : !override;
  const durationMs = simpleThinkingDurationMs(steps);
  const durationText = !active && durationMs >= 1000 ? `用时 ${(durationMs / 1000).toFixed(1)} 秒` : '';
  return (
    <div className={`think-panel ${active ? 'running' : 'idle'} ${collapsed ? 'collapsed' : ''}`}>
      <button type="button" className="think-header" aria-expanded={!collapsed} onClick={onToggle}>
        <Brain size={14} />
        <span className="think-title">深度思考</span>
        {active ? <Loader2 size={12} className="spin" /> : null}
        <span className="think-status">{active ? '思考中' : durationText}</span>
        {!isEmpty ? (
          <ChevronDown size={14} className={`think-chevron ${collapsed ? '' : 'open'}`} aria-hidden="true" />
        ) : null}
      </button>
      {!collapsed ? (
        <div className="think-body" ref={bodyRef}>
          {isEmpty ? (
            <p className="think-text"><span className="think-cursor" />正在理解你的问题…</p>
          ) : (
            <p className="think-text">
              {visible}
              {active ? <span className="think-cursor" /> : null}
            </p>
          )}
        </div>
      ) : null}
    </div>
  );
}

function historyMessageToMessage(message: ChatSessionMessage): Message {
  if (message.role === 'user') {
    return { id: message.message_id, role: 'user', content: message.content };
  }
  return {
    id: message.message_id,
    role: 'assistant',
    content: message.content,
    citations: (message.citations || []) as Citation[],
    toolSteps: buildToolStepsFromTrace(message.retrieval_trace),
  };
}

function ChatPage({ user, onUserChange, onLogout, onOpenAdmin, onOpenGraph }: ChatPageProps) {
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [messages, setMessages] = useState<Message[]>(initialMessages);
  const [input, setInput] = useState('');
  const [isStreaming, setIsStreaming] = useState(false);
  const [userMenuOpen, setUserMenuOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [conversationMenu, setConversationMenu] = useState<{ id: string; right: number; top: number } | null>(null);
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState('');
  const [expandedCitations, setExpandedCitations] = useState<Record<string, boolean>>({});

  const [expandedCitationLists, setExpandedCitationLists] = useState<Record<string, boolean>>({});

  const [flashCitation, setFlashCitation] = useState<{ key: string; seq: number } | null>(null);
  const [expandedThinking, setExpandedThinking] = useState<Record<string, boolean>>({});
  const [roleContract, setRoleContract] = useState<ChatRoleContract | null>(null);
  const [activeQuestionCategory, setActiveQuestionCategory] = useState('');
  const [memoryPrefs, setMemoryPrefs] = useState<MemoryPreference | null>(null);
  const [memories, setMemories] = useState<MemoryItem[]>([]);
  const [memorySchema, setMemorySchema] = useState<'v1' | 'v2'>('v1');
  const [memoryLoading, setMemoryLoading] = useState(false);
  const [memoryMessage, setMemoryMessage] = useState('');
  const [showMemories, setShowMemories] = useState(false);
  const [clearingHistory, setClearingHistory] = useState(false);


  const [feedbackTarget, setFeedbackTarget] = useState<Message | null>(null);
  const [feedbackReasons, setFeedbackReasons] = useState<string[]>([]);
  const [feedbackComment, setFeedbackComment] = useState('');
  const [feedbackSubmitting, setFeedbackSubmitting] = useState(false);
  const [feedbackError, setFeedbackError] = useState('');

  const [copiedMessageId, setCopiedMessageId] = useState<string | null>(null);

  const resolvedMsgIdsRef = useRef<Record<string, string>>({});
  const [historyMessage, setHistoryMessage] = useState('');
  const [chatIdentity, setChatIdentity] = useState<ChatIdentity>('visitor');
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const userMenuRef = useRef<HTMLDivElement>(null);
  const conversationMenuRef = useRef<HTMLDivElement>(null);
  const composerRef = useRef<HTMLTextAreaElement>(null);
  const abortRef = useRef<AbortController | null>(null);


  const turnIdRef = useRef<string | null>(null);
  const lastEventSeqRef = useRef(0);
  const messagePanelRef = useRef<HTMLDivElement>(null);
  const pinnedToBottomRef = useRef(true);
  const historyCacheRef = useRef<Map<string, Message[]>>(new Map());
  const [loadingHistory, setLoadingHistory] = useState(false);


  const [confirmAsking, setConfirmAsking] = useState<{ messageId: string; token: string; deadline: number } | null>(null);
  const [clockNow, setClockNow] = useState(0);  // 秒表当前时刻（进度条据此收缩）

  const conversationIdRef = useRef<string | null>(null);

  const pendingClassificationRef = useRef<Record<string, unknown> | null>(null);

  const confirmRespondRef = useRef<((messageId: string, token: string, answer: ConfirmAnswer) => void) | null>(null);

  const activeConversation = useMemo(
    () => conversations.find((item) => item.id === activeConversationId),
    [activeConversationId, conversations],
  );

  const menuConversation = conversationMenu
    ? conversations.find((item) => item.id === conversationMenu.id)
    : undefined;

  useEffect(() => {
    const handleDocumentClick = (event: MouseEvent) => {
      const target = event.target as Node;
      if (userMenuRef.current && !userMenuRef.current.contains(target)) setUserMenuOpen(false);
      if (
        conversationMenuRef.current
        && !conversationMenuRef.current.contains(target)
        && !(target instanceof Element && target.closest('.conversation-more-button'))
      ) {
        setConversationMenu(null);
      }
    };
    const handleEscape = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setUserMenuOpen(false);
        setConversationMenu(null);
        setSettingsOpen(false);
      }
    };
    const handleScroll = () => setConversationMenu(null);
    document.addEventListener('mousedown', handleDocumentClick);
    document.addEventListener('keydown', handleEscape);
    window.addEventListener('scroll', handleScroll, true);
    window.addEventListener('resize', handleScroll);
    return () => {
      document.removeEventListener('mousedown', handleDocumentClick);
      document.removeEventListener('keydown', handleEscape);
      window.removeEventListener('scroll', handleScroll, true);
      window.removeEventListener('resize', handleScroll);
    };
  }, []);

  const isAdminUser = user.role === 'admin' || user.role === 'superadmin';
  const agentType = useMemo(() => {
    if (isAdminUser) return chatIdentity;
    if (user.role === 'researcher') return 'researcher';
    if (user.role === 'docent') return 'docent';
    return 'visitor';
  }, [chatIdentity, isAdminUser, user.role]);







  const showDetailedThinking = isAdminUser;

  useEffect(() => {
    let active = true;
    if (!user.token) return undefined;
    setRoleContract(null);
    getChatRoleContract(user.token, agentType)
      .then((contract) => {
        if (active) setRoleContract(contract);
      })
      .catch(() => undefined);
    return () => {
      active = false;
    };
  }, [agentType, user.token]);

  useEffect(() => {
    if (!user.token) return undefined;
    let active = true;
    fetchChatSessions(user.token)
      .then((sessions) => {
        if (active) {
          const serverItems = sessions.map((session): Conversation => ({
            id: session.session_id,
            title: session.title || '新对话',
            updatedAt: session.updated_at,
            preview: session.preview || '',
          }));
          setConversations((current) => {
            const merged = new Map<string, Conversation>();

            for (const item of current) {
              if (item.id.startsWith('pending-')) merged.set(item.id, item);
            }
            for (const item of serverItems) {
              if (!merged.has(item.id)) merged.set(item.id, item);
            }
            return [...merged.values()];
          });
        }
      })
      .catch(() => undefined);
    return () => {
      active = false;
    };
  }, [user.token]);

  const loadMemoryData = useCallback(async () => {
    if (!user.token) return;
    setMemoryLoading(true);
    setMemoryMessage('');
    try {
      const overview = await listMemories(user.token);
      setMemoryPrefs(overview.preferences);
      setMemories(overview.memories);
      setMemorySchema(overview.memory_schema === 'v2' ? 'v2' : 'v1');
    } catch {
      setMemoryMessage('无法读取记忆设置');
    } finally {
      setMemoryLoading(false);
    }
  }, [user.token]);

  useEffect(() => {
    if (!settingsOpen || !user.token) return;
    loadMemoryData();
  }, [settingsOpen, user.token, loadMemoryData]);

  const saveMemoryPref = useCallback(async (patch: Partial<MemoryPreference>) => {
    if (!user.token) return;
    setMemoryMessage('');
    try {
      const updated = await updateMemoryPreferences(user.token, patch);
      setMemoryPrefs((prev) => ({ ...(prev || updated), ...updated }));
      setMemoryMessage('已保存');
    } catch {
      setMemoryMessage('保存失败');
    }
  }, [user.token]);

  const toggleMemoryPref = useCallback((key: keyof MemoryPreference) => {
    if (!memoryPrefs) return;
    saveMemoryPref({ [key]: !memoryPrefs[key] });
  }, [memoryPrefs, saveMemoryPref]);


  const memoryTitle = useCallback((item: MemoryItem) => item.title || item.entity || '未命名记忆', []);
  const memoryContent = useCallback((item: MemoryItem) => item.content || item.preference || '', []);
  const memoryTypeLabel = useCallback((item: MemoryItem) => (
    item.type_label || MEMORY_TYPE_LABELS[item.memory_type] || MEMORY_TYPE_LABELS.semantic
  ), []);

  const memoryIdentifier = useCallback(
    (item: MemoryItem) => (memorySchema === 'v2' ? item.memory_id : (item.entity || item.memory_id)),
    [memorySchema],
  );

  const handleDeleteMemory = useCallback(async (item: MemoryItem) => {
    if (!user.token) return;
    setMemoryMessage('');
    const identifier = memoryIdentifier(item);
    try {
      await deleteMemory(user.token, identifier);
      setMemories((prev) => prev.filter((row) => memoryIdentifier(row) !== identifier));
      setMemoryMessage('已删除一条记忆');
      await loadMemoryData(); // 重拉保持一致（后端亦可能联动其他状态）
    } catch {
      setMemoryMessage('删除失败');
    }
  }, [user.token, loadMemoryData, memoryIdentifier]);

  const handleDeleteAllMemories = useCallback(async () => {
    if (!user.token) return;
    setMemoryMessage('');
    try {
      await deleteAllMemories(user.token);
      setMemories([]);
      setMemoryMessage('已清空全部记忆');
    } catch {
      setMemoryMessage('清空失败');
    }
  }, [user.token]);

  const handleClearChatHistory = useCallback(async () => {
    if (!user.token) return;
    if (!window.confirm('确定要清空当前账号的全部历史对话吗？此操作不可撤销。')) return;
    setClearingHistory(true);
    setHistoryMessage('');
    try {
      await deleteAllChatSessions(user.token);
      historyCacheRef.current.clear();
      setConversations([]);
      pinnedToBottomRef.current = true;
      setActiveConversationId(null);
      setMessages(initialMessages);
      setInput('');
      setHistoryMessage('已清空历史对话');
    } catch {
      setHistoryMessage('清空失败');
    } finally {
      setClearingHistory(false);
    }
  }, [user.token]);

  const standardQuestions = useMemo(
    () => roleContract?.standard_questions || [],
    [roleContract],
  );
  const questionCategories = useMemo(
    () => Array.from(new Set(standardQuestions.map((item) => item.category))),
    [standardQuestions],
  );
  const visibleQuestions = standardQuestions.length
    ? standardQuestions.filter((item) => item.category === activeQuestionCategory)
    : fallbackQuestions;

  useEffect(() => {
    setActiveQuestionCategory(standardQuestions[0]?.category || '');
  }, [standardQuestions]);

  useEffect(() => {
    if (activeConversationId) {
      historyCacheRef.current.set(activeConversationId, messages);
    }
  }, [activeConversationId, messages]);

  useEffect(() => {
    const el = messagePanelRef.current;
    if (!el) return;
    if (pinnedToBottomRef.current) {
      el.scrollTop = el.scrollHeight;
    }
  }, [messages]);

  const handleMessagePanelScroll = () => {
    const el = messagePanelRef.current;
    if (!el) return;
    pinnedToBottomRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
  };




  const settleAssistant = (msg: Message): Message => ({
    ...msg,
    streaming: false,
    toolSteps: (msg.toolSteps || []).map((step) =>
      step.status === 'running' ? { ...step, status: 'done' } : step,
    ),
  });

  /**
   * 本轮回答结束 → 自动折叠「思考过程」。
   *
   * 只在用户**没有**手动点过该面板时收敛（`expandedThinking[id]` 仍为 undefined）：
   * 用户显式展开过说明他要看过程，自动折叠不该抢走控制权（渲染侧以 `=== false`
   * 判定折叠，undefined 是"用户从未表态"的第三种状态）。
   */
  const autoCollapseThinking = (assistantId: string) => {
    setExpandedThinking((current) =>
      current[assistantId] === undefined ? { ...current, [assistantId]: false } : current,
    );
  };

  const updateAssistantById = (assistantId: string, updater: (msg: Message) => Message) => {
    setMessages((current) => current.map((item) => (item.id === assistantId ? updater(item) : item)));
  };

  const completeRunningTool = (
    assistantId: string,
    tool: string,
    input: Record<string, unknown>,
    matchId?: unknown,
  ) => {
    updateAssistantById(assistantId, (msg) => {
      const steps = msg.toolSteps || [];
      let target = -1;
      if (matchId !== undefined) {


        for (let i = steps.length - 1; i >= 0; i -= 1) {
          if (steps[i].tool === tool && (steps[i].input as Record<string, unknown> | undefined)?.sub_query_id === matchId) {
            target = i; break;
          }
        }
      } else {
        for (let i = steps.length - 1; i >= 0; i -= 1) {
          if (steps[i].tool === tool && steps[i].status === 'running') { target = i; break; }
        }
      }
      if (target < 0) return msg;
      const next = steps.slice();
      next[target] = { ...steps[target], status: 'done', input: { ...steps[target].input, ...input } };
      return { ...msg, toolSteps: next };
    });
  };

  /**
   * 渐进式进度步骤：同一条步骤就地刷新，缺失时新建。
   *
   * 用于"高频心跳、语义上是同一件事"的阶段（证据聚合有 collect/extract/… 多阶段，
   * 且每个子问题都会重来一遍）。若每条心跳都新增步骤，一次聚合会刷出十几个条目，
   * 反而看不清当前在哪一步。
   */
  const upsertProgressStep = (assistantId: string, tool: string, input: Record<string, unknown>) => {
    updateAssistantById(assistantId, (msg) => {
      const steps = msg.toolSteps || [];
      for (let i = steps.length - 1; i >= 0; i -= 1) {
        if (steps[i].tool === tool && steps[i].status === 'running') {
          const next = steps.slice();
          next[i] = { ...steps[i], input: { ...steps[i].input, ...input } };
          return { ...msg, toolSteps: next };
        }
      }
      return { ...msg, toolSteps: [...steps, { tool, status: 'running', input }] };
    });
  };

  const handleStreamEvent = (event: ChatStreamEvent, target: StreamTarget) => {
    switch (event.type) {
      case 'session': {
        const previousConversationId = conversationIdRef.current;
        const serverSessionId = event.session_id;


        if (!previousConversationId || !previousConversationId.startsWith('pending-')) break;
        setConversations((current) => current.map((item) => item.id === previousConversationId ? { ...item, id: serverSessionId } : item));
        if (previousConversationId !== serverSessionId) {
          const cached = historyCacheRef.current.get(previousConversationId);
          if (cached) historyCacheRef.current.set(serverSessionId, cached);
          historyCacheRef.current.delete(previousConversationId);
        }
        if (target.isNewConversation) setActiveConversationId(serverSessionId);
        conversationIdRef.current = serverSessionId;
        break;
      }
      case 'context_resolve':


        updateAssistantById(target.assistantId, (msg) => ({
          ...msg,
          toolSteps: [...(msg.toolSteps || []), {
            tool: 'context_resolve',
            status: 'done',
            input: { original: event.original, resolved_question: event.resolved_question },
          }],
        }));
        break;
      case 'tool_start':
        updateAssistantById(target.assistantId, (msg) => ({
          ...msg,

          toolSteps: [...(msg.toolSteps || []), { tool: event.tool, label: event.label, status: 'running', use_graph: event.use_graph, input: { ...event.input, ...(event.sub_query_id != null ? { sub_query_id: event.sub_query_id } : {}) } }],
        }));
        break;
      case 'intent_gate':



        updateAssistantById(target.assistantId, (msg) => {
          const steps = msg.toolSteps || [];
          const gateInput = {
            decision: event.decision,
            confidence: event.confidence,
            reason: event.reason,
            source: event.source,
            split: event.split,
            clause_display: event.clause_display,
          };
          for (let i = steps.length - 1; i >= 0; i -= 1) {
            if (steps[i].tool === 'intent_gate' && steps[i].status === 'running') {
              const next = steps.slice();
              next[i] = { ...steps[i], status: 'done', input: { ...steps[i].input, ...gateInput } };
              return { ...msg, toolSteps: next };
            }
          }
          return { ...msg, toolSteps: [...steps, { tool: 'intent_gate', status: 'done', input: gateInput }] };
        });
        break;
      case 'intent_confirm': {


        if (event.stage === 'request') {
          const seconds = Number(event.timeout_seconds) > 0 ? Number(event.timeout_seconds) : 20;
          const groups: ConfirmGroups = {
            retrieval: event.groups?.retrieval || [],
            non_retrieval: event.groups?.non_retrieval || [],
          };

          const resolved = event.resolved_groups as ConfirmGroups | undefined;
          const resolvedGroups: ConfirmGroups | undefined =
            resolved && Array.isArray(resolved.retrieval) && Array.isArray(resolved.non_retrieval)
              ? { retrieval: resolved.retrieval, non_retrieval: resolved.non_retrieval }
              : undefined;
          updateAssistantById(target.assistantId, (msg) => ({
            ...msg,
            confirm: {
              token: event.confirm_token || '',
              round: Number(event.round) || 0,
              maxRounds: Number(event.max_rounds) || 3,
              timeoutSeconds: seconds,
              groups,
              resolvedGroups,
              confidence: Number(event.confidence) || 0,
              reason: event.reason || '',
              deadline: Date.now() + seconds * 1000,

              previous: msg.confirm?.groups,
              status: 'asking',
            },
          }));
          setConfirmAsking({
            messageId: target.assistantId,
            token: event.confirm_token || '',
            deadline: Date.now() + seconds * 1000,
          });
          break;
        }
        updateAssistantById(target.assistantId, (msg) => {
          if (!msg.confirm) return msg;  // 无卡片（旧历史/异常帧）时不虚构
          return { ...msg, confirm: { ...msg.confirm, action: event.action || '', status: 'resolved' } };
        });
        break;
      }
      case 'classification':



        pendingClassificationRef.current = {
          workflow: event.workflow,
          confidence: event.confidence,
          reason: event.reason,
          source: event.source,
          sub_queries: event.sub_queries,
          synthesis: event.synthesis,
          depth: event.depth,
          note: event.note,
        };
        break;
      case 'light_gate':


        completeRunningTool(target.assistantId, 'light_gate', {
          quality: event.quality,
          sufficient: event.sufficient,
          reason: event.reason,
          source: event.source,
        });
        break;
      case 'plan':
        completeRunningTool(target.assistantId, 'planner', {
          route: event.route,
          query: event.query,
          reason: event.reason,
          confidence: event.confidence,
          source: event.source,
          ...(event.workflow ? { workflow: event.workflow } : {}),




          ...(event.classification
            ? { classification: event.classification }
            : pendingClassificationRef.current
              ? { classification: pendingClassificationRef.current }
              : {}),
        });
        break;
      case 'rewrite':
        completeRunningTool(target.assistantId, 'query_rewrite', {
          query: event.rewritten_query,
          search_keywords: event.search_keywords,
        });
        break;
      case 'quality_gate':
        completeRunningTool(target.assistantId, 'quality_gate', {
          quality: event.quality,
          sufficient: event.sufficient,
          next_tool: event.next_tool,
          reason: event.reason,
          source: event.source,
        });
        break;
      case 'agenda_advance':

        updateAssistantById(target.assistantId, (msg) => ({
          ...msg,
          toolSteps: [...(msg.toolSteps || []), {
            tool: 'agenda_advance',
            status: 'done',
            input: {
              index: event.index,
              total: event.total,
              query: event.query,
              completed_reason: event.completed_reason,
            },
          }],
        }));
        break;
      case 'sub_queries':
        updateAssistantById(target.assistantId, (msg) => ({
          ...msg,
          toolSteps: [...(msg.toolSteps || []), {
            tool: 'sub_query_plan',
            status: 'done',
            input: {
              items: (event.items || []).map((item) => item.query),
              mode: event.mode,
              workflow: event.workflow,
            },
          }],
        }));
        break;
      case 'sub_query_start':


        updateAssistantById(target.assistantId, (msg) => {
          const steps = msg.toolSteps || [];
          const existing = steps.findIndex(
            (step) => step.tool === 'sub_query' && (step.input as Record<string, unknown> | undefined)?.sub_query_id === event.id,
          );
          if (existing >= 0) {
            const next = steps.slice();
            next[existing] = { ...next[existing], status: 'running', input: { ...(next[existing].input as Record<string, unknown>), query: event.query, ...(event.qtype ? { qtype: event.qtype } : {}) } };
            return { ...msg, toolSteps: next };
          }
          return {
            ...msg,
            toolSteps: [...steps, {
              tool: 'sub_query',
              status: 'running',

              input: { query: event.query, sub_query_id: event.id, ...(event.qtype ? { qtype: event.qtype } : {}) },
            }],
          };
        });
        break;
      case 'sub_query_end':



        completeRunningTool(
          target.assistantId,
          'sub_query',
          {
            hit_count: event.hit_count,
            answer: event.answer || '',
            sub_query_id: event.id,
          },
          event.id,
        );




        updateAssistantById(target.assistantId, (msg) => {
          const steps = msg.toolSteps || [];
          const idx = steps.findIndex(
            (step) => step.tool === 'sub_query' && (step.input as Record<string, unknown> | undefined)?.sub_query_id === event.id,
          );
          if (idx < 0 || idx === steps.length - 1) return msg;
          const next = steps.slice();
          const [card] = next.splice(idx, 1);
          next.push(card);
          return { ...msg, toolSteps: next };
        });
        break;
      case 'aggregate_progress': {



        const progressStage = typeof (event as { stage?: unknown }).stage === 'string'
          ? (event as { stage: string }).stage
          : '';
        if (progressStage === 'plan' || progressStage === 'replan' || progressStage === 'shadow-plan') {
          updateAssistantById(target.assistantId, (msg) => ({
            ...msg,
            toolSteps: [...(msg.toolSteps || []), {
              tool: 'evidence_aggregate',
              status: 'done' as const,
              input: { ...event } as Record<string, unknown>,
            }],
          }));
        } else {

          upsertProgressStep(target.assistantId, 'evidence_aggregate', { ...event } as Record<string, unknown>);
        }
        break;
      }
      case 'evidence_pool':
        updateAssistantById(target.assistantId, (msg) => ({
          ...msg,
          toolSteps: [...(msg.toolSteps || []), {
            tool: 'evidence_pool',
            status: 'done',
            input: { ...event } as Record<string, unknown>,
          }],
        }));
        break;
      case 'tool_end':
        updateAssistantById(target.assistantId, (msg) => {
          const steps = msg.toolSteps || [];
          let idx = -1;  // 注意：不能叫 target，会遮蔽本函数的流目标参数


          if (event.sub_query_id != null) {
            for (let i = steps.length - 1; i >= 0; i -= 1) {
              if (
                steps[i].tool === event.tool &&
                (steps[i].input as Record<string, unknown> | undefined)?.sub_query_id === event.sub_query_id
              ) { idx = i; break; }
            }
          }
          if (idx < 0) {
            for (let i = steps.length - 1; i >= 0; i -= 1) {
              if (steps[i].tool === event.tool && steps[i].status === 'running') { idx = i; break; }
            }
          }
          if (idx < 0) {
            for (let i = steps.length - 1; i >= 0; i -= 1) {
              if (steps[i].status === 'running') { idx = i; break; }
            }
          }
          if (idx < 0) return msg;
          const next = steps.slice();
          next[idx] = {
            ...steps[idx],
            status: 'done',
            duration_ms: event.duration_ms,
            hit_count: event.hit_count,
            use_graph: typeof event.use_graph === 'boolean' ? event.use_graph : steps[idx].use_graph,
            result: event.result,
            summary: typeof event.summary === 'string' ? event.summary : steps[idx].summary,
          };
          return { ...msg, toolSteps: next };
        });
        break;
      case 'delta':


        updateAssistantById(target.assistantId, (msg) => ({ ...msg, content: msg.content + event.content }));
        break;
      case 'answer_draft':


        updateAssistantById(target.assistantId, (msg) => {
          const steps = msg.toolSteps || [];
          let idx = -1;  // 注意：不能叫 target，会遮蔽本函数的流目标参数
          for (let i = steps.length - 1; i >= 0; i -= 1) {
            if (steps[i].tool === 'reflection' && steps[i].status === 'running') { idx = i; break; }
          }
          if (idx < 0) return msg;
          const next = steps.slice();
          next[idx] = { ...steps[idx], draft: (steps[idx].draft || '') + event.content };
          return { ...msg, toolSteps: next };
        });
        break;
      case 'answer_revision':


        updateAssistantById(target.assistantId, (msg) => ({ ...msg, content: event.content }));
        break;
      case 'reflection':



        upsertProgressStep(target.assistantId, 'reflection', {
          round: event.round,
          verdict: event.verdict,
          issues: event.issue_count,
          high: event.high_count,
          degraded: event.degraded,
          reason: event.reason,
        });
        break;
      case 'citations':
        updateAssistantById(target.assistantId, (msg) => ({ ...msg, citations: event.items as Citation[] }));
        break;
      case 'error':
        updateAssistantById(target.assistantId, (msg) => ({ ...settleAssistant(msg), error: event.message }));
        autoCollapseThinking(target.assistantId);  // 出错也算本轮结束：折叠过程，把错误顶到前面
        break;
      case 'done':
        updateAssistantById(target.assistantId, settleAssistant);
        autoCollapseThinking(target.assistantId);  // 答案输出完成 → 自动折叠思考过程
        break;
      default:


        if (import.meta.env.DEV) {
          console.warn('[chat-stream] 未处理的事件类型：', (event as { type?: string }).type, event);
        }
        break;
    }
  };

  const sendMessage = async () => {
    const text = input.trim();


    if (!text || isStreaming || confirmAsking || !user.token) return;
    await sendText(text, true);
  };

  /**
   * 发送一条文本（sendMessage 与「重新生成」共用的出口）。
   * @param clearInput 仅当文本来自输入框时清空草稿——重新生成复用历史 user 消息，
   * 不能顺手把用户正在输入的新草稿冲掉。
   */
  const sendText = async (text: string, clearInput: boolean) => {


    if (!text || isStreaming || confirmAsking || !user.token) return;
    pinnedToBottomRef.current = true;
    const time = Date.now();
    const assistantId = `a-${time}`;
    const userMessage: Message = { id: `u-${time}`, role: 'user', content: text };
    const assistantMessage: Message = {
      id: assistantId,
      role: 'assistant',
      content: '',
      toolSteps: [],
      streaming: true,
    };

    const isNewConversation = activeConversationId === null;
    let conversationId = activeConversationId;
    if (isNewConversation) {
      conversationId = `pending-${time}`;
      setConversations((current) => [{
        id: conversationId!,
        title: text.length > 18 ? `${text.slice(0, 18)}…` : text,
        updatedAt: '刚刚',
        preview: text,
      }, ...current]);
      setActiveConversationId(conversationId);
    } else {
      setConversations((current) => current.map((item) => item.id === conversationId ? { ...item, updatedAt: '刚刚', preview: text } : item));
    }
    setMessages((current) => [...current, userMessage, assistantMessage]);
    if (clearInput) setInput('');
    setIsStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;
    turnIdRef.current = null;
    lastEventSeqRef.current = 0;


    conversationIdRef.current = conversationId;
    pendingClassificationRef.current = null;

    try {
      await streamChat(
        user.token,
        text,
        activeConversationId?.startsWith('qa_') ? activeConversationId : null,
        agentType,
        (event) => handleStreamEvent(event, { assistantId, isNewConversation }),
        controller.signal,
        {
          onTurnId: (turnId) => { turnIdRef.current = turnId; },
          onEventId: (seq) => { lastEventSeqRef.current = seq; },
        },
      );
    } catch (error) {
      if ((error as Error).name !== 'AbortError') {


        const reattachSession = conversationId?.startsWith('qa_') ? conversationId : null;
        const pendingTurnId = turnIdRef.current;
        if (reattachSession && pendingTurnId) {
          try {
            await reattachChatTurn(
              user.token,
              reattachSession,
              pendingTurnId,
              lastEventSeqRef.current,
              (event) => handleStreamEvent(event, { assistantId, isNewConversation }),
            );
            return; // 续播成功，finally 照常收尾，不显示错误
          } catch {

          }
        }
        updateAssistantById(assistantId, (msg) => ({
          ...settleAssistant(msg),
          error: (error as Error).message || '发送失败',
        }));
      }
    } finally {
      updateAssistantById(assistantId, settleAssistant);
      setIsStreaming(false);
      abortRef.current = null;
      turnIdRef.current = null;
    }
  };

  /**
   * 把用户回应送回服务端并继续消费事件（同一张助手消息继续生长）。
   *
   * 三个回应来源共用这一条出口：点「确认」、点「不对」、20s 进度条归零自动发 timeout。
   * 服务端会在挂起后校验线程状态，因此重复提交是安全的（返回 duplicate 不重跑）。
   */
  const respondToConfirm = async (messageId: string, token: string, answer: ConfirmAnswer) => {
    if (!user.token) return;
    const sessionId = conversationIdRef.current;

    if (!sessionId || !sessionId.startsWith('qa_')) return;
    setConfirmAsking(null);  // 先停表：手动点击与自动超时共用此出口，防止二次提交
    updateAssistantById(messageId, (msg) =>
      msg.confirm ? { ...msg, confirm: { ...msg.confirm, answer, status: 'answering' } } : msg,
    );
    const controller = new AbortController();
    abortRef.current = controller;
    setIsStreaming(true);
    try {
      await resumeChat(
        user.token,

        { session_id: sessionId, confirm_token: token, answer, agent_type: agentType, research_mode: agentType === 'researcher' },
        (event) => handleStreamEvent(event, { assistantId: messageId, isNewConversation: false }),
        controller.signal,
        {
          onTurnId: (turnId) => { turnIdRef.current = turnId; },
          onEventId: (seq) => { lastEventSeqRef.current = seq; },
        },
      );
    } catch (error) {
      if ((error as Error).name !== 'AbortError') {

        const pendingTurnId = turnIdRef.current;
        if (pendingTurnId) {
          try {
            await reattachChatTurn(
              user.token,
              sessionId,
              pendingTurnId,
              lastEventSeqRef.current,
              (event) => handleStreamEvent(event, { assistantId: messageId, isNewConversation: false }),
            );
            return;
          } catch {

          }
        }
        updateAssistantById(messageId, (msg) => ({
          ...settleAssistant(msg),
          error: (error as Error).message || '确认后继续失败',
        }));
      }
    } finally {
      updateAssistantById(messageId, settleAssistant);
      setIsStreaming(false);
      abortRef.current = null;
      turnIdRef.current = null;
    }
  };

  useEffect(() => {
    confirmRespondRef.current = respondToConfirm;
  });






  /** 解析服务端 message_id：历史消息自带 msg_ id；流式新消息须回查会话历史匹配。 */
  const resolveBackendMessageId = useCallback(async (message: Message): Promise<string | null> => {
    if (message.id.startsWith('msg_')) return message.id;
    const cached = resolvedMsgIdsRef.current[message.id];
    if (cached) return cached;
    const sessionId = activeConversationId?.startsWith('qa_')
      ? activeConversationId
      : conversationIdRef.current;
    if (!user.token || !sessionId || !sessionId.startsWith('qa_')) return null;
    try {
      const serverMessages = await fetchChatSessionMessages(user.token, sessionId);
      const assistants = serverMessages.filter((item) => item.role === 'assistant');


      const matched = [...assistants].reverse().find((item) => item.content === message.content)
        || assistants[assistants.length - 1];
      if (matched) {
        resolvedMsgIdsRef.current[message.id] = matched.message_id;
        return matched.message_id;
      }
    } catch {
      return null; // 回查失败：按未解析处理，用户再点一次时重试
    }
    return null;
  }, [user.token, activeConversationId]);

  /** 提交反馈；返回 null 表示无法定位消息（网络/会话态问题），调用方回滚本地状态。 */
  const submitFeedback = useCallback(async (
    message: Message,
    rating: 1 | -1,
    reasons: string[],
    comment: string,
  ): Promise<boolean> => {
    if (!user.token) return false;
    const messageId = await resolveBackendMessageId(message);
    if (!messageId) return false;
    const sessionId = activeConversationId?.startsWith('qa_')
      ? activeConversationId
      : conversationIdRef.current;
    if (!sessionId || !sessionId.startsWith('qa_')) return false;
    try {
      await submitMessageFeedback(user.token, {
        session_id: sessionId,
        message_id: messageId,
        rating,
        reasons,
        comment: comment || undefined,
      });
      return true;
    } catch {
      return false;
    }
  }, [user.token, activeConversationId, resolveBackendMessageId]);

  const handleLike = useCallback(async (message: Message) => {
    if (message.feedback === 'like') return; // 已点赞：不重复提交（取消语义暂不开放）
    setMessages((current) => current.map((item) => (
      item.id === message.id ? { ...item, feedback: 'like' } : item
    )));
    const ok = await submitFeedback(message, 1, [], '');
    if (!ok) {
      setMessages((current) => current.map((item) => (
        item.id === message.id ? { ...item, feedback: undefined } : item
      )));
    }
  }, [submitFeedback]);

  const handleDislikeClick = useCallback((message: Message) => {
    if (message.feedback === 'dislike') return; // 已点踩：不重复打开表单
    setFeedbackTarget(message);
    setFeedbackReasons([]);
    setFeedbackComment('');
    setFeedbackError('');
  }, []);

  /** 点踩表单提交：至少一个原因或一句说明（与后端校验同口径）。 */
  const handleDislikeSubmit = useCallback(async () => {
    if (!feedbackTarget || feedbackSubmitting) return;
    if (!feedbackReasons.length && !feedbackComment.trim()) {
      setFeedbackError('请至少选择一个原因，或填写一句说明');
      return;
    }
    setFeedbackSubmitting(true);
    setFeedbackError('');
    const target = feedbackTarget;
    const ok = await submitFeedback(target, -1, feedbackReasons, feedbackComment.trim());
    setFeedbackSubmitting(false);
    if (ok) {
      setMessages((current) => current.map((item) => (
        item.id === target.id ? { ...item, feedback: 'dislike' } : item
      )));
      setFeedbackTarget(null); // 提交成功关表单
    } else {
      setFeedbackError('提交失败，请稍后重试');
    }
  }, [feedbackTarget, feedbackReasons, feedbackComment, feedbackSubmitting, submitFeedback]);

  const handleCopyMessage = useCallback((message: Message) => {
    const markCopied = () => {
      setCopiedMessageId(message.id);
      window.setTimeout(() => {
        setCopiedMessageId((current) => (current === message.id ? null : current));
      }, 1600);
    };
    if (navigator.clipboard?.writeText) {
      navigator.clipboard.writeText(message.content).then(markCopied, markCopied); // 失败也回显：至少按钮有响应
    } else {
      markCopied(); // 无 clipboard API（非安全上下文）：只做回显，静默降级
    }
  }, []);


  const handleRegenerate = async (message: Message) => {
    if (isStreaming || confirmAsking || !user.token) return;
    const index = messages.findIndex((item) => item.id === message.id);
    if (index < 0) return;
    let source: Message | undefined;
    for (let i = index - 1; i >= 0; i -= 1) {
      if (messages[i].role === 'user') { source = messages[i]; break; }
    }
    if (!source) return; // 没有前置提问（如欢迎语）：不重新生成
    await sendText(source.content, false);
  };



  useEffect(() => {
    if (!confirmAsking) return;
    setClockNow(Date.now());
    const timer = window.setInterval(() => {
      if (Date.now() < confirmAsking.deadline) {
        setClockNow(Date.now());
        return;
      }
      window.clearInterval(timer);  // 先停表再发，避免同一轮重复提交
      void confirmRespondRef.current?.(confirmAsking.messageId, confirmAsking.token, 'timeout');
    }, 200);
    return () => window.clearInterval(timer);
  }, [confirmAsking]);

  /**
   * 放弃待回应的确认（切换/新建会话时调用）。
   *
   * 不这样做会有两个真实故障：① 20s 后计时器仍会把 resume 发出去，而 `conversationIdRef`
   * 已指向新会话 → 请求落到**错误的会话**上；② 恢复段回传的 session 事件会尝试改名，
   * 把新会话的 ID 改成旧会话的 ID。
   * 放弃后服务端那条挂起线程由 Celery 清扫回收（TTL 3600s），因此不需要"补发一条答复"。
   */
  const abandonPendingConfirm = () => {
    setConfirmAsking(null);
    setMessages((current) => current.map((msg) =>
      msg.confirm?.status === 'asking'
        ? { ...msg, confirm: { ...msg.confirm, status: 'resolved', action: 'abandoned' } }
        : msg,
    ));
  };

  const stopStreaming = () => {
    abortRef.current?.abort();
    setIsStreaming(false);
    turnIdRef.current = null; // 主动离开当前流：不再从旧回合续播，避免阻塞其他会话的直播接续
  };

  const createConversation = () => {
    abandonPendingConfirm();
    stopStreaming();
    pinnedToBottomRef.current = true;
    setLoadingHistory(false);
    setActiveConversationId(null);
    setMessages(initialMessages);
    setInput('');
    setMobileNavOpen(false);
  };

  /**
   * 重进会话时接续服务端仍在输出的回合（断连续传的"直播"入口）。
   *
   * 回合与连接解耦后，用户刷新/离开页面推理照常进行；这里发现进行中的回合
   * 就追加一条流式助手消息并从序号 0 全量重播（重播内容与真实时间线一致，
   * 末尾自然到达 done/error 终态）。回合已结束或刚被清理时静默跳过，
   * 用户看到的仍是已落库的历史消息。
   */
  const attachActiveTurn = async (sessionId: string) => {
    if (!user.token || !sessionId.startsWith('qa_')) return;
    if (turnIdRef.current) return; // 已有回合在接续（防重复挂载）
    let info: ActiveTurnInfo;
    try {
      info = await fetchActiveChatTurn(user.token, sessionId);
    } catch {
      return; // 发现失败按"无进行中回合"处理，不影响历史展示
    }
    if (!info.turn_id) return;




    const cached = historyCacheRef.current.get(sessionId);
    const last = cached?.[cached.length - 1];
    const replaceId = last && last.role === 'assistant' && !last.content && !last.confirm
      ? last.id
      : null;
    const assistantId = replaceId ?? `a-${Date.now()}`;
    turnIdRef.current = info.turn_id;
    lastEventSeqRef.current = 0;
    pinnedToBottomRef.current = true;
    if (replaceId) {
      setMessages((current) => current.map((item) => (
        item.id === replaceId
          ? { ...item, content: '', citations: undefined, error: undefined, toolSteps: [], streaming: true }
          : item
      )));
    } else {
      setMessages((current) => [
        ...current,
        { id: assistantId, role: 'assistant', content: '', toolSteps: [], streaming: true },
      ]);
    }
    setIsStreaming(true);
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      await reattachChatTurn(
        user.token,
        sessionId,
        info.turn_id,
        0,
        (event) => handleStreamEvent(event, { assistantId, isNewConversation: false }),
        controller.signal,
      );
    } catch {

    } finally {


      updateAssistantById(assistantId, settleAssistant);
      autoCollapseThinking(assistantId);
      setIsStreaming(false);
      turnIdRef.current = null;
      abortRef.current = null;
    }
  };

  const openConversation = (conversationId: string) => {
    abandonPendingConfirm();
    stopStreaming();
    setInput('');
    setMobileNavOpen(false);
    if (!user.token) return;
    pinnedToBottomRef.current = true;
    const cached = historyCacheRef.current.get(conversationId);
    if (cached) {
      setActiveConversationId(conversationId);
      setMessages(cached);
      setLoadingHistory(false);
      void attachActiveTurn(conversationId); // 缓存路径同样要接续进行中的回合
      return;
    }
    if (!conversationId.startsWith('qa_')) {
      setActiveConversationId(conversationId);
      setMessages(initialMessages);
      setLoadingHistory(false);
      return;
    }
    setLoadingHistory(true);
    setActiveConversationId(conversationId);
    fetchChatSessionMessages(user.token, conversationId)
      .then(async (history) => {
        const loaded = history.map(historyMessageToMessage);
        const restored = loaded.length ? loaded : initialMessages;
        historyCacheRef.current.set(conversationId, restored);
        setMessages(restored);
        await attachActiveTurn(conversationId);
      })
      .catch(() => {
        historyCacheRef.current.set(conversationId, initialMessages);
        setMessages(initialMessages);
      })
      .finally(() => setLoadingHistory(false));
  };

  const applySuggestion = (question: string) => {
    setInput(question);
    composerRef.current?.focus();
  };

  const openConversationMenu = (event: ReactMouseEvent<HTMLButtonElement>, id: string) => {
    event.stopPropagation();
    const rect = event.currentTarget.getBoundingClientRect();
    setConversationMenu({
      id,
      right: window.innerWidth - rect.right,
      top: rect.bottom + 8,
    });
  };

  const startRename = (id: string) => {
    const item = conversations.find((conversation) => conversation.id === id);
    setRenamingId(id);
    setRenameDraft(item?.title ?? '');
    setConversationMenu(null);
  };

  const saveRename = () => {
    const text = renameDraft.trim();
    if (renamingId && text) {
      setConversations((current) => current.map((item) => item.id === renamingId ? { ...item, title: text } : item));
    }
    setRenamingId(null);
    setRenameDraft('');
  };

  const togglePin = (id: string) => {
    setConversations((current) => {
      const next = current.map((item) => item.id === id ? { ...item, pinned: !item.pinned } : item);
      return [...next.filter((item) => item.pinned), ...next.filter((item) => !item.pinned)];
    });
    setConversationMenu(null);
  };

  const deleteConversation = (id: string) => {
    historyCacheRef.current.delete(id);
    setConversations((current) => current.filter((item) => item.id !== id));
    if (activeConversationId === id) {
      pinnedToBottomRef.current = true;
      setActiveConversationId(null);
      setMessages(initialMessages);
      setInput('');
    }
    setConversationMenu(null);
  };

  const renderThinking = (steps: ToolStep[], streaming: boolean, messageId: string) => {
    const hasRunning = steps.some((step) => step.status === 'running');
    const isEmpty = steps.length === 0;
    if (isEmpty && !streaming) return null;

    const collapsed = !streaming && !hasRunning && !isEmpty && expandedThinking[messageId] === false;
    return (
      <div className={`thinking-panel ${hasRunning ? 'running' : 'idle'} ${collapsed ? 'collapsed' : ''}`}>
        <button
          type="button"
          className="thinking-header"
          aria-expanded={!collapsed}
          onClick={() => setExpandedThinking((current) => ({ ...current, [messageId]: !current[messageId] }))}
        >
          <Brain size={14} />
          <span className="thinking-title">思考过程</span>
          {hasRunning ? <Loader2 size={12} className="spin" /> : null}
          <span className="thinking-status">
            {hasRunning ? '正在思考...' : (isEmpty ? '' : '思考完成')}
          </span>
          {!hasRunning && !isEmpty ? (
            <ChevronDown size={14} className={`thinking-chevron ${collapsed ? '' : 'open'}`} aria-hidden="true" />
          ) : null}
        </button>
        {!collapsed ? (
          <>
            {isEmpty && streaming ? (
              <div className="thinking-empty"><span className="thinking-cursor" />正在分析问题...</div>
            ) : null}
            {!isEmpty ? (
              <div className="thinking-panel-body">
                {steps.map((step, index) => {


                  const desc = describeThinkingStep(step, steps.some((s) => s.tool === 'agenda_advance'));
                  const duration = step.status === 'done' && step.duration_ms != null
                    ? (step.duration_ms >= 1000 ? `${(step.duration_ms / 1000).toFixed(1)} 秒` : `${Math.round(step.duration_ms)} 毫秒`)
                    : '';
                  return (
                    <div key={index} className={`thinking-step ${step.status}`}>
                      <span className="thinking-step-icon">
                        {step.status === 'running' ? <Loader2 size={12} className="spin" /> : <Check size={12} />}
                      </span>
                      <div className="thinking-step-body">
                        <span className="thinking-step-title">
                          {desc.title}
                          {duration ? <em className="thinking-step-time">{duration}</em> : null}
                        </span>
                        {desc.details.filter(Boolean).map((line, lineIndex) => (
                          <span key={lineIndex} className="thinking-step-detail">{line}</span>
                        ))}
                        {step.status === 'done' && describeThinkingResult(step)}
                        {step.draft ? (



                          <div className="thinking-draft">
                            <span className="thinking-draft-tag">草稿预览</span>
                            {step.draft}
                          </div>
                        ) : null}
                      </div>
                    </div>
                  );
                })}
              </div>
            ) : null}
          </>
        ) : null}
      </div>
    );
  };

  /**
   * 简化版「深度思考」渲染入口（非管理员：研究人员 / 游客 / 讲解员）。
   *
   * 与详细版 renderThinking 并存：同一份 `ToolStep[]` 数据，管理员看结构化步骤，
   * 其余角色看浅显的连续思考文案——渲染层收口，后端事件契约与留库轨迹均不变。
   * 折叠语义与详细版相反（详细版默认展开，本版默认折叠），前者面向排障、后者面向阅读。
   */
  const renderSimpleThinking = (steps: ToolStep[], streaming: boolean, messageId: string) => (
    <SimpleThinkingPanel
      steps={steps}
      streaming={streaming}
      override={expandedThinking[messageId]}
      onToggle={() => setExpandedThinking((current) => ({ ...current, [messageId]: !(current[messageId] === true) }))}
    />
  );

  /**
   * 混合意图确认卡片（HITL）。
   *
   * 服务端一旦挂起，SSE 就结束了——这张卡片是"本次提问尚未结束"的唯一可见证据，
   * 也是 20s 超时能送达服务端的唯一通道（进度条不是装饰，是功能件）。
   */
  const renderConfirmCard = (message: Message) => {
    const confirm = message.confirm;
    if (!confirm) return null;



    if (confirm.status === 'resolved') return null;
    const asking = confirm.status === 'asking';
    const totalMs = Math.max(1, confirm.timeoutSeconds * 1000);
    const remainingMs = asking ? Math.max(0, confirm.deadline - clockNow) : 0;
    const remainingSec = Math.ceil(remainingMs / 1000);
    const progress = asking ? Math.max(0, Math.min(1, remainingMs / totalMs)) : 0;
    const exhausted = confirm.round >= confirm.maxRounds;  // 重拆预算已用尽：只能确认或等超时
    const previous = confirm.previous;
    const hasPrevious = Boolean(previous && (previous.retrieval.length || previous.non_retrieval.length));

    const displayOf = (list: string[], resolvedList?: string[]) => (item: string, i: number) =>
      (resolvedList && resolvedList.length === list.length ? resolvedList[i] : null) || item;
    const retrievalDisplay = confirm.groups.retrieval.map(
      displayOf(confirm.groups.retrieval, confirm.resolvedGroups?.retrieval),
    );
    const nonRetrievalDisplay = confirm.groups.non_retrieval.map(
      displayOf(confirm.groups.non_retrieval, confirm.resolvedGroups?.non_retrieval),
    );
    return (
      <div className={`confirm-card ${confirm.status}`}>
        <div className="confirm-head">
          <span className="confirm-title"><Search size={14} />需要确认问题拆分</span>
          {confirm.round > 0 ? (
            <span className="confirm-round">已重新拆分 {confirm.round}/{confirm.maxRounds} 次</span>
          ) : null}
        </div>
        <p className="confirm-hint">
          你的问题里既有需要查阅文献的部分，也有可以直接回答的部分。下面这样拆对吗？
        </p>
        <div className="confirm-groups">
          <div className="confirm-group retrieval">
            <span className="confirm-group-label"><Search size={12} />需要查阅文献</span>
            <ul>
              {retrievalDisplay.map((item, i) => <li key={i}>{item}</li>)}
            </ul>
          </div>
          <div className="confirm-group non-retrieval">
            <span className="confirm-group-label"><MessageCircleMore size={12} />直接回答</span>
            <ul>
              {nonRetrievalDisplay.map((item, i) => <li key={i}>{item}</li>)}
            </ul>
          </div>
        </div>
        {hasPrevious && previous ? (
          <div className="confirm-previous">
            上一轮（你已否决）：
            {previous.retrieval.length ? `检索 ${previous.retrieval.join('｜')}` : ''}
            {previous.retrieval.length && previous.non_retrieval.length ? ' · ' : ''}
            {previous.non_retrieval.length ? `直接回答 ${previous.non_retrieval.join('｜')}` : ''}
          </div>
        ) : null}
        {asking ? (
          <>
            <div className="confirm-actions">
              <button type="button" className="confirm-yes" onClick={() => respondToConfirm(message.id, confirm.token, 'yes')}>
                <Check size={14} />拆分正确，继续
              </button>
              <button
                type="button"
                className="confirm-no"
                disabled={exhausted}
                title={exhausted ? '重新拆分已达上限，将改按整条检索作答' : '换一种拆分方式'}
                onClick={() => respondToConfirm(message.id, confirm.token, 'no')}
              >
                拆分不对，重试
              </button>
            </div>
            <div className="confirm-timeout">
              <div className="confirm-progress" aria-hidden="true">
                <span style={{ width: `${progress * 100}%` }} />
              </div>
              <span className="confirm-timeout-text">
                <Clock3 size={12} />
                {exhausted
                  ? `${remainingSec} 秒内未回应将按原分组继续（重拆次数已用尽）`
                  : `${remainingSec} 秒内未回应将按原分组继续`}
              </span>
            </div>
          </>
        ) : (
          <div className="confirm-status">
            {confirm.status === 'answering' ? <Loader2 size={12} className="spin" /> : null}
            {confirm.status === 'answering'
              ? '已提交，正在处理…'
              : (confirmLiveLabels[confirm.action || ''] || '已处理')}
          </div>
        )}
      </div>
    );
  };



  const groupCitations = (citations: Citation[]): Array<{ key: string; members: Citation[] }> => {
    const groups: Array<{ key: string; members: Citation[] }> = [];
    const byKey = new Map<string, { key: string; members: Citation[] }>();
    citations.forEach((citation) => {
      const isTriple = citation.candidate_type === 'graph_triple';
      const key = isTriple
        ? `triple:${citation.triple_id || citation.chunk_id || citation.title}`
        : citation.document_id
          ? `doc:${citation.document_id}`
          : `item:${citation.chunk_id || citation.title}`;
      const existing = byKey.get(key);
      if (existing) {
        existing.members.push(citation);
      } else {
        const group = { key, members: [citation] };
        byKey.set(key, group);
        groups.push(group);
      }
    });
    return groups;
  };

  const jumpToCitation = useCallback((messageId: string, marker: number, citations: Citation[]) => {
    const group = groupCitations(citations).find((g) => g.members.some((m) => m.marker === marker));
    if (!group) return;
    setExpandedCitations((current) => ({ ...current, [`${messageId}:${group.key}`]: true }));
    setExpandedCitationLists((current) => ({ ...current, [messageId]: true }));
    setFlashCitation({ key: `${messageId}:${encodeURIComponent(group.key)}`, seq: Date.now() });
  }, []);

  useEffect(() => {
    if (!flashCitation) return;
    const element = document.getElementById(`citation-group-${flashCitation.key}`);
    if (element) element.scrollIntoView({ behavior: 'smooth', block: 'center' });
    const timer = window.setTimeout(() => setFlashCitation(null), 2400);
    return () => window.clearTimeout(timer);
  }, [flashCitation]);

  const renderCitations = (citations: Citation[], messageId: string) => {
    if (!citations.length) return null;
    const CITATION_PREVIEW_LIMIT = 10; // 默认展示条数（按聚合后的组计），超出部分折叠
    const groups = groupCitations(citations);
    const listExpanded = Boolean(expandedCitationLists[messageId]);
    const visibleGroups = listExpanded || groups.length <= CITATION_PREVIEW_LIMIT
      ? groups
      : groups.slice(0, CITATION_PREVIEW_LIMIT);
    const hiddenCount = groups.length - visibleGroups.length;
    return (
      <div className="citations">
        <div className="citations-header"><BookOpen size={14} />引用来源</div>
        {visibleGroups.map((group) => {
          const primary = group.members[0];
          const isExpanded = Boolean(expandedCitations[`${messageId}:${group.key}`]);
          const markers = group.members.map((m) => m.marker).filter((m) => m != null);
          const elementKey = `${messageId}:${encodeURIComponent(group.key)}`;
          return (
            <div
              key={group.key}
              id={`citation-group-${elementKey}`}
              className={`citation-item ${isExpanded ? 'expanded' : ''} ${flashCitation?.key === elementKey ? 'flash' : ''}`}
            >
              <button
                type="button"
                className="citation-summary"
                aria-expanded={isExpanded}
                onClick={() => setExpandedCitations((current) => {
                  const key = `${messageId}:${group.key}`;
                  return { ...current, [key]: !current[key] };
                })}
              >
                <span className="citation-index">{markers.length ? markers.map((m) => `[${m}]`).join('') : '[?]'} </span>
                <span className="citation-title">
                  {primary.title || primary.source || '未知来源'}
                </span>
                {group.members.length > 1 && <span className="citation-count">{group.members.length} 处</span>}
                {primary.candidate_type === 'graph_triple' && <span className="preview-type">图谱证据</span>}
                {primary.graph_has_conflict && <span className="preview-type">图谱冲突</span>}
                {group.members.length === 1 && primary.page_start != null && (
                  <span className="citation-pages">第 {primary.page_start}{primary.page_end && primary.page_end !== primary.page_start ? `-${primary.page_end}` : ''} 页</span>
                )}
                <ChevronDown size={16} className="citation-chevron" aria-hidden="true" />
              </button>
              {isExpanded ? (
                <div className="citation-details">
                  {group.members.map((citation, memberIndex) => (
                    <div className="citation-member" key={citation.chunk_id || citation.triple_id || `member-${memberIndex}`}>
                      {group.members.length > 1 && (
                        <div className="citation-member-head">
                          {citation.marker != null ? `[${citation.marker}]` : ''}
                          {citation.section ? ` ${citation.section}` : ''}
                          {citation.page_start != null ? ` · 第 ${citation.page_start}${citation.page_end && citation.page_end !== citation.page_start ? `-${citation.page_end}` : ''} 页` : ''}
                        </div>
                      )}
                      {group.members.length === 1 && citation.section ? <div className="citation-section"><FileText size={13} />{citation.section}</div> : null}
                      {group.members.length === 1 && citation.source ? <div className="citation-source">{citation.source}</div> : null}
                      {citation.candidate_type === 'graph_triple' ? (
                        <div className="citation-source">
                          图谱置信度 {citation.graph_confidence != null ? citation.graph_confidence.toFixed(3) : '-'}
                          ；证据交叉验证 {citation.corroboration_score != null ? citation.corroboration_score.toFixed(2) : '-'}
                          （{citation.corroboration_basis || 'single_source'}）
                          {citation.graph_conflict_reason ? `；冲突原因 ${citation.graph_conflict_reason}` : ''}
                        </div>
                      ) : null}
                      <p>
                        {citation.candidate_type === 'graph_triple'
                          ? (citation.matched_content || citation.content || '暂无可展开的检索片段。')
                          : (citation.content || citation.matched_content || '暂无可展开的检索片段。')}
                      </p>
                    </div>
                  ))}
                </div>
              ) : null}
            </div>
          );
        })}
        {hiddenCount > 0 && (
          <button
            type="button"
            className="citations-toggle"
            onClick={() => setExpandedCitationLists((current) => ({ ...current, [messageId]: !current[messageId] }))}
          >
            {listExpanded ? '收起引用' : `展开更多（剩余 ${hiddenCount} 条）`}
            <ChevronDown size={14} className={listExpanded ? 'citations-toggle-chevron up' : 'citations-toggle-chevron'} aria-hidden="true" />
          </button>
        )}
      </div>
    );
  };

  return (
    <>
      <main className="qa-shell">
        <aside className={mobileNavOpen ? 'sidebar open' : 'sidebar'}>
          <div className="sidebar-header">
            <div className="brand-line"><img className="site-logo small" src={`${import.meta.env.BASE_URL}atlas.svg`} alt="AtlasRAG logo" /><div><strong>AtlasRAG</strong><span>问答系统</span></div></div>
            <button className="new-chat-button" type="button" onClick={createConversation}><Plus size={16} />新建对话</button>
            <button className="graph-explore-button" type="button" onClick={onOpenGraph}><Network size={16} />知识图谱</button>
          </div>
          <div className="conversation-list">
            {conversations.map((item) => (
              <div key={item.id} className={item.id === activeConversationId ? 'conversation-item active' : 'conversation-item'}>
                <button type="button" className="conversation-item-main" onClick={() => openConversation(item.id)}>
                  <div className="conversation-item-top">
                    {renamingId === item.id ? (
                      <input
                        className="conversation-rename-input"
                        value={renameDraft}
                        onChange={(event) => setRenameDraft(event.target.value)}
                        onKeyDown={(event) => {
                          if (event.key === 'Enter') { event.preventDefault(); saveRename(); }
                          if (event.key === 'Escape') { setRenamingId(null); setRenameDraft(''); }
                        }}
                        onBlur={saveRename}
                        onClick={(event) => event.stopPropagation()}
                        autoFocus
                        aria-label="重命名对话"
                      />
                    ) : <strong>{item.title}</strong>}
                  </div>
                  <p>{item.preview}</p>
                </button>
                <div className="conversation-item-actions">
                  <button type="button" className="conversation-more-button" aria-label={`${item.title} 更多操作`} onClick={(event) => openConversationMenu(event, item.id)}>
                    <MoreHorizontal size={16} />
                  </button>
                </div>
              </div>
            ))}
          </div>
          {isAdminUser ? (
            <div className="identity-selector" role="radiogroup" aria-label="选择人员身份">
              <span className="identity-selector-label">人员身份</span>
              <div className="identity-selector-options">
                {adminIdentityOptions.map((item) => {
                  const IdentityIcon = item.icon;
                  return (
                    <button
                      key={item.value}
                      type="button"
                      role="radio"
                      aria-checked={chatIdentity === item.value}
                      className={`identity-option${chatIdentity === item.value ? ' active' : ''}`}
                      disabled={item.disabled || isStreaming}
                      title={item.disabled ? '暂未开放' : `切换为${item.label}身份`}
                      onClick={() => setChatIdentity(item.value)}
                    >
                      <IdentityIcon size={14} />
                      <span>{item.label}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          ) : null}
          <div className="user-menu user-menu-bottom" ref={userMenuRef}>
            <button type="button" className="user-card user-card-button" onClick={() => setUserMenuOpen((value) => !value)} aria-expanded={userMenuOpen} aria-haspopup="menu">
              <div className="user-avatar"><UserRound size={18} /></div><div className="user-card-copy"><strong>{user.username}</strong></div><ChevronDown size={16} className={userMenuOpen ? 'user-card-chevron open' : 'user-card-chevron'} />
            </button>
            {userMenuOpen ? (
              <div className="user-menu-panel" role="menu">
                {isAdminUser ? (
                  <button type="button" role="menuitem" className="user-menu-item" onClick={() => { setUserMenuOpen(false); onOpenAdmin(); }}>
                    <LayoutDashboard size={16} />管理后台
                  </button>
                ) : null}
                <button type="button" role="menuitem" className="user-menu-item" onClick={() => { setSettingsOpen(true); setUserMenuOpen(false); }}><Settings2 size={16} />设置</button>
                <button type="button" role="menuitem" className="user-menu-item danger" onClick={onLogout}><LogOut size={16} />退出登录</button>
              </div>
            ) : null}
          </div>
        </aside>
        {mobileNavOpen ? (
          <button type="button" className="sidebar-backdrop" aria-label="关闭侧边栏" onClick={() => setMobileNavOpen(false)} />
        ) : null}
        <section className={activeConversation ? 'chat-area' : 'chat-area new-chat-area'}>
          <div className="chat-mobile-topbar">
            <button type="button" className="mobile-icon-button" aria-label="打开菜单" onClick={() => setMobileNavOpen(true)}>
              <Menu size={20} />
            </button>
            <strong className="chat-mobile-title">{activeConversation ? activeConversation.title : '新建对话'}</strong>
            <button type="button" className="mobile-icon-button" aria-label="新建对话" onClick={createConversation}>
              <Plus size={20} />
            </button>
          </div>
          {activeConversation ? (
            <>
              <div className="message-panel" ref={messagePanelRef} onScroll={handleMessagePanelScroll}>
                {loadingHistory ? (
                  <div className="history-loading"><Loader2 size={16} className="spin" />正在加载历史对话...</div>
                ) : messages.map((message) => (
                  <article key={message.id} className={message.role === 'assistant' ? 'message assistant' : 'message user'}>
                    <div className="message-avatar">{message.role === 'assistant' ? <Bot size={18} /> : <UserRound size={18} />}</div>
                    <div className="message-body">
                      <div className="message-meta"><strong>{message.role === 'assistant' ? '智能助手' : user.username}</strong><span>{message.role === 'assistant' ? (message.confirm?.status === 'asking' ? '等待确认' : (message.streaming ? ((message.toolSteps || []).some((step) => step.status === 'running' && step.tool === 'final_answer') ? '正在生成回答' : '正在思考') : ((message.toolSteps || []).length ? '已完成' : ''))) : '刚刚'}</span></div>
                      {message.role === 'assistant' ? (showDetailedThinking
                        ? renderThinking(message.toolSteps || [], message.streaming || false, message.id)
                        : renderSimpleThinking(message.toolSteps || [], message.streaming || false, message.id)) : null}
                      {message.role === 'assistant' ? renderConfirmCard(message) : null}
                      {message.role === 'assistant' ? (
                        <div className="message-markdown">
                          <CitationMarkerContext.Provider
                            value={{
                              citations: message.citations,
                              messageId: message.id,
                              onJump: (marker) => jumpToCitation(message.id, marker, message.citations || []),
                            }}
                          >
                            <ReactMarkdown remarkPlugins={[remarkGfm]} components={MARKDOWN_COMPONENTS}>
                              {message.content || (message.streaming ? streamingPlaceholder(message.toolSteps || []) : '')}
                            </ReactMarkdown>
                          </CitationMarkerContext.Provider>
                        </div>
                      ) : (
                        <p>{message.content}</p>
                      )}
                      {message.error ? <p className="message-error">{message.error}</p> : null}
                      {message.role === 'assistant' && !message.streaming && renderCitations(message.citations || [], message.id)}
                      {message.role === 'assistant' && !message.streaming && message.content ? (
                        <div className="message-actions">
                          <button type="button" className="message-action-button" title={copiedMessageId === message.id ? '已复制' : '复制全文'} aria-label="复制全文" onClick={() => handleCopyMessage(message)}>
                            {copiedMessageId === message.id ? <Check size={15} /> : <Copy size={15} />}
                          </button>
                          <button type="button" className="message-action-button" title="重新生成" aria-label="重新生成" disabled={isStreaming || confirmAsking !== null} onClick={() => handleRegenerate(message)}>
                            <RotateCcw size={15} />
                          </button>
                          <button type="button" className={'message-action-button' + (message.feedback === 'like' ? ' active' : '')} title="喜欢" aria-label="喜欢" onClick={() => handleLike(message)}>
                            <ThumbsUp size={15} />
                          </button>
                          <button type="button" className={'message-action-button' + (message.feedback === 'dislike' ? ' active' : '')} title="不喜欢" aria-label="不喜欢" onClick={() => handleDislikeClick(message)}>
                            <ThumbsDown size={15} />
                          </button>
                        </div>
                      ) : null}
                    </div>
                  </article>
                ))}
              </div>
            </>
          ) : (
            <div className="new-chat-welcome">
              <div className="new-chat-heading"><span className="new-chat-mark"><MessageCircleMore size={24} /></span><h1>欢迎使用AtlasRAG</h1></div>
              <div className="welcome-composer">
                <textarea ref={composerRef} value={input} onChange={(event) => setInput(event.target.value)} onKeyDown={(event) => { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); sendMessage(); } }} placeholder="向AtlasRAG发送消息" rows={4} aria-label="新对话问题" />
                <div className="welcome-composer-footer">
                  <div className="standard-question-panel">
                    {questionCategories.length > 1 ? (
                      <div className="question-categories" role="tablist" aria-label="问题分类">
                        {questionCategories.map((category) => (
                          <button
                            key={category}
                            type="button"
                            role="tab"
                            aria-selected={category === activeQuestionCategory}
                            className={category === activeQuestionCategory ? 'active' : ''}
                            onClick={() => setActiveQuestionCategory(category)}
                          >
                            {category}
                          </button>
                        ))}
                      </div>
                    ) : null}
                    <div className="suggestion-actions">
                      {visibleQuestions.map((item) => (
                        <button key={item.question_id} type="button" onClick={() => applySuggestion(item.question)}>
                          {item.category === '专业发现' || item.category === '通用' ? <Search size={14} /> : <Landmark size={14} />}
                          {item.question}
                        </button>
                      ))}
                    </div>
                  </div>
                  <button type="button" className="welcome-send-button" onClick={sendMessage} disabled={!input.trim() || isStreaming || confirmAsking !== null} aria-label="发送消息"><Send size={18} /></button>
                </div>
              </div>
            </div>
          )}
          {activeConversation ? <div className="composer"><div className="composer-input"><textarea ref={composerRef} value={input} onChange={(event) => setInput(event.target.value)} onKeyDown={(event) => { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); sendMessage(); } }} placeholder="请输入问题，例如：资料中有哪些核心观点？" rows={3} /><div className="composer-hint"><Clock3 size={14} />{isStreaming ? '正在多跳取证，可随时停止。' : (confirmAsking !== null ? '请先确认上方的问题拆分。' : '支持多轮追问、引用展示和角色权限校验。')}</div></div>{isStreaming ? <button type="button" className="send-button stop" onClick={stopStreaming} aria-label="停止生成"><Square size={14} fill="currentColor" aria-hidden="true" /></button> : <button type="button" className="send-button" onClick={sendMessage} disabled={!input.trim() || isStreaming || confirmAsking !== null} aria-label="发送消息"><ArrowUp size={18} /></button>}</div> : null}
        </section>
      </main>
      {conversationMenu ? (
        <div className="conversation-menu" role="menu" ref={conversationMenuRef} style={{ right: conversationMenu.right, top: conversationMenu.top }}>
          <button type="button" role="menuitem" className="conversation-menu-item" onClick={() => startRename(conversationMenu.id)}><Pencil size={14} />重命名</button>
          <button type="button" role="menuitem" className="conversation-menu-item" onClick={() => togglePin(conversationMenu.id)}><Pin size={14} />{menuConversation?.pinned ? '取消置顶' : '置顶'}</button>
          <button type="button" role="menuitem" className="conversation-menu-item danger" onClick={() => deleteConversation(conversationMenu.id)}><Trash2 size={14} />删除</button>
        </div>
      ) : null}
      {settingsOpen ? (
        <div className="settings-drawer" role="dialog" aria-modal="true" aria-labelledby="settings-title">
          <button className="settings-backdrop" type="button" aria-label="关闭设置" onClick={() => setSettingsOpen(false)} />
          <div className="settings-panel settings-panel-wide"><div className="settings-header"><div><p className="settings-eyebrow">用户设置</p><h3 id="settings-title">账户设置</h3></div><button type="button" className="text-button" onClick={() => setSettingsOpen(false)}>关闭</button></div><div className="settings-content"><label>当前用户名<input value={user.username} onChange={(event) => onUserChange({ ...user, username: event.target.value })} /></label><label>登录角色<input value={roleLabels[user.role]} readOnly /></label>
            <div className="memory-settings">
              <p className="settings-eyebrow">偏好记忆</p>
              <p className="memory-hint">我会在对话中提取你的稳定偏好并跨会话记住，可随时关闭或删除，仅你本人可见。</p>
              <button
                type="button"
                className={'model-toggle ' + (memoryPrefs?.memory_enabled ? 'on' : '')}
                disabled={!memoryPrefs || memoryLoading}
                onClick={() => toggleMemoryPref('memory_enabled')}
              >
                <span className="model-toggle-track"><span className="model-toggle-thumb" /></span>
                <span className="model-toggle-label">开启记忆（总开关）</span>
              </button>
              <button
                type="button"
                className={'model-toggle ' + (memoryPrefs?.store_preferences ? 'on' : '')}
                disabled={!memoryPrefs || memoryLoading}
                onClick={() => toggleMemoryPref('store_preferences')}
              >
                <span className="model-toggle-track"><span className="model-toggle-thumb" /></span>
                <span className="model-toggle-label">保存对话中的用户偏好</span>
              </button>
              <button
                type="button"
                className={'model-toggle ' + (memoryPrefs?.inject_memories ? 'on' : '')}
                disabled={!memoryPrefs || memoryLoading}
                onClick={() => toggleMemoryPref('inject_memories')}
              >
                <span className="model-toggle-track"><span className="model-toggle-thumb" /></span>
                <span className="model-toggle-label">在回答中引用历史记忆</span>
              </button>
              <div className="memory-actions">
                <button type="button" className="text-button" onClick={() => setShowMemories((value) => !value)}>
                  {showMemories ? '收起记忆列表' : '查看我的记忆'}
                </button>
                {memoryMessage ? <span className="memory-message">{memoryMessage}</span> : null}
              </div>
              {showMemories ? (
                memoryLoading ? (
                  <p className="memory-hint">正在加载记忆...</p>
                ) : (
                  <>
                    <div className="memory-list">
                      {memories.length === 0 ? <p className="memory-hint">还没有保存的记忆。</p> : (
                        <>
                          {memories.map((item) => (
                            <div key={item.memory_id} className="memory-item">
                              <div className="memory-item-body">
                                <div className="memory-item-head">
                                  <span className={`memory-type memory-type-${item.memory_type}`}>{memoryTypeLabel(item)}</span>
                                  <strong>{memoryTitle(item)}</strong>
                                </div>
                                <p>{memoryContent(item)}</p>
                                <small>
                                  置信 {item.confidence.toFixed(2)} · 重要 {item.importance.toFixed(2)} · 活跃 {item.access_count ?? 0} 次
                                  {(item.recurrence_count ?? 1) > 1 ? ` · 复现 ${item.recurrence_count} 次` : ''}
                                </small>
                              </div>
                              <button type="button" className="text-button danger" onClick={() => handleDeleteMemory(item)}>删除</button>
                            </div>
                          ))}
                          <button type="button" className="text-button danger" onClick={handleDeleteAllMemories}>清空全部记忆</button>
                        </>
                      )}
                    </div>
                  </>
                )
              ) : null}
            </div>
            <div className="history-settings">
              <p className="settings-eyebrow">历史记录</p>
              <p className="memory-hint">清除当前账号的全部历史对话与消息，不删除知识库内容。</p>
              <div className="memory-actions">
                <button type="button" className="text-button danger" disabled={clearingHistory} onClick={handleClearChatHistory}>
                  {clearingHistory ? '正在清空...' : '清空历史对话'}
                </button>
                {historyMessage ? <span className="memory-message">{historyMessage}</span> : null}
              </div>
            </div>
          </div></div>
        </div>
      ) : null}
      {feedbackTarget ? (
        <div className="feedback-modal" role="dialog" aria-modal="true" aria-labelledby="feedback-title">
          <button className="settings-backdrop" type="button" aria-label="关闭反馈" onClick={() => setFeedbackTarget(null)} />
          <div className="feedback-panel">
            <div className="settings-header">
              <div>
                <p className="settings-eyebrow">反馈</p>
                <h3 id="feedback-title">这条回答哪里不满意？</h3>
              </div>
              <button type="button" className="text-button" aria-label="关闭" onClick={() => setFeedbackTarget(null)}><X size={16} /></button>
            </div>
            <div className="feedback-body">
              <p className="memory-hint">你的反馈会直接用于定位并改进回答质量，感谢指正。</p>
              <div className="feedback-reasons">
                {FEEDBACK_REASON_OPTIONS.map((option) => {
                  const checked = feedbackReasons.includes(option.code);
                  return (
                    <button
                      key={option.code}
                      type="button"
                      className={'feedback-reason-chip' + (checked ? ' active' : '')}
                      aria-pressed={checked}
                      onClick={() => setFeedbackReasons((current) => (checked ? current.filter((code) => code !== option.code) : [...current, option.code]))}
                    >
                      {checked ? <Check size={13} /> : null}{option.label}
                    </button>
                  );
                })}
              </div>
              <textarea
                className="feedback-comment"
                value={feedbackComment}
                onChange={(event) => setFeedbackComment(event.target.value)}
                placeholder="补充说明（可选）"
                rows={3}
                aria-label="反馈补充说明"
              />
              {feedbackError ? <p className="feedback-error">{feedbackError}</p> : null}
              <div className="feedback-actions">
                <button type="button" className="text-button" onClick={() => setFeedbackTarget(null)}>取消</button>
                <button type="button" className="feedback-submit" disabled={feedbackSubmitting} onClick={handleDislikeSubmit}>
                  {feedbackSubmitting ? '提交中...' : '提交反馈'}
                </button>
              </div>
            </div>
          </div>
        </div>
      ) : null}
    </>
  );
}

export default ChatPage;
