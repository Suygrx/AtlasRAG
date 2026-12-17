import type { CommonKbImportableFile, CommonKbImportResult, MemoryOverview, MemoryPreference, Role, UserSession, VisualizationGraphConfigOut, VisualizationGraphRole } from './types';

const API_BASE = '/atlasrag/api/v1';

/** 登录态失效时在全局派发的事件，App 收到后跳转登录页。 */
export const AUTH_EXPIRED_EVENT = 'auth-expired';

/** 访问令牌刷新成功后派发，App 据此同步 user.token，避免预取/轮询使用过期令牌。 */
export const AUTH_REFRESHED_EVENT = 'auth-refreshed';

const AUTH_SESSION_KEY = 'atlasrag-auth-session';

type AuthSessionRecord = {
  accessToken: string;
  refreshToken: string;
  expiresAt: number; // epoch ms，访问令牌过期时间
  user: Pick<UserSession, 'userId' | 'username' | 'displayName' | 'phone' | 'role'>;
};

let authSession: AuthSessionRecord | null = null;
let authRevision = 0;
let refreshInFlight: Promise<string> | null = null;
let proactiveRefreshTimer: number | null = null;

/** 刷新期间会话被清除或替换（登出/重新登录）时抛出，用于与真实刷新失败区分。 */
class SessionChangedError extends Error {}

function notifyAuthExpired(status: number) {
  if (status === 401) {
    clearAuthSession();
    clearProactiveRefresh();
    window.dispatchEvent(new Event(AUTH_EXPIRED_EVENT));
  }
}

/** 读取当前会话（含从 localStorage 重建）。 */
function getAuthSession(): AuthSessionRecord | null {
  if (authSession) return authSession;
  try {
    const raw = window.localStorage.getItem(AUTH_SESSION_KEY);
    authSession = raw ? (JSON.parse(raw) as AuthSessionRecord) : null;
  } catch {
    authSession = null;
  }
  return authSession;
}

/** 写入并持久化当前会话。 */
function setAuthSession(session: UserSession) {
  const record: AuthSessionRecord = {
    accessToken: session.token || '',
    refreshToken: session.refreshToken || '',
    expiresAt: session.expiresAt || Date.now(),
    user: {
      userId: session.userId,
      username: session.username,
      displayName: session.displayName,
      phone: session.phone,
      role: session.role,
    },
  };
  authRevision += 1;
  authSession = record;
  try {
    window.localStorage.setItem(AUTH_SESSION_KEY, JSON.stringify(record));
  } catch {
    /* localStorage 不可用时仅保留内存态 */
  }
}

/** 清除当前会话（登出或登录态失效时调用）。 */
export function clearAuthSession() {
  authRevision += 1;
  authSession = null;
  try {
    window.localStorage.removeItem(AUTH_SESSION_KEY);
  } catch {
    /* ignore */
  }
}

/** App 启动时从持久化会话恢复登录态；无有效会话时返回 null。 */
export function restoreSession(): UserSession | null {
  const record = getAuthSession();
  if (!record?.accessToken || !record?.refreshToken) return null;
  return {
    userId: record.user?.userId,
    username: record.user?.username ?? '',
    displayName: record.user?.displayName,
    phone: record.user?.phone,
    role: record.user?.role ?? 'visitor',
    token: record.accessToken,
    refreshToken: record.refreshToken,
    expiresAt: record.expiresAt,
  };
}

/** 当前可用的 access token；优先使用内存/持久化的最新令牌。 */
function getCurrentAccessToken(fallbackToken: string): string {
  const record = getAuthSession();
  return record?.accessToken || fallbackToken;
}

function httpError(
  status: number,
  payload: unknown,
  fallback: string,
): Error & { __httpStatus?: number; __payload?: unknown } {
  const detail = (payload as { detail?: unknown } | null)?.detail;
  let message = fallback;
  if (typeof detail === 'string' && detail.trim()) {
    message = detail;
  } else if (detail !== undefined && detail !== null) {

    try {
      message = typeof detail === 'string' ? detail : JSON.stringify(detail);
    } catch {
      message = fallback;
    }
  }
  const error = new Error(message) as Error & { __httpStatus?: number; __payload?: unknown };
  error.__httpStatus = status;
  error.__payload = payload;
  return error;
}

/**
 * 统一携带访问令牌发起请求：请求遇 401 时自动刷新令牌并重试一次；
 * 刷新也失败则清除会话并派发 auth-expired。
 */
async function withAuthRetry<T>(
  run: (accessToken: string) => Promise<T>,
  fallbackToken: string,
): Promise<T> {
  try {
    return await run(getCurrentAccessToken(fallbackToken));
  } catch (error) {
    if ((error as { __httpStatus?: number })?.__httpStatus !== 401) throw error;
    try {
      const freshToken = await refreshAccessToken();
      return await run(freshToken);
    } catch (refreshError) {
      if (refreshError instanceof SessionChangedError) {

        try {
          return await run(getCurrentAccessToken(fallbackToken));
        } catch (retryError) {
          if ((retryError as { __httpStatus?: number })?.__httpStatus === 401) {
            notifyAuthExpired(401);
          }
          throw retryError;
        }
      }
      if ((refreshError as { __httpStatus?: number })?.__httpStatus === 401) {
        notifyAuthExpired(401);
        throw new Error('登录已过期，请重新登录');
      }

      throw refreshError;
    }
  }
}

/**
 * 使用 refresh token 换取新的 access token（后端会同时轮换 refresh token）。
 * 使用单飞模式，避免并发请求同时触发多次刷新。
 */
export async function refreshAccessToken(): Promise<string> {
  const record = getAuthSession();
  if (!record?.refreshToken) throw new Error('缺少刷新令牌');
  if (refreshInFlight) return refreshInFlight;
  const revision = authRevision;
  refreshInFlight = (async () => {
    try {
      const response = await fetch(`${API_BASE}/auth/refresh`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ refresh_token: record.refreshToken }),
      });
      if (!response.ok) {
        throw httpError(response.status, await response.json().catch(() => ({})), '刷新登录态失败');
      }
      const payload = (await response.json()) as AuthPayload;
      if (authRevision !== revision) {

        throw new SessionChangedError('会话已变更');
      }
      const session = sessionFromPayload(payload);
      window.dispatchEvent(new Event(AUTH_REFRESHED_EVENT));
      return session.token || '';
    } finally {
      refreshInFlight = null;
    }
  })();
  return refreshInFlight;
}

/** 取消主动刷新定时器。 */
export function clearProactiveRefresh() {
  if (proactiveRefreshTimer != null) {
    window.clearTimeout(proactiveRefreshTimer);
    proactiveRefreshTimer = null;
  }
}

/** 在访问令牌过期前主动刷新，保持长会话不掉线（滑动会话）。 */
export function scheduleProactiveRefresh() {
  clearProactiveRefresh();
  const record = getAuthSession();
  if (!record?.refreshToken) return;
  const untilExpiry = record.expiresAt - Date.now() - 60_000;
  let delay = untilExpiry > 0 ? untilExpiry : 20_000;
  delay = Math.max(20_000, Math.min(delay, 30 * 60 * 1000));
  proactiveRefreshTimer = window.setTimeout(async () => {
    try {
      await refreshAccessToken();
    } catch {

    } finally {
      scheduleProactiveRefresh();
    }
  }, delay);
}

type RequestOptions = {
  method?: string;
  body?: unknown;
  headers?: Record<string, string>;
};

export type UploadProgressEvent = {
  loaded: number;
  total?: number;
};

type UploadOptions = {
  signal?: AbortSignal;
  onProgress?: (event: UploadProgressEvent) => void;
};

async function postPublicJson<T>(path: string, body: unknown, fallback: string): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (response.status === 204) return undefined as T;
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.detail || fallback);
  }
  return payload as T;
}

type AuthPayload = {
  access_token: string;
  refresh_token: string;
  expires_in: number;
  user: {
    id?: string;
    user_id?: string;
    username: string;
    display_name?: string;
    phone?: string;
    role: Role;
  };
};

function sessionFromPayload(payload: AuthPayload): UserSession {
  const session: UserSession = {
    userId: payload.user.id || payload.user.user_id,
    username: payload.user.username,
    displayName: payload.user.display_name || payload.user.username,
    phone: payload.user.phone,
    role: payload.user.role,
    token: payload.access_token,
    refreshToken: payload.refresh_token,
    expiresAt: Date.now() + payload.expires_in * 1000,
  };
  setAuthSession(session);
  return session;
}

export async function login(phone: string, password: string): Promise<UserSession> {
  const payload = await postPublicJson<AuthPayload>('/auth/login', { phone, password }, '登录失败');
  return sessionFromPayload(payload);
}

export async function checkPhoneAvailable(phone: string): Promise<boolean> {
  const payload = await postPublicJson<{ available: boolean }>(
    '/auth/phone/check',
    { phone },
    '手机号校验失败',
  );
  return payload.available;
}

export async function register(
  phone: string,
  password: string,
  confirmPassword: string,
): Promise<UserSession> {
  const payload = await postPublicJson<AuthPayload>(
    '/auth/register',
    { phone, password, confirm_password: confirmPassword },
    '注册失败',
  );
  return sessionFromPayload(payload);
}

export async function recordVisit(visitorId: string, path: string): Promise<void> {
  await postPublicJson<void>('/metrics/visits', { visitor_id: visitorId, path }, '访问统计上报失败');
}

async function request<T>(path: string, token: string, options: RequestOptions = {}): Promise<T> {
  return withAuthRetry<T>(async (accessToken) => {
    const headers: Record<string, string> = {
      Authorization: `Bearer ${accessToken}`,
      ...(options.body !== undefined ? { 'Content-Type': 'application/json' } : {}),
      ...options.headers,
    };
    const response = await fetch(`${API_BASE}${path}`, {
      method: options.method || 'GET',
      headers,
      body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
    });
    if (response.status === 204) {
      return undefined as T;
    }
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw httpError(response.status, payload, `请求失败 ${response.status}`);
    }
    return payload as T;
  }, token);
}
export async function adminGet<T>(path: string, token: string): Promise<T> {
  return request<T>(path, token);
}

export type ChatStreamEvent =
  | { type: 'session'; session_id: string; turn_id?: string }
  | {


      type: 'context_resolve';
      /** 本轮用户原句。 */
      original: string;
      /** 补全后的完整问题（可脱离对话历史独立理解）。 */
      resolved_question: string;
    }
  | {


      type: 'intent_confirm';
      stage: 'request' | 'resolved';
      /** 恢复凭据（= 入口图线程键），恢复请求必须原样回传。 */
      confirm_token?: string;
      session_id?: string;
      /** 当前轮次（0 为首问；>=1 表示上一轮被否决后的重拆）。 */
      round?: number;
      /** 重拆上限，用于展示「第 N/3 次」。 */
      max_rounds?: number;
      /** 超时秒数，前端据此画进度条并在归零时自动发 answer="timeout"。 */
      timeout_seconds?: number;
      /** 两组待确认子句（原文，未被改写）。 */
      groups?: { retrieval?: string[]; non_retrieval?: string[] };
      /** 指代消解后的分组展示文本（与 groups 等长对齐；缺失时回退 groups 原文）。 */
      resolved_groups?: { retrieval?: string[]; non_retrieval?: string[] };
      /** 门控置信度（说明为何被打断）。 */
      confidence?: number;
      /** 门控理由。 */
      reason?: string;
      /** 回应终态：accepted / timeout / resplit / fallback / duplicate / reject。 */
      action?: string;
      /** 归一化后的用户回应。 */
      answer?: string;
    }
  | {
      type: 'plan';
      route: string;
      query: string;
      reason: string;
      confidence: number;
      source: string;
      workflow?: string;
      /**
       * 内嵌分类结果（后端发 plan 时分类已算完，同帧捎带）。前端 plan 到达即收尾
       * 「问题分类路由」卡，硬次序 C1 决定了随后的 classification 事件来不及回填——
       * 缺了它，卡上「判定来源」会退回路由计划的 source='classifier'（明明走了模型）。
       * legacy/shadow 模式无分类结果时为 null。
       */
      classification?: {
        workflow: string;
        confidence: number;
        reason: string;
        source: string;
        sub_queries?: Array<Record<string, unknown>>;
        synthesis?: string;
        depth?: string;
        note?: string;
      } | null;
    }
  | { type: 'rewrite'; rewritten_query: string; search_keywords: string[] }
  | {
      type: 'intent_gate';
      decision: string;
      confidence: number;
      reason: string;
      source: string;
      split?: {
        is_mixed?: boolean;
        retrieval_subqueries?: string[];
        non_retrieval_subqueries?: string[];
        separation_source?: string;
        valid?: boolean;
      };
      /** 原子句 → 指代消解后的展示文本（与 split 内子句对齐；缺失时展示原文）。 */
      clause_display?: Record<string, string>;
    }
  | {
      type: 'classification';
      workflow: string;
      confidence: number;
      reason: string;
      source: string;
      sub_queries?: Array<Record<string, unknown>>;
      synthesis?: string;
      depth?: string;
      note?: string;
      mode?: string;
      shadow?: boolean;
    }
  | {
      type: 'light_gate';
      quality?: number;
      sufficient?: boolean;
      reason?: string;
      source?: string;
    }
  | { type: 'tool_start'; tool: string; /** 后端下发中文标签（C2），缺省回退前端表 */ label?: string; input: Record<string, unknown>; /** 所属子问题 id（复杂工作流下发），用于 tool_end 精确配对 */ sub_query_id?: number | null; /** 图谱通道生效状态（仅 search_documents 下发）：true=三路召回（含图谱），false=二路（向量+关键词） */ use_graph?: boolean }
  | {
      type: 'tool_end';
      tool: string;
      duration_ms: number;
      hit_count: number | null;
      summary: string;
      result?: ToolResultSummary | null;
      /** 所属子问题 id（复杂工作流下发）：并行取证时按它精确配对，不能靠"最后一张 running 卡"。 */
      sub_query_id?: number | null;
      /** 图谱通道生效状态（仅 search_documents 下发）：与 tool_start 同值。 */
      use_graph?: boolean;
    }
  | { type: 'delta'; content: string }


  | { type: 'answer_draft'; content: string }


  | { type: 'answer_revision'; content: string; round: number; issues_fixed: number }

  | {
      type: 'reflection';
      stage: 'critique';
      round: number;
      verdict: string;
      degraded: boolean;
      reason: string;
      issue_count: number;
      high_count: number;
      issues: Array<Record<string, unknown>>;
    }
  | {
      type: 'quality_gate';
      quality: number;
      sufficient: boolean;
      next_tool: string;
      reason: string;
      source: string;
    }
  | {
      type: 'agenda_advance';
      index: number;
      total: number;
      query: string;
      completed_reason?: string;
    }
  | { type: 'citations'; items: Array<Record<string, unknown>> }
  | { type: 'done'; message_id: string }
  | { type: 'error'; message: string }

  | {
      type: 'sub_queries';
      workflow: string;
      mode: string;
      /** 分解计划：各子问题自身的类型用于审计递归深度。 */
      items: Array<{ id: number; query: string; qtype?: string; purpose?: string }>;
      synthesis?: string | null;
      depth?: number;
    }
  | { type: 'sub_query_start'; id: number; query: string; qtype?: string }
  | { type: 'sub_query_end'; id: number; hit_count: number; answer?: string }
  | {
      type: 'aggregate_progress';
      /** collect / extract / extract-done / aggregate / sub-answer（子答案生成前的心跳，覆盖 12.9s 静默）。 */
      stage: string;
      sub_query_id?: number | null;
      rounds?: number;
      chunks?: number;
      batch?: number;
      batches?: number;
      records?: number;
      invalid?: number;
      failed_batches?: number;
      failure_rate?: number;
      op?: string;
      total?: number;
      groups?: number;
      comparable?: boolean;
      warnings?: string[];
      /** stage=plan：LangGraph 综合图规划结果（步数 / 能力构成 / 依赖边数 / replan 上限）。 */
      steps?: number;
      capabilities?: string[];
      dep_edges?: number;
      replan_limit?: number;
      source?: string;
      /** stage=plan：每步规划明细（能力 / 检索式 / 目的 / 依赖）。 */
      steps_detail?: Array<{ id: number; capability: string; query: string; purpose?: string; depends_on?: number[] }>;
      /** stage=replan：第几轮 replan 与追加步骤明细。 */
      round?: number;
      appended?: number;
      appended_steps?: Array<{ id: number; capability: string; query: string }>;
      /** stage=shadow-plan：影子规划对比（shadow 档专用，执行仍走旧实现）。 */
      legacy_steps?: number;
      legacy_qtypes?: string[];
      plan_source?: string;
      plan_steps?: number;
      plan_capabilities?: string[];
      plan_dep_edges?: number;
    }
  | {
      type: 'evidence_pool';
      /** 仅在证据池做了压缩时下发。 */
      compressed?: boolean;
      groups?: number;
      chars_before?: number;
      ratio?: number;
    };

export type ToolResultSummary = {
  result_type: string;
  hit_count?: number;
  entity_count?: number;
  triple_count?: number;
  total_matches?: number;
  total_lines?: number;
  start_line?: number;
  end_line?: number;
  title?: string;
  snippet?: string;
  previews?: Array<{
    title?: string;
    name?: string;
    page_start?: number;
    page_end?: number;
    line?: number;
    snippet?: string;
    score?: number;
    type?: string;
    description?: string;
    candidate_type?: string;
    triple_id?: string;
    triple_statement?: string | null;
    graph_confidence?: number | null;
    claim_type?: string | null;
    corroboration_score?: number | null;
    corroboration_basis?: string | null;
    graph_has_conflict?: boolean;
    graph_conflict_reason?: string | null;
    document_count?: number;
    chunk_count?: number;
    year?: number;
    doc_type?: string;
    matched_patterns?: string[];
  }>;
};

export type ChatRoleContract = {
  agent_code: string;
  label: string;
  response_style: string;
  answer_requirements: string[];
  standard_questions: Array<{
    question_id: string;
    category: string;
    question: string;
    expected_route: string;
    acceptance: string;
  }>;
  user_role: string;
  permission_levels: string[];
};

export async function getChatRoleContract(
  token: string,
  agentType: string,
): Promise<ChatRoleContract> {
  return request<ChatRoleContract>(
    `/user/chat/role-contract?agent_type=${encodeURIComponent(agentType)}`,
    token,
  );
}

/**
 * 客户端能力声明。服务端据此决定是否允许"挂起并追问"：
 * 未声明时服务端不会挂起、也不下发 `intent_confirm` 事件，旧客户端照常拿到完整答案。
 * 一旦挂起，SSE 就结束了——没有能力处理该事件的客户端只会停在"无答案、无提示"。
 */
export const CLIENT_CAPABILITIES = 'intent_confirm';

/** 逐行解析 SSE 响应体并回调事件（`/chat/stream` 与 `/chat/resume` 共用）。 */
async function consumeSseStream(
  response: Response,
  onEvent: (event: ChatStreamEvent) => void,
  onEventId?: (seq: number) => void,
): Promise<void> {
  if (!response.ok || !response.body) {
    const payload = await response.json().catch(() => ({}));
    throw httpError(response.status, payload, `请求失败 ${response.status}`);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let currentId = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() || '';
    for (const line of lines) {
      const trimmed = line.trim();
      if (trimmed.startsWith('id: ')) {


        currentId = Number.parseInt(trimmed.slice(4), 10) || 0;
        continue;
      }
      if (!trimmed.startsWith('data: ')) continue;
      try {
        onEvent(JSON.parse(trimmed.slice(6)) as ChatStreamEvent);
        onEventId?.(currentId);
      } catch {

      } finally {
        currentId = 0;
      }
    }
  }
}

/** 流式请求的可选钩子：捕获服务端回合 ID（断线重连用）与最后事件序号（断点续播用）。 */
export type StreamHooks = {
  onTurnId?: (turnId: string) => void;
  onEventId?: (seq: number) => void;
};

function wrapSseHooks(
  onEvent: (event: ChatStreamEvent) => void,
  hooks?: StreamHooks,
): (event: ChatStreamEvent) => void {
  if (!hooks) return onEvent;
  return (event) => {
    if (event.type === 'session' && event.turn_id) hooks.onTurnId?.(event.turn_id);
    onEvent(event);
  };
}

export async function streamChat(
  token: string,
  message: string,
  sessionId: string | null,
  agentType: string,
  onEvent: (event: ChatStreamEvent) => void,
  signal?: AbortSignal,
  hooks?: StreamHooks,
): Promise<void> {
  await withAuthRetry<void>(async (accessToken) => {
    const response = await fetch(`${API_BASE}/chat/stream`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${accessToken}`,
        'Content-Type': 'application/json',

        'X-Client-Capabilities': CLIENT_CAPABILITIES,
      },
      body: JSON.stringify({
        message,
        session_id: sessionId,
        agent_type: agentType,


        research_mode: agentType === 'researcher',
        stream: true,
      }),
      signal,
    });
    await consumeSseStream(response, wrapSseHooks(onEvent, hooks), hooks?.onEventId);
  }, token);
}

export type ChatResumePayload = {
  session_id: string;
  /** 来自 `intent_confirm` 事件，是恢复挂起态的唯一凭据。 */
  confirm_token: string;
  /** yes / no / timeout（进度条归零时发 timeout）。 */
  answer: string;
  agent_type: string;
  research_mode?: boolean;
  evidence_only?: boolean;
};

/** 混合意图确认的第二段请求：把用户回应送回挂起的入口图并继续流式作答。 */
export async function resumeChat(
  token: string,
  payload: ChatResumePayload,
  onEvent: (event: ChatStreamEvent) => void,
  signal?: AbortSignal,
  hooks?: StreamHooks,
): Promise<void> {
  await withAuthRetry<void>(async (accessToken) => {
    const response = await fetch(`${API_BASE}/chat/resume`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${accessToken}`,
        'Content-Type': 'application/json',

        'X-Client-Capabilities': CLIENT_CAPABILITIES,
      },
      body: JSON.stringify(payload),
      signal,
    });
    await consumeSseStream(response, wrapSseHooks(onEvent, hooks), hooks?.onEventId);
  }, token);
}

/** 会话内进行中回合的发现结果（turn_id 为 null 表示没有正在直播的回合）。 */
export type ActiveTurnInfo = {
  turn_id: string | null;
  status?: string;
  last_seq?: number;
};

/** 发现会话中仍在进行中的回合：用户刷新/离开后重进会话时调用，存在即重连直播。 */
export async function fetchActiveChatTurn(token: string, sessionId: string): Promise<ActiveTurnInfo> {
  return request<ActiveTurnInfo>(
    `/user/chat/sessions/${encodeURIComponent(sessionId)}/active-turn`,
    token,
  );
}

/**
 * 断线重连：从 afterSeq 之后重播一个回合的事件并实时跟随到终态。
 * 回合已过期/不存在时服务端返回 404，调用方应回退历史回放。
 */
export async function reattachChatTurn(
  token: string,
  sessionId: string,
  turnId: string,
  afterSeq: number,
  onEvent: (event: ChatStreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(
    `${API_BASE}/chat/stream/${encodeURIComponent(sessionId)}/turns/${encodeURIComponent(turnId)}?after=${afterSeq}`,
    { headers: { Authorization: `Bearer ${token}` }, signal },
  );
  await consumeSseStream(response, onEvent);
}
export type ChatSessionListItem = {
  session_id: string;
  title: string;
  role: string;
  status: string;
  updated_at: string;
  preview: string;
};

export type ChatSessionMessage = {
  message_id: string;
  role: 'user' | 'assistant';
  content: string;
  citations?: Record<string, unknown>[];
  retrieval_trace?: Record<string, unknown>;
  created_at: string;
};

/** 拉取当前用户的历史会话列表。 */
export async function fetchChatSessions(token: string): Promise<ChatSessionListItem[]> {
  const payload = await request<{ sessions: ChatSessionListItem[] }>('/user/chat/sessions', token);
  return payload.sessions || [];
}

/** 拉取单个会话的完整消息（含引用与检索轨迹）。 */
export async function fetchChatSessionMessages(
  token: string,
  sessionId: string,
): Promise<ChatSessionMessage[]> {
  const payload = await request<{ session_id: string; messages: ChatSessionMessage[] }>(
    `/user/chat/sessions/${encodeURIComponent(sessionId)}`,
    token,
  );
  return payload.messages || [];
}

/** 消息反馈提交载荷：rating=1 点赞 / -1 点踩（点踩须附原因码或说明）。 */
export type MessageFeedbackPayload = {
  session_id: string;
  message_id: string;
  rating: 1 | -1;
  reasons?: string[];
  comment?: string;
};

/** 消息反馈提交结果（score_status: synced/skipped/failed，排查用）。 */
export type MessageFeedbackResult = {
  feedback_id: string;
  message_id: string;
  rating: number;
  reasons: string[];
  comment: string | null;
  trace_id: string | null;
  score_status: string;
};

/** 提交消息反馈：点踩经后端投 Langfuse score 到原 trace（badcase 回流入口）。 */
export async function submitMessageFeedback(
  token: string,
  payload: MessageFeedbackPayload,
): Promise<MessageFeedbackResult> {
  return request<MessageFeedbackResult>('/user/chat/feedback', token, { method: 'POST', body: payload });
}

export async function adminPost<T>(path: string, token: string, body?: unknown): Promise<T> {
  return request<T>(path, token, { method: 'POST', body });
}

export async function adminPut<T>(path: string, token: string, body?: unknown): Promise<T> {
  return request<T>(path, token, { method: 'PUT', body });
}

export async function adminFormPost<T>(
  path: string,
  token: string,
  values: Record<string, string>,
): Promise<T> {
  const form = new FormData();
  Object.entries(values).forEach(([key, value]) => form.append(key, value));
  return withAuthRetry<T>(async (accessToken) => {
    const response = await fetch(`${API_BASE}${path}`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${accessToken}` },
      body: form,
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw httpError(response.status, payload, `请求失败 ${response.status}`);
    }
    return payload as T;
  }, token);
}
export async function adminDelete<T>(path: string, token: string): Promise<T> {
  return request<T>(path, token, { method: 'DELETE' });
}

async function uploadForm<T>(
  path: string,
  token: string,
  form: FormData,
  fallback: string,
  options: UploadOptions = {},
): Promise<T> {
  const { signal, onProgress } = options;
  const send = (accessToken: string): Promise<T> =>
    new Promise<T>((resolve, reject) => {
      const request = new XMLHttpRequest();
      let settled = false;

      const finish = (callback: () => void) => {
        if (settled) return;
        settled = true;
        signal?.removeEventListener('abort', abortRequest);
        callback();
      };
      const abortRequest = () => {
        request.abort();
        finish(() => reject(new DOMException('上传已取消', 'AbortError')));
      };

      request.upload.onprogress = (event) => {
        onProgress?.({
          loaded: event.loaded,
          total: event.lengthComputable ? event.total : undefined,
        });
      };
      request.onload = () => {
        finish(() => {
          let payload: unknown;
          try {
            payload = JSON.parse(request.response);
          } catch {
            payload = {} as unknown;
          }
          if (request.status < 200 || request.status >= 300) {
            reject(httpError(request.status, payload, `${fallback} ${request.status}`));
            return;
          }
          resolve(payload as T);
        });
      };
      request.onerror = () => finish(() => reject(new Error(`${fallback}：网络连接中断`)));
      request.onabort = () => finish(() => reject(new DOMException('上传已取消', 'AbortError')));
      request.open('POST', `${API_BASE}${path}`);
      request.setRequestHeader('Authorization', `Bearer ${accessToken}`);
      signal?.addEventListener('abort', abortRequest);
      if (signal?.aborted) {
        abortRequest();
        return;
      }
      request.send(form);
    });
  return withAuthRetry<T>(send, token);
}
export async function adminUpload<T>(
  path: string,
  token: string,
  file: File,
  fieldName = 'file',
  fields?: Record<string, string>,
  options?: UploadOptions,
): Promise<T> {
  const form = new FormData();
  if (fields) {
    Object.entries(fields).forEach(([key, value]) => form.append(key, value));
  }
  form.append(fieldName, file);
  return uploadForm<T>(path, token, form, '上传失败', options);
}

export async function adminUploadMany<T>(
  path: string,
  token: string,
  files: File[],
  fieldName = 'files',
  fields?: Record<string, string>,
  options?: UploadOptions,
): Promise<T> {
  const form = new FormData();
  if (fields) {
    Object.entries(fields).forEach(([key, value]) => form.append(key, value));
  }
  files.forEach((file) => form.append(fieldName, file));
  return uploadForm<T>(path, token, form, '批量上传失败', options);
}




export type KnowledgeBaseListResponse = {
  databases: import('./types').KnowledgeBase[];
};

export async function fetchKnowledgeBases(token: string): Promise<import('./types').KnowledgeBase[]> {
  const payload = await adminGet<KnowledgeBaseListResponse>('/admin/knowledge/databases', token);
  return payload.databases || [];
}

export async function fetchKnowledgeBase(token: string, kbId: string): Promise<import('./types').KnowledgeBase> {
  return adminGet<import('./types').KnowledgeBase>(`/admin/knowledge/databases/${encodeURIComponent(kbId)}`, token);
}

/** 编辑知识库时只允许更新基础信息，避免重写嵌入模型与分块配置。 */
export async function updateKnowledgeBase(
  token: string,
  kbId: string,
  data: {
    name?: string;
    description?: string;
    share_config?: Record<string, unknown>;
  },
): Promise<import('./types').KnowledgeBase> {
  return adminPut<import('./types').KnowledgeBase>(
    `/admin/knowledge/databases/${encodeURIComponent(kbId)}`,
    token,
    data,
  );
}

export async function createKnowledgeBase(
  token: string,
  data: {
    name: string;
    description?: string;
    embedding_model_spec?: string;
    additional_params?: Record<string, unknown>;
    share_config?: Record<string, unknown>;
  },
): Promise<import('./types').KnowledgeBase> {
  return adminPost<import('./types').KnowledgeBase>('/admin/knowledge/databases', token, {
    name: data.name,
    description: data.description || undefined,
    embedding_model_spec: data.embedding_model_spec || undefined,
    additional_params: data.additional_params,
    share_config: data.share_config,
  });
}

export type EmbeddingModel = {
  spec: string;
  display_name: string;
  available?: boolean;
  error?: string | null;
};

/** 系统知识库（常用知识库）初始化结果：created 标记本次是否新建，storage_* 携带外部存储诊断。 */
export type SystemKnowledgeBaseInitResult = {
  kb: import('./types').KnowledgeBase;
  created: boolean;
  storage_ready: boolean;
  storage_error?: string | null;
};

/**
 * 初始化系统知识库（常用知识库）：幂等接口——已存在则原样返回并重试外部存储初始化，
 * 不存在则自动创建。存储初始化失败不视为请求失败（kb 记录已落库），通过 storage_error 透出。
 */
export async function initializeSystemKnowledgeBase(token: string): Promise<SystemKnowledgeBaseInitResult> {
  return adminPost<SystemKnowledgeBaseInitResult>('/admin/knowledge/common-kb/init', token);
}

export async function fetchEmbeddingModels(token: string): Promise<EmbeddingModel[]> {
  const payload = await adminGet<{ models: EmbeddingModel[] }>('/admin/knowledge/embedding-models', token);
  return payload.models || [];
}




export type PlatformTask = {
  task_id: string;
  task_kind: 'document' | 'evaluation_run' | 'evaluation_generate';
  document_id: string | null;
  document_title: string;
  task_type: string;
  status: string;
  created_by: string | null;
  created_at: string;
  sort_order: number;
  started_at?: string | null;
  finished_at?: string | null;
  error_message?: string | null;
  warning_message?: string | null;
  celery_task_id?: string | null;
  evaluation?: { run_id?: string; dataset_id?: string | null; kb_id?: string } | null;
};

export type PlatformTaskListResponse = {
  tasks: PlatformTask[];
  total: number;
  running_count: number;
  evaluation_running_count?: number;
  status_counts?: {
    all: number;
    active: number;
    success: number;
    completed: number;
    failed: number;
    skipped: number;
  };
  page: number;
  page_size: number;
};

export async function fetchPlatformTasks(
  token: string,
  options: { status?: string; page?: number; page_size?: number } = {},
): Promise<PlatformTaskListResponse> {
  const query = new URLSearchParams();
  if (options.status) query.set('status', options.status);
  query.set('page', String(options.page || 1));
  query.set('page_size', String(options.page_size || 100));
  return adminGet<PlatformTaskListResponse>(`/admin/task-management/tasks?${query.toString()}`, token);
}

export async function deletePlatformTask(
  token: string,
  taskId: string,
): Promise<{ deleted: string; rollback_status: string | null; task_type: string; task_status?: string | null }> {
  return adminDelete<{ deleted: string; rollback_status: string | null; task_type: string; task_status?: string | null }>(
    `/admin/task-management/tasks/${encodeURIComponent(taskId)}`,
    token,
  );
}




export type ManagedModel = {
  model_key: string;
  display_name: string;
  model_type: 'llm' | 'vlm' | 'embedding' | 'reranker' | 'ocr';
  model_type_label: string;
  spec: string;
  base_url: string;
  enabled: boolean;
  available: boolean;
  error?: string | null;
};

export async function fetchManagedModels(token: string): Promise<ManagedModel[]> {
  const payload = await adminGet<{ models: ManagedModel[] }>('/admin/models', token);
  return payload.models || [];
}

export async function setManagedModelEnabled(
  token: string,
  modelKey: string,
  enabled: boolean,
): Promise<ManagedModel> {
  const payload = await adminPut<{ model: ManagedModel }>(
    `/admin/models/${encodeURIComponent(modelKey)}/status`,
    token,
    { enabled },
  );
  return payload.model;
}




export type ChatModelOption = {
  model_key: string;
  display_name: string;
  spec: string;
  base_url: string;
  cloud: boolean;
};

export type ModuleModelKey =
  | 'intent_gate'
  | 'classifier'
  | 'final_answer'
  | 'reflection'
  | 'query_rewrite'
  | 'context_resolve'
  | 'quality_gate'
  | 'light_gate'
  | 'autonomous'
  | 'planner'
  | 'memory'
  | 'history_requirements';

export type ChatModelConfig = {

  model_key: string | null;
  options: ChatModelOption[];

  module_models: Partial<Record<ModuleModelKey, string | null>>;

  module_options: ChatModelOption[];

  module_labels: Record<string, string>;
};

export async function fetchChatModelConfig(token: string): Promise<ChatModelConfig> {
  return adminGet<ChatModelConfig>('/admin/chat-model', token);
}

export async function updateChatModelConfig(
  token: string,
  moduleModels?: Partial<Record<ModuleModelKey, string | null>>,
): Promise<ChatModelConfig> {

  const payload = await adminPut<{ config: ChatModelConfig }>('/admin/chat-model', token, {
    module_models: moduleModels,
  });
  return payload.config;
}

export type ChatModelTestResult = {
  model_key: string;
  display_name: string;
  model: string;
  available: boolean;
  content: string;
  latency_ms: number;
  usage: {
    prompt_tokens: number | null;
    completion_tokens: number | null;
    total_tokens: number | null;
  } | null;
  error: string | null;
};

export async function testChatModel(
  token: string,
  modelKey: string,
  message = '你好，请用一句话回复确认模型可用。',
): Promise<ChatModelTestResult> {
  return adminPost<ChatModelTestResult>(
    `/admin/models/${encodeURIComponent(modelKey)}/chat-test`,
    token,
    { message },
  );
}

export type ChunkPreset = {
  preset_id: string;
  strategy?: 'flat' | 'parent_child' | 'context_retrieval';
  display_name?: string;
  description?: string;
  chunk_token_num?: number;
  overlapped_percent?: number;
  max_heading_depth?: number;
  delimiter?: string;
  material_type?: string | null;
  max_chars?: number;
  hard_max_chars?: number;
  table_group_rows?: number;
  parent_context_max_chars?: number;
  parent_context_hard_max_chars?: number;
  retrieval_context_max_chars?: number;
  retrieval_context_hard_max_chars?: number;
};

export async function fetchChunkPresets(token: string): Promise<ChunkPreset[]> {
  const payload = await adminGet<{ presets: ChunkPreset[] }>('/admin/knowledge/chunk-presets', token);
  return payload.presets || [];
}

export type MindmapNode = {
  name: string;
  file_id?: string;
  children?: MindmapNode[];
};

export type MindmapResponse = {
  tree: MindmapNode;
  file_ids: string[];
};

export async function fetchMindmap(token: string, kbId: string): Promise<MindmapResponse> {
  return adminGet<MindmapResponse>(`/admin/knowledge/databases/${encodeURIComponent(kbId)}/mindmap`, token);
}

/** 重新生成会覆盖服务端保存的知识导图。 */
export async function generateMindmap(token: string, kbId: string): Promise<MindmapResponse> {
  return adminPost<MindmapResponse>(`/admin/knowledge/databases/${encodeURIComponent(kbId)}/mindmap/generate`, token);
}

export type AdminUser = {
  user_id: string;
  username: string;
  display_name: string;
  id?: string;
  phone: string;
  roles: string[];
  role: import('./types').Role;
  status: 'active' | 'disabled';
  is_system: boolean;
  last_login_at?: string | null;
  created_at: string;
};

export async function fetchRegisteredUsers(token: string): Promise<RegisteredUser[]> {
  const payload = await adminGet<{ users: AdminUser[] }>('/admin/users?page_size=100', token);
  return payload.users || [];
}

export type RegisteredUser = Pick<AdminUser, 'user_id' | 'username' | 'display_name'>;

export type AdminUserListResponse = {
  users: AdminUser[];
  total: number;
  page: number;
  page_size: number;
};

export type PlatformOverview = {
  date: string;
  timezone: string;
  total_registered_users: number;
  today_visits: number;
  today_registered_users: number;
  today_chat_count: number;
};

export async function fetchAdminUsers(
  token: string,
  options: { search?: string; role?: string; status?: string; page?: number; page_size?: number } = {},
): Promise<AdminUserListResponse> {
  const query = new URLSearchParams();
  if (options.search) query.set('search', options.search);
  if (options.role) query.set('role', options.role);
  if (options.status) query.set('status', options.status);
  query.set('page', String(options.page || 1));
  query.set('page_size', String(options.page_size || 20));
  return adminGet<AdminUserListResponse>(`/admin/users?${query.toString()}`, token);
}

export async function fetchPlatformOverview(token: string): Promise<PlatformOverview> {
  return adminGet<PlatformOverview>('/admin/overview', token);
}

export async function createAdminUser(
  token: string,
  data: { phone: string; password: string; display_name?: string; role: import('./types').Role },
): Promise<AdminUser> {
  const payload = await adminPost<{ user: AdminUser }>('/admin/users', token, data);
  return payload.user;
}

export async function updateAdminUser(
  token: string,
  userId: string,
  data: {
    phone?: string;
    password?: string;
    display_name?: string;
    role?: import('./types').Role;
    status?: 'active' | 'disabled';
  },
): Promise<AdminUser> {
  const payload = await adminPut<{ user: AdminUser }>(
    `/admin/users/${encodeURIComponent(userId)}`,
    token,
    data,
  );
  return payload.user;
}

export async function deleteAdminUser(token: string, userId: string): Promise<void> {
  await adminDelete(`/admin/users/${encodeURIComponent(userId)}`, token);
}

export async function deleteKnowledgeBase(token: string, kbId: string): Promise<void> {
  await adminDelete(`/admin/knowledge/databases/${encodeURIComponent(kbId)}`, token);
}

export async function diffMindmap(
  token: string,
  kbId: string,
): Promise<MindmapResponse & { added: { file_id: string; name: string }[]; removed: string[] }> {
  return adminPost<MindmapResponse & { added: { file_id: string; name: string }[]; removed: string[] }>(
    `/admin/knowledge/databases/${encodeURIComponent(kbId)}/mindmap/diff`,
    token,
  );
}

export async function generateMindmapIncremental(token: string, kbId: string): Promise<MindmapResponse> {
  return adminPost<MindmapResponse>(
    `/admin/knowledge/databases/${encodeURIComponent(kbId)}/mindmap/generate`,
    token,
    { incremental: true },
  );
}

export async function generateSampleQuestions(token: string, kbId: string, count = 5): Promise<string[]> {
  const payload = await adminPost<{ sample_questions: string[] }>(
    `/admin/knowledge/databases/${encodeURIComponent(kbId)}/sample-questions/generate`,
    token,
    { count },
  );
  return payload.sample_questions || [];
}

export async function fetchSampleQuestions(token: string, kbId: string): Promise<string[]> {
  const payload = await adminGet<{ sample_questions: string[] }>(
    `/admin/knowledge/databases/${encodeURIComponent(kbId)}/sample-questions`,
    token,
  );
  return payload.sample_questions || [];
}

export async function updateSampleQuestions(token: string, kbId: string, questions: string[]): Promise<void> {
  await adminPut(`/admin/knowledge/databases/${encodeURIComponent(kbId)}/sample-questions`, token, {
    sample_questions: questions,
  });
}

export type ReviewStatus = 'pending' | 'approved' | 'rejected' | 'needs_revision';
export type ParseStatus = 'pending' | 'queued' | 'parsing' | 'parsed' | 'failed' | 'indexed';

export type KnowledgeDocument = {
  document_id: string;
  file_id: string;
  kb_id?: string | null;
  parent_id?: string | null;
  is_folder?: boolean;
  is_imported?: boolean;
  is_readonly?: boolean;
  filename: string;
  original_filename?: string | null;
  status: string;
  parse_status: ParseStatus;
  review_status: ReviewStatus;
  content_hash?: string | null;
  file_size?: number | null;
  path?: string | null;
  minio_url?: string | null;
  ocr_engine?: string | null;
  processing_params?: Record<string, unknown> | null;
  error_message?: string | null;
  created_at: string;
  updated_at: string;
};

export type DocumentListQuery = {
  kb_id?: string;
  parent_id?: string;
  root_only?: boolean;
  keyword?: string;
  review_status?: ReviewStatus | '';
  parse_status?: ParseStatus | '';
  page?: number;
  page_size?: number;
};

export type DocumentListResponse = {
  documents: KnowledgeDocument[];
  page: number;
  page_size: number;
  total: number;
};

export type DocumentPreview = {
  document_id: string;
  filename: string;
  original_filename?: string | null;
  parse_status: ParseStatus;
  original_available: boolean;
  raw_markdown_path?: string | null;
  fixed_markdown_path?: string | null;
  markdown?: string | null;
  markdown_truncated?: boolean;
};

export type TaskDispatch = {
  document_id: string;
  task_type: string;
  celery_task_id?: string | null;
  status: string;
  duplicate?: boolean;
  message?: string | null;
};

function buildQuery(query: Record<string, string | number | boolean | undefined | null>): string {
  const params = new URLSearchParams();
  Object.entries(query).forEach(([key, value]) => {
    if (value !== undefined && value !== null && value !== '') params.set(key, String(value));
  });
  const value = params.toString();
  return value ? `?${value}` : '';
}

export async function fetchDocuments(token: string, query: DocumentListQuery): Promise<DocumentListResponse> {
  return adminGet<DocumentListResponse>(`/admin/documents/search${buildQuery(query)}`, token);
}

export async function uploadDocument(
  token: string,
  kbId: string,
  file: File,
  parentId?: string,
  relativePath?: string,
  ocrEngine?: string,
  options?: UploadOptions,
): Promise<KnowledgeDocument> {
  return adminUpload<KnowledgeDocument>('/admin/documents/upload', token, file, 'file', {
    kb_id: kbId,
    ...(parentId ? { parent_id: parentId } : {}),
    ...(relativePath ? { relative_path: relativePath } : {}),
    ...(ocrEngine ? { ocr_engine: ocrEngine } : {}),
  }, options);
}

export async function createDocumentFolder(
  token: string,
  payload: { kb_id: string; parent_id?: string | null; name: string },
): Promise<KnowledgeDocument> {
  return adminPost<KnowledgeDocument>('/admin/documents/folders', token, payload);
}

export async function renameDocumentFolder(
  token: string,
  documentId: string,
  name: string,
): Promise<KnowledgeDocument> {
  return adminPut<KnowledgeDocument>(
    `/admin/documents/folders/${encodeURIComponent(documentId)}`,
    token,
    { name },
  );
}

export async function deleteDocumentFolder(token: string, documentId: string): Promise<void> {
  await adminDelete(`/admin/documents/folders/${encodeURIComponent(documentId)}`, token);
}

export type OcrEngine = {
  engine_id: string;
  display_name: string;
  description?: string | null;
  available: boolean;
  error?: string | null;
};

export async function fetchOcrEngines(token: string): Promise<OcrEngine[]> {
  const payload = await adminGet<{ engines: OcrEngine[] }>('/admin/ocr/engines', token);
  return payload.engines || [];
}

export async function updateDocumentOcrEngine(
  token: string,
  documentId: string,
  ocrEngine: string,
): Promise<KnowledgeDocument> {
  return adminPut<KnowledgeDocument>(
    `/admin/documents/${encodeURIComponent(documentId)}/ocr-engine`,
    token,
    { ocr_engine: ocrEngine },
  );
}

export async function updateFolderOcrEngine(
  token: string,
  documentId: string,
  ocrEngine: string,
): Promise<KnowledgeDocument> {
  return adminPut<KnowledgeDocument>(
    `/admin/documents/folders/${encodeURIComponent(documentId)}/ocr-engine`,
    token,
    { ocr_engine: ocrEngine },
  );
}

export async function uploadDocuments(
  token: string,
  kbId: string,
  files: File[],
  ocrEngine?: string,
  options?: UploadOptions,
  parentId?: string,
): Promise<KnowledgeDocument[]> {
  const relativePaths = files.map((file) => file.webkitRelativePath || file.name).join('\n');
  return adminUploadMany<KnowledgeDocument[]>('/admin/documents/batch-upload', token, files, 'files', {
    kb_id: kbId,
    relative_paths: relativePaths,
    ...(parentId ? { parent_id: parentId } : {}),
    ...(ocrEngine ? { ocr_engine: ocrEngine } : {}),
  }, options);
}

export async function reviewDocument(
  token: string,
  documentId: string,
  reviewStatus: ReviewStatus,
): Promise<KnowledgeDocument> {
  return adminFormPost<KnowledgeDocument>(
    `/admin/documents/${encodeURIComponent(documentId)}/review`,
    token,
    { review_status: reviewStatus },
  );
}

export type MetadataReviewItem = {
  review_id: string;
  target_type: string;
  target_id: string;
  field?: string | null;
  suggested_value?: Record<string, unknown> | null;
  status: string;
  source?: string | null;
  confidence?: number | null;
  evidence?: string | null;
  reviewer_id?: string | null;
  comment?: string | null;
  created_at: string;
  reviewed_at?: string | null;
};

export async function fetchMetadataReviewQueue(
  token: string,
  query: { target_type?: string; target_id?: string; status?: string; page?: number; page_size?: number } = {},
): Promise<{ reviews: MetadataReviewItem[]; page: number; page_size: number; total: number }> {
  return adminGet(`/admin/metadata/review-queue${buildQuery(query)}`, token);
}

export async function approveMetadataReview(
  token: string,
  reviewId: string,
  value?: unknown,
): Promise<MetadataReviewItem> {
  return adminPost('/admin/metadata/approve', token, { review_id: reviewId, value });
}

export async function parseDocument(
  token: string,
  document: KnowledgeDocument,
  mode = 'ocr',
): Promise<TaskDispatch> {
  const filePath = document.minio_url || document.path;
  if (!filePath) throw new Error('文献缺少可解析的原始文件路径');
  return adminFormPost<TaskDispatch>(
    `/admin/documents/${encodeURIComponent(document.document_id)}/parse`,
    token,
    { file_path: filePath, mode },
  );
}

export async function annotateDocumentMetadata(token: string, documentId: string): Promise<TaskDispatch> {
  return adminPost<TaskDispatch>(`/admin/documents/${encodeURIComponent(documentId)}/annotate-metadata`, token);
}

export async function annotateDocumentChunks(token: string, documentId: string): Promise<TaskDispatch> {
  return adminPost<TaskDispatch>(`/admin/documents/${encodeURIComponent(documentId)}/annotate-chunks`, token);
}

export type ChunkParserConfig = {
  chunk_token_num?: number;
  overlapped_percent?: number;
  delimiter?: string;
  enable_parent_child?: boolean;
  parent_context_max_chars?: number;
  parent_context_hard_max_chars?: number;
  retrieval_context_max_chars?: number;
  retrieval_context_hard_max_chars?: number;
};

/** 入库参数配置（参考 Yuxi 入库参数：分块策略 + parser 覆盖参数）。 */
export type IndexParams = {
  chunk_strategy?: 'structured' | 'parent_child' | 'context_retrieval' | 'qa_structure';
  chunk_preset_id?: string;
  chunk_parser_config?: ChunkParserConfig;
};

export async function buildDocumentIndex(token: string, documentId: string, params?: IndexParams): Promise<TaskDispatch> {
  return adminPost<TaskDispatch>(`/admin/documents/${encodeURIComponent(documentId)}/build-index`, token, params);
}

export async function fetchDocumentPreview(token: string, documentId: string): Promise<DocumentPreview> {
  return adminGet<DocumentPreview>(`/admin/documents/${encodeURIComponent(documentId)}/preview`, token);
}

export type DocumentMarkdown = {
  document_id: string;
  markdown: string;
  fixed_markdown_path: string | null;
};

export async function fetchDocumentMarkdown(token: string, documentId: string): Promise<DocumentMarkdown> {
  return adminGet<DocumentMarkdown>(`/admin/documents/${encodeURIComponent(documentId)}/markdown`, token);
}

export async function updateDocumentMarkdown(token: string, documentId: string, content: string): Promise<{ document_id: string; fixed_markdown_path: string }> {
  return adminPut(`/admin/documents/${encodeURIComponent(documentId)}/markdown`, token, { content });
}

export async function fetchDocumentPreviewAsset(token: string, documentId: string, assetPath: string): Promise<Blob> {
  const encodedPath = assetPath.split('/').map(encodeURIComponent).join('/');
  return withAuthRetry<Blob>(async (accessToken) => {
    const response = await fetch(
      `${API_BASE}/admin/documents/${encodeURIComponent(documentId)}/preview-assets/${encodedPath}`,
      { headers: { Authorization: `Bearer ${accessToken}` } },
    );
    if (!response.ok) {
      const payload = await response.json().catch(() => ({}));
      throw httpError(response.status, payload, `解析图片加载失败 ${response.status}`);
    }
    return response.blob();
  }, token);
}

export type DocumentChunkItem = {
  chunk_id: string;
  chunk_index: number;
  content: string;
  retrieval_context?: string | null;
  chunk_strategy?: string | null;
  title_path?: string[] | null;
  page_start?: number | null;
  page_end?: number | null;
  source_file?: string | null;
  review_status?: string;
};

export type DocumentContentResponse = {
  document_id: string;
  title: string;
  chunks: DocumentChunkItem[];
  total?: number;
  page?: number;
  page_size?: number;
};

export async function fetchDocumentContent(
  token: string,
  documentId: string,
  params?: { page?: number; page_size?: number },
): Promise<DocumentContentResponse> {
  const query = buildQuery({
    page: params?.page,
    page_size: params?.page_size,
  });
  return adminGet<DocumentContentResponse>(`/admin/documents/${encodeURIComponent(documentId)}/content${query}`, token);
}

export type DocumentPreviewUrlResponse = {
  url: string;
  expires_in: number;
  file_size: number | null;
  filename: string;
};

export async function fetchDocumentPreviewUrl(token: string, documentId: string): Promise<DocumentPreviewUrlResponse> {
  return adminGet<DocumentPreviewUrlResponse>(
    `/admin/documents/${encodeURIComponent(documentId)}/preview-url`,
    token,
  );
}

export async function fetchDocumentFile(
  token: string,
  documentId: string,
  onProgress?: (receivedBytes: number, totalBytes: number) => void,
  options?: { signal?: AbortSignal },
): Promise<Blob> {
  return withAuthRetry<Blob>(async (accessToken) => {
    const response = await fetch(
      `${API_BASE}/admin/documents/${encodeURIComponent(documentId)}/download`,
      { headers: { Authorization: `Bearer ${accessToken}` }, signal: options?.signal },
    );
    if (!response.ok) {
      const payload = await response.json().catch(() => ({}));
      throw httpError(response.status, payload, `原文档加载失败 ${response.status}`);
    }
    if (!response.body) return response.blob();

    const totalBytes = Number(response.headers.get('Content-Length')) || 0;
    const contentType = response.headers.get('Content-Type') || 'application/octet-stream';
    const chunks: BlobPart[] = [];
    let receivedBytes = 0;
    let lastProgressAt = 0;
    let lastPercent = -1;
    const emitProgress = (force = false) => {
      if (!onProgress) return;
      const now = performance.now();
      const percent = totalBytes > 0 ? Math.min(99, Math.floor((receivedBytes / totalBytes) * 100)) : -1;
      if (!force && now - lastProgressAt < 200 && percent - lastPercent < 5) return;
      lastProgressAt = now;
      lastPercent = percent;
      onProgress(receivedBytes, totalBytes);
    };
    const reader = response.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) {
        chunks.push(value as BlobPart);
        receivedBytes += value.byteLength;
        emitProgress();
      }
    }
    emitProgress(true);
    return new Blob(chunks, { type: contentType });
  }, token);
}

export async function extractDocumentEntities(token: string, documentId: string): Promise<TaskDispatch> {
  return adminPost<TaskDispatch>(`/admin/documents/${encodeURIComponent(documentId)}/extract-entities`, token);
}

export async function deleteDocument(token: string, documentId: string): Promise<void> {
  await adminDelete(`/admin/documents/${encodeURIComponent(documentId)}`, token);
}

export async function batchDeleteDocuments(
  token: string,
  documentIds: string[],
): Promise<{ deleted: number }> {
  return adminPost<{ deleted: number }>('/admin/documents/batch', token, {
    document_ids: documentIds,
  });
}

export async function dispatchPendingParse(
  token: string,
  kbId: string,
  parentId?: string,
): Promise<Record<string, unknown>> {
  return adminPost<Record<string, unknown>>(`/admin/documents/parse-pending${buildQuery({
    kb_id: kbId,
    ...(parentId ? { parent_id: parentId } : {}),
  })}`, token);
}

export async function dispatchPendingIndex(
  token: string,
  kbId: string,
  parentId?: string,
  params?: IndexParams,
): Promise<Record<string, unknown>> {
  return adminPost<Record<string, unknown>>(`/admin/documents/index-pending${buildQuery({
    kb_id: kbId,
    ...(parentId ? { parent_id: parentId } : {}),
  })}`, token, params);
}

export async function clearDocumentTaskQueue(token: string): Promise<Record<string, unknown>> {
  return adminPost<Record<string, unknown>>('/admin/documents/task-queue/clear', token);
}

export type SearchMode = 'vector' | 'keyword' | 'hybrid';
export type SearchFusionStrategy = 'rrf' | 'cross_encoder';

export type SearchHit = {
  chunk_id: string;
  document_id: string;
  kb_id: string;
  content: string;
  score: number;
  vector_score?: number | null;
  keyword_score?: number | null;
  rerank_score?: number | null;
  graph_score?: number | null;
  candidate_type?: string;
  triple_id?: string | null;
  triple_statement?: string | null;
  graph_confidence?: number | null;
  claim_type?: string | null;
  corroboration_score?: number | null;
  corroborated_by?: string[];
  corroboration_basis?: string | null;
  graph_has_conflict?: boolean;
  graph_conflict_reason?: string | null;
  conflicting_triple_ids?: string[];
  rank_components?: Record<string, number>;
  sources: string[];
  metadata: Record<string, unknown>;
};

export type SearchResponse = {
  query: string;
  mode: SearchMode;
  kb_ids: string[];
  total: number;
  results: SearchHit[];
  citations: Record<string, unknown>[];
  debug: Record<string, unknown>;
};

export type SearchTestRequest = {
  query: string;
  mode: SearchMode;
  final_top_k: number;
  recall_top_k: number;
  bm25_top_k: number;
  use_reranker: boolean;
  use_graph_retrieval: boolean;
  graph_top_k: number;
  fusion_strategy: SearchFusionStrategy;
  rerank_top_k: number;
};

export async function testKnowledgeSearch(
  token: string,
  kbId: string,
  request: SearchTestRequest,
): Promise<SearchResponse> {
  return adminPost<SearchResponse>(
    `/admin/knowledge/databases/${encodeURIComponent(kbId)}/query`,
    token,
    request,
  );
}

export type GraphEntity = {
  entity_id: string;
  kb_id: string;
  name: string;
  normalized_name?: string;
  label?: string;
  aliases?: string[];
  attributes?: unknown[];
  review_status: ReviewStatus;
  vector_status?: string;
  /** 块内真实度数：超限连通块下钻时后端附带（边被裁剪，前端无法从边推算），供画布按度数截断 */
  degree?: number;
};

export type GraphTriple = {
  triple_id: string;
  kb_id: string;
  source_entity_id: string;
  target_entity_id: string;
  source?: GraphEntity;
  target?: GraphEntity;
  /** 子图轻量载荷只带端点名称（source_name/target_name），完整实体走 triple-detail 按需获取 */
  source_name?: string;
  target_name?: string;
  relation_type?: string;
  content?: string;
  claim_type?: string;
  evidence?: Array<Record<string, unknown>>;
  review_status: ReviewStatus;
  vector_status?: string;
};

export type GraphListResponse<T> = {
  type: 'entity' | 'triple';
  items: T[];
  page: number;
  page_size: number;
  total: number;
};

export type GraphSubgraph = {
  nodes: GraphEntity[];
  edges: GraphTriple[];
  truncated: boolean;
  /** 连通块下钻时：种子所在连通块的总节点数（邻域截断时与 nodes.length 不同） */
  component_size?: number;
};

export type GraphStats = {
  entities: number;
  triples: number;
  imported_entities: number;
  imported_triples: number;
  approved_triples: number;
  pending_triples: number;
  evidence: number;
  chunks: {
    total: number;
    graph_structure_indexed: number;
  };
  vector_status: {
    entities: Record<string, number>;
    triples: Record<string, number>;
  };
  [key: string]: unknown;
};

export async function fetchGraphEntities(
  token: string,
  kbId: string,
  reviewStatus = 'pending',
): Promise<GraphListResponse<GraphEntity>> {
  return adminGet<GraphListResponse<GraphEntity>>(
    `/admin/graph/list${buildQuery({ kb_id: kbId, type: 'entity', review_status: reviewStatus, page_size: 50 })}`,
    token,
  );
}

export async function fetchGraphTriples(
  token: string,
  kbId: string,
  reviewStatus = 'pending',
): Promise<GraphListResponse<GraphTriple>> {
  return adminGet<GraphListResponse<GraphTriple>>(
    `/admin/graph/list${buildQuery({ kb_id: kbId, type: 'triple', review_status: reviewStatus, page_size: 50 })}`,
    token,
  );
}


function subgraphNodeLimit(): number {
  if (typeof window === 'undefined') return 2000;
  const coarse = window.matchMedia?.('(pointer: coarse)')?.matches ?? false;
  return coarse || window.innerWidth <= 960 ? 1000 : 2000;
}

export async function fetchGraphSubgraph(
  token: string,
  kbId: string,
  keyword?: string,
  depth = 2,
  entityId?: string,
): Promise<GraphSubgraph> {

  return adminGet<GraphSubgraph>(
    `/admin/graph/subgraph${buildQuery({ kb_id: kbId, keyword, entity_id: entityId, depth, limit: subgraphNodeLimit() })}`,
    token,
  );
}

/** 连通块总览代表节点：后端按无向连通块划分，每块取度数最大实体 */
export type GraphOverviewNode = GraphEntity & {
  degree?: number;
  component_size?: number;
  component_edges?: number;
};

export type GraphOverview = {
  nodes: GraphOverviewNode[];
  totals: {
    entities: number;
    triples: number;
    components: number;
    isolated: number;
    /** 管理端专用：公共探索端点（include_deletable=False）不返回该字段 */
    isolated_deletable?: number;
  };
  truncated: boolean;
};

export async function fetchGraphOverview(
  token: string,
  kbId: string,
  limit = 2000,
): Promise<GraphOverview> {
  return adminGet<GraphOverview>(
    `/admin/graph/overview${buildQuery({ kb_id: kbId, limit })}`,
    token,
  );
}

export async function fetchGraphComponent(
  token: string,
  kbId: string,
  entityId: string,
): Promise<GraphSubgraph> {


  return adminGet<GraphSubgraph>(
    `/admin/graph/subgraph${buildQuery({ kb_id: kbId, component: entityId, limit: subgraphNodeLimit() })}`,
    token,
  );
}

export async function deleteGraphIsolatedEntities(
  token: string,
  kbId: string,
): Promise<{ deleted_entities: number; cleaned_mentions: number; skipped: number }> {
  return adminPost<{ deleted_entities: number; cleaned_mentions: number; skipped: number }>(
    `/admin/graph/delete-isolated${buildQuery({ kb_id: kbId })}`,
    token,
  );
}

export async function fetchGraphTripleDetail(
  token: string,
  kbId: string,
  tripleId: string,
): Promise<GraphTriple> {
  return adminGet<GraphTriple>(
    `/admin/graph/triple-detail${buildQuery({ kb_id: kbId, triple_id: tripleId })}`,
    token,
  );
}

/** 公共端三元组详情（轻量子图/全量载荷点击边时按需补载 content/evidence） */
export async function fetchPublicRelationDetail(
  token: string,
  relationId: string,
): Promise<GraphTriple> {
  return adminGet<GraphTriple>(`/graph/relations/${encodeURIComponent(relationId)}`, token);
}

export async function fetchGraphStats(token: string, kbId: string): Promise<GraphStats> {
  return adminGet<GraphStats>(`/admin/graph/stats${buildQuery({ kb_id: kbId })}`, token);
}

export async function resetKnowledgeGraph(token: string, kbId: string): Promise<Record<string, unknown>> {
  return adminPost<Record<string, unknown>>(
    `/admin/knowledge/databases/${encodeURIComponent(kbId)}/graph-build/reset`,
    token,
  );
}

export async function fetchGraphFailedChunks(
  token: string,
  kbId: string,
  page = 1,
  pageSize = 20,
): Promise<{ chunks: Array<Record<string, unknown>>; page: number; page_size: number; total: number }> {
  return adminGet<{ chunks: Array<Record<string, unknown>>; page: number; page_size: number; total: number }>(
    `/admin/knowledge/databases/${encodeURIComponent(kbId)}/graph-build/failed-chunks${buildQuery({ page, page_size: pageSize })}`,
    token,
  );
}

export async function fetchGraphBuildStatus(token: string, kbId: string): Promise<Record<string, unknown>> {
  return adminGet<Record<string, unknown>>(
    `/admin/knowledge/databases/${encodeURIComponent(kbId)}/graph-build/status`,
    token,
  );
}

export async function reviewGraphItem(
  token: string,
  itemType: 'entity' | 'triple',
  itemId: string,
  reviewStatus: ReviewStatus,
): Promise<Record<string, unknown>> {
  return adminPost<Record<string, unknown>>('/admin/graph/review', token, {
    item_type: itemType,
    item_id: itemId,
    review_status: reviewStatus,
  });
}

export type PublicGraphDatabase = { kb_id: string; name: string };

export async function fetchPublicGraphDatabases(token: string): Promise<{ databases: PublicGraphDatabase[] }> {
  return adminGet<{ databases: PublicGraphDatabase[] }>('/graph/databases', token);
}

export async function fetchPublicGraphSearch(
  token: string,
  q: string,
  kbId: string,
): Promise<{ query: string; kb_id: string; total: number; results: Array<Record<string, unknown>> }> {
  return adminGet<{ query: string; kb_id: string; total: number; results: Array<Record<string, unknown>> }>(
    `/graph/search${buildQuery({ q, kb_id: kbId, top_k: 10 })}`,
    token,
  );
}

export async function fetchPublicEntityNeighbors(
  token: string,
  entityId: string,
  depth = 2,
  limit = 200,
  kbId?: string,
): Promise<{ entity: GraphEntity; nodes: GraphEntity[]; edges: GraphTriple[] }> {
  return adminGet<{ entity: GraphEntity; nodes: GraphEntity[]; edges: GraphTriple[] }>(
    `/graph/entities/${encodeURIComponent(entityId)}/neighbors${buildQuery({ depth, limit, kb_id: kbId })}`,
    token,
  );
}

export async function fetchPublicGraphSubgraph(
  token: string,
  kbId: string,
  keyword?: string,
  entityId?: string,
  depth = 2,
  limit?: number,
): Promise<GraphSubgraph> {

  return adminGet<GraphSubgraph>(
    `/graph/subgraph${buildQuery({ kb_id: kbId, keyword, entity_id: entityId, depth, limit: limit ?? subgraphNodeLimit() })}`,
    token,
  );
}

/** 公共连通块总览：当前角色可见范围内每个连通块的代表节点（大图谱下钻导航入口） */
export async function fetchPublicGraphOverview(
  token: string,
  kbId: string,
  limit = 2000,
): Promise<GraphOverview> {
  return adminGet<GraphOverview>(
    `/graph/overview${buildQuery({ kb_id: kbId, limit })}`,
    token,
  );
}

export async function fetchPublicGraphComponent(
  token: string,
  kbId: string,
  entityId: string,
): Promise<GraphSubgraph> {


  return adminGet<GraphSubgraph>(
    `/graph/subgraph${buildQuery({ kb_id: kbId, component: entityId, limit: subgraphNodeLimit() })}`,
    token,
  );
}

/** typeahead 实体建议（ES 快路径 + PG 兜底，按名/别名/normalized_name 召回，角色可见性过滤） */
export type GraphSuggestItem = {
  entity_id: string;
  name: string;
  label?: string;
  aliases?: string[];
  /** 合格三元组端点计数（suggest 结果已按度数降序排序） */
  degree?: number;
};

type GraphSuggestResponse = {
  query: string;
  kb_id: string;
  total: number;
  results: GraphSuggestItem[];
};

/** 公共端 typeahead（游客/研究员/讲解员，按当前角色过滤可见实体） */
export async function fetchPublicGraphSuggest(
  token: string,
  q: string,
  kbId: string,
  limit = 10,
): Promise<GraphSuggestItem[]> {
  const payload = await adminGet<GraphSuggestResponse>(
    `/graph/suggest${buildQuery({ q, kb_id: kbId, limit })}`,
    token,
  );
  return payload.results ?? [];
}

/** 管理端 typeahead（admin 角色口径） */
export async function fetchAdminGraphSuggest(
  token: string,
  q: string,
  kbId: string,
  limit = 10,
): Promise<GraphSuggestItem[]> {
  const payload = await adminGet<GraphSuggestResponse>(
    `/admin/graph/suggest${buildQuery({ q, kb_id: kbId, limit })}`,
    token,
  );
  return payload.results ?? [];
}

/** 全量重建该库的实体名称 ES 投影（suggest 按名检索的快路径数据源） */
export async function rebuildGraphNameIndex(
  token: string,
  kbId: string,
): Promise<Record<string, unknown>> {
  return adminPost<Record<string, unknown>>(
    `/admin/graph/name-index/rebuild${buildQuery({ kb_id: kbId })}`,
    token,
  );
}

/** 全量图谱分页节点：keyset 游标字段（entity_id/kb_id/name/label/aliases） */
export type GraphFullNode = {
  entity_id: string;
  kb_id: string;
  name: string;
  label?: string;
  aliases?: string[];
};

/** 全量图谱分页边：轻量三元组（无 content/evidence，与子图 slim 口径一致） */
export type GraphFullEdge = {
  triple_id: string;
  kb_id: string;
  source_entity_id: string;
  target_entity_id: string;
  source_name?: string;
  target_name?: string;
  relation_type?: string;
  claim_type?: string;
  review_status?: ReviewStatus;
  vector_status?: string;
};

export type GraphFullPage = {
  nodes: GraphFullNode[];
  edges: GraphFullEdge[];
  next_nodes_after: string | null;
  next_edges_after: string | null;
  nodes_done: boolean;
  edges_done: boolean;
};

/** 单页全量图谱（GPU 渲染数据源）：节点/边独立 keyset 游标，循环拉取直至双流耗尽 */
export async function fetchGraphFullPage(
  token: string,
  kbId: string,
  options?: {
    admin?: boolean;
    nodesAfter?: string | null;
    edgesAfter?: string | null;
    nodeLimit?: number;
    edgeLimit?: number;
  },
): Promise<GraphFullPage> {
  const path = options?.admin ? '/admin/graph/full' : '/graph/full';
  return adminGet<GraphFullPage>(
    `${path}${buildQuery({
      kb_id: kbId,
      nodes_after: options?.nodesAfter ?? undefined,
      edges_after: options?.edgesAfter ?? undefined,
      node_limit: options?.nodeLimit,
      edge_limit: options?.edgeLimit,
    })}`,
    token,
  );
}

/** 循环拉取整库图谱（万级节点分页聚合）。onProgress 每页回报累计量，isCancelled 中止循环。 */
export async function fetchGraphFull(
  token: string,
  kbId: string,
  options?: {
    admin?: boolean;
    nodeLimit?: number;
    edgeLimit?: number;
    onProgress?: (loaded: { nodes: number; edges: number }) => void;
    isCancelled?: () => boolean;
  },
): Promise<{ nodes: GraphFullNode[]; edges: GraphFullEdge[] }> {
  const nodes: GraphFullNode[] = [];
  const edges: GraphFullEdge[] = [];
  const nodeById = new Map<string, GraphFullNode>();
  const edgeById = new Map<string, GraphFullEdge>();
  let nodesAfter: string | null = null;
  let edgesAfter: string | null = null;

  for (let page = 0; page < 2000; page += 1) {
    if (options?.isCancelled?.()) return { nodes, edges };
    const payload = await fetchGraphFullPage(token, kbId, {
      admin: options?.admin,
      nodesAfter,
      edgesAfter,
      nodeLimit: options?.nodeLimit,
      edgeLimit: options?.edgeLimit,
    });
    let nodesAdvanced = false;
    for (const node of payload.nodes ?? []) {
      if (!nodeById.has(node.entity_id)) {
        nodeById.set(node.entity_id, node);
        nodes.push(node);
        nodesAdvanced = true;
      }
    }
    let edgesAdvanced = false;
    for (const edge of payload.edges ?? []) {
      if (!edgeById.has(edge.triple_id)) {
        edgeById.set(edge.triple_id, edge);
        edges.push(edge);
        edgesAdvanced = true;
      }
    }
    options?.onProgress?.({ nodes: nodes.length, edges: edges.length });
    const done = payload.nodes_done && payload.edges_done;


    const cursorAdvanced =
      (payload.next_nodes_after ?? null) !== nodesAfter || (payload.next_edges_after ?? null) !== edgesAfter;
    if (done || (!nodesAdvanced && !edgesAdvanced && !cursorAdvanced)) break;
    nodesAfter = payload.next_nodes_after ?? null;
    edgesAfter = payload.next_edges_after ?? null;
  }
  return { nodes, edges };
}

export async function queueGraphVectorIndex(
  token: string,
  kbId: string,
  rebuild = false,
): Promise<Record<string, unknown>> {
  return adminPost<Record<string, unknown>>(
    `/admin/knowledge/databases/${encodeURIComponent(kbId)}/graph-build/index${buildQuery({ rebuild })}`,
    token,
  );
}

export type BuildableDocument = {
  document_id: string;
  title: string;
  pending_chunks: number;
};

export async function fetchBuildableDocuments(token: string, kbId: string): Promise<BuildableDocument[]> {
  const payload = await adminGet<{ documents: BuildableDocument[] }>(
    `/admin/knowledge/databases/${encodeURIComponent(kbId)}/graph-build/documents`,
    token,
  );
  return payload.documents || [];
}

export async function extractKnowledgeGraph(
  token: string,
  kbId: string,
  documentIds?: string[],
): Promise<Record<string, unknown>> {
  return adminPost<Record<string, unknown>>(
    `/admin/knowledge/databases/${encodeURIComponent(kbId)}/graph-build/extract`,
    token,
    documentIds && documentIds.length > 0 ? { document_ids: documentIds } : undefined,
  );
}

export async function reconcileKnowledgeGraph(token: string, kbId: string): Promise<Record<string, unknown>> {
  return adminPost<Record<string, unknown>>(
    `/admin/knowledge/databases/${encodeURIComponent(kbId)}/graph-build/reconcile`,
    token,
  );
}

export type EvaluationDataset = {
  dataset_id: string;
  kb_id: string;
  name: string;
  description?: string | null;
  item_count: number;
  has_gold_chunks: boolean;
  has_gold_answers: boolean;
  build_metadata: Record<string, unknown>;
  created_by?: string | null;
  created_at: string;
};

export type EvaluationRun = {
  run_id: string;
  kb_id: string;
  dataset_id: string;
  name: string;
  status: string;
  total_items: number;
  completed_items: number;
  metrics?: Record<string, number> | null;
  overall_score?: number | null;
  created_at: string;
};

export async function fetchEvaluationDatasets(token: string, kbId: string): Promise<EvaluationDataset[]> {
  const payload = await adminGet<{ datasets: EvaluationDataset[] }>(
    `/admin/evaluation/datasets${buildQuery({ kb_id: kbId, page_size: 50 })}`,
    token,
  );
  return payload.datasets || [];
}

export async function createEvaluationDataset(
  token: string,
  kbId: string,
  name: string,
): Promise<EvaluationDataset> {
  return adminPost<EvaluationDataset>('/admin/evaluation/datasets', token, { kb_id: kbId, name });
}

export async function importEvaluationDataset(
  token: string,
  datasetId: string,
  file: File,
): Promise<{ imported: number }> {
  return adminUpload<{ imported: number }>(
    `/admin/evaluation/datasets/${encodeURIComponent(datasetId)}/import`,
    token,
    file,
  );
}

export async function generateEvaluationDataset(
  token: string,
  datasetId: string,
  options: { testset_size?: number; max_chunks?: number; num_personas?: number } = {},
): Promise<Record<string, unknown>> {
  return adminPost<Record<string, unknown>>(
    `/admin/evaluation/datasets/${encodeURIComponent(datasetId)}/generate`,
    token,
    {
      testset_size: options.testset_size ?? 10,
      max_chunks: options.max_chunks ?? 60,
      num_personas: options.num_personas ?? 3,
    },
  );
}

export async function fetchEvaluationRuns(token: string, kbId: string): Promise<EvaluationRun[]> {
  const payload = await adminGet<{ runs: EvaluationRun[] }>(
    `/admin/evaluation/runs${buildQuery({ kb_id: kbId, page_size: 50 })}`,
    token,
  );
  return payload.runs || [];
}

export async function createEvaluationRun(
  token: string,
  datasetId: string,
  name: string,
): Promise<Record<string, unknown>> {
  return adminPost<Record<string, unknown>>('/admin/evaluation/runs', token, {
    dataset_id: datasetId,
    name,
    retrieval_config: {},
  });
}

export async function fetchEvaluationRunResult(
  token: string,
  runId: string,
): Promise<{ run: EvaluationRun; items: Record<string, unknown>[]; total: number }> {
  return adminGet<{ run: EvaluationRun; items: Record<string, unknown>[]; total: number }>(
    `/admin/evaluation/runs/${encodeURIComponent(runId)}/results`,
    token,
  );
}

export async function downloadEvaluationRun(token: string, runId: string): Promise<void> {
  await withAuthRetry<void>(async (accessToken) => {
    const response = await fetch(
      `${API_BASE}/admin/evaluation/runs/${encodeURIComponent(runId)}/export?format=jsonl`,
      { headers: { Authorization: `Bearer ${accessToken}` } },
    );
    if (!response.ok) {
      throw httpError(response.status, await response.json().catch(() => ({})), `导出失败 ${response.status}`);
    }
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = `rag-evaluation-${runId}.jsonl`;
    anchor.click();
    URL.revokeObjectURL(url);
  }, token);
}

/** 读取当前用户的记忆开关。 */
export async function getMemoryPreferences(token: string): Promise<MemoryPreference> {
  return request<MemoryPreference>('/user/memories/preferences', token);
}

/** 更新当前用户的记忆开关。 */
export async function updateMemoryPreferences(
  token: string,
  body: Partial<MemoryPreference>,
): Promise<MemoryPreference> {
  return request<MemoryPreference>('/user/memories/preferences', token, {
    method: 'PATCH',
    body,
  });
}

/** 列出当前用户的记忆（偏好 + 列表）。 */
export async function listMemories(token: string): Promise<MemoryOverview> {
  return request<MemoryOverview>('/user/memories', token);
}

/** 删除当前用户的一条记忆。 */
export async function deleteMemory(token: string, entity: string): Promise<{ deleted: boolean; entity: string }> {
  return request<{ deleted: boolean; entity: string }>(
    `/user/memories/${encodeURIComponent(entity)}`,
    token,
    { method: 'DELETE' },
  );
}

/** 清空当前用户的全部记忆。 */
export async function deleteAllMemories(token: string): Promise<{ deleted: boolean }> {
  return request<{ deleted: boolean }>('/user/memories', token, { method: 'DELETE' });
}

/** 清空当前用户的全部历史对话（会话与消息）。 */
export async function deleteAllChatSessions(token: string): Promise<{ deleted: boolean; deleted_sessions: number }> {
  return request<{ deleted: boolean; deleted_sessions: number }>('/user/chat/sessions', token, { method: 'DELETE' });
}


/** 获取当前角色配置的可视化图谱知识库。 */
export async function fetchConfiguredGraphDatabases(token: string): Promise<{ databases: PublicGraphDatabase[] }> {
  return adminGet<{ databases: PublicGraphDatabase[] }>('/graph/configured-databases', token);
}

/** 列出常用知识库中可导入的文件。传入 kbId 以标记已导入到该库的文件。 */
export async function fetchCommonKbImportable(
  token: string,
  kbId?: string,
): Promise<{ files: CommonKbImportableFile[] }> {
  const query = kbId ? `?kb_id=${encodeURIComponent(kbId)}` : '';
  return adminGet<{ files: CommonKbImportableFile[] }>(
    `/admin/knowledge/common-kb/importable${query}`,
    token,
  );
}

/** 从常用知识库导入文件到目标知识库（只读引用投影）。 */
export async function importCommonKbFiles(
  token: string,
  kbId: string,
  sourceFileIds: string[],
): Promise<CommonKbImportResult[]> {
  return adminPost<CommonKbImportResult[]>(
    `/admin/knowledge/databases/${encodeURIComponent(kbId)}/import-common-kb`,
    token,
    { source_file_ids: sourceFileIds },
  );
}

/** 移除目标知识库对常用知识库文件的引用（仅删投影，不删源数据）。 */
export async function removeCommonKbImport(token: string, kbId: string, fileId: string): Promise<{ removed: boolean }> {
  return adminPost<{ removed: boolean }>(
    `/admin/knowledge/databases/${encodeURIComponent(kbId)}/files/${encodeURIComponent(fileId)}/remove-import`,
    token,
  );
}

/** 获取可视化图谱配置（按角色分组）。 */
export async function fetchVisualizationGraphConfig(token: string): Promise<VisualizationGraphConfigOut> {
  return adminGet<VisualizationGraphConfigOut>('/admin/visualization-graph/config', token);
}

/** 设置某角色展示的可视化图谱知识库。 */
export async function updateVisualizationGraphConfig(
  token: string,
  role: VisualizationGraphRole,
  kbIds: string[],
): Promise<VisualizationGraphConfigOut> {
  return adminPut<VisualizationGraphConfigOut>('/admin/visualization-graph/config', token, { role, kb_ids: kbIds });
}
export type { CommonKbImportableFile } from './types';




export type SkillStage = 'output' | 'review' | 'classify' | 'retrieve_route';
export type SkillStatus = 'draft' | 'shadow' | 'active' | 'disabled' | 'archived';
export type SkillSlot = 'tool_intent' | 'query_rewrite';

export type SkillMetadata = {
  display_name: string;
  description: string;
  triggers: string[];
  priority: number;
  category?: SkillSlot | string | null;
};

export type ManagedSkill = {
  id: number;
  skill_key: string;
  stage: SkillStage;
  skill_type: string;
  status: SkillStatus;
  current_version: number;
  version_count: number;
  has_unpublished: boolean;
  metadata: SkillMetadata;
  instructions_preview: string;
  published_at: string | null;
  updated_at: string;
  updated_by: string | null;
};

export type ManagedSkillVersion = {
  version: number;
  metadata: SkillMetadata;
  instructions: string;
  change_note: string | null;
  created_by: string | null;
  created_at: string;
  is_current: boolean;
};

export type ManagedSkillDetail = Omit<ManagedSkill, 'version_count' | 'instructions_preview'> & {
  instructions: string;
  created_by: string | null;
  created_at: string;
  versions: ManagedSkillVersion[];
};

export type SkillDryRunResult = {
  without_skill: string;
  with_skill: string;
  injected_keys: string[];
  matched_triggers: string[];
  scanner_hits: string[];
  bundle_chars: number;
  token_estimate: number;
  truncated_at: string | null;
  char_budget?: number;
  note?: string;
};

export type SkillHealth = {
  worker_pid: number;
  fail_open_counts_last_hour: Record<string, number>;
  sentinel_unavailable_count_last_hour: number;
  sentinel: { key: string; active: boolean; available: boolean };
};

export const SKILL_STAGE_LABELS: Record<SkillStage, string> = {
  output: '最终输出',
  review: '答案复核',
  classify: '问题分类',
  retrieve_route: '检索路由',
};

export const SKILL_STATUS_LABELS: Record<SkillStatus, string> = {
  draft: '草稿',
  shadow: '影子观察',
  active: '已生效',
  disabled: '已停用',
  archived: '已归档',
};

/** 422 detail：{ message, rules }（scanner 命中规则 / 矩阵非法流转等） */
export function extractSkillErrorRules(err: unknown): string[] {
  const payload = (err as { __payload?: { detail?: { rules?: unknown } } } | null)?.__payload;
  const rules = payload?.detail?.rules;
  return Array.isArray(rules) ? rules.map(String) : [];
}

/** 导入失败的 422 detail：{ message, errors, audit } → 提取错误清单 */
export function extractSkillImportErrors(err: unknown): { message: string; errors: string[]; audit: SkillAuditReport | null } {
  const payload = (err as { __payload?: { detail?: { message?: unknown; errors?: unknown; audit?: unknown } } } | null)?.__payload;
  const detail = payload?.detail;
  const errors = Array.isArray(detail?.errors) ? detail!.errors.map(String) : [];
  const message = typeof detail?.message === 'string' ? detail.message : err instanceof Error ? err.message : '导入失败';
  const audit = detail?.audit && typeof detail.audit === 'object' ? (detail.audit as SkillAuditReport) : null;
  return { message, errors, audit };
}

export async function fetchSkills(token: string, stage?: string, status?: string): Promise<ManagedSkill[]> {
  const query = new URLSearchParams();
  if (stage) query.set('stage', stage);
  if (status) query.set('status', status);
  const qs = query.toString();
  const payload = await adminGet<{ skills: ManagedSkill[] }>(`/admin/skills${qs ? `?${qs}` : ''}`, token);
  return payload.skills || [];
}

export async function fetchSkillDetail(token: string, skillId: number): Promise<ManagedSkillDetail> {
  const payload = await adminGet<{ skill: ManagedSkillDetail }>(`/admin/skills/${skillId}`, token);
  return payload.skill;
}

export async function createSkill(
  token: string,
  body: {
    skill_key: string;
    stage: SkillStage;
    metadata: SkillMetadata;
    instructions: string;
    skill_type?: string;
    change_note?: string | null;
  },
): Promise<{ skill: { id: number; skill_key: string; status: SkillStatus; current_version: number } }> {
  return adminPost('/admin/skills', token, body);
}


export async function publishSkill(
  token: string,
  skillId: number,
  body: { version: number; target_status: 'shadow' | 'active'; confirm: true },
): Promise<{ skill: { id: number; status: SkillStatus; current_version: number } }> {
  return adminPost(`/admin/skills/${skillId}/publish`, token, body);
}

export async function setSkillStatus(
  token: string,
  skillId: number,
  target_status: SkillStatus,
): Promise<{ skill: { id: number; status: SkillStatus; current_version: number } }> {
  return adminPost(`/admin/skills/${skillId}/status`, token, { target_status });
}

export async function rollbackSkill(
  token: string,
  skillId: number,
  version: number,
): Promise<{ skill: { id: number; status: SkillStatus; current_version: number } }> {
  return adminPost(`/admin/skills/${skillId}/rollback`, token, { version });
}

export async function dryRunSkill(
  token: string,
  skillId: number,
  body: { question: string; version?: number | null; slot?: SkillSlot | null },
): Promise<SkillDryRunResult> {
  return adminPost(`/admin/skills/${skillId}/dry-run`, token, body);
}

export async function rescanSkill(
  token: string,
  skillId: number,
): Promise<{ skill_id: number; skill_key: string; clean: boolean; rules: string[]; recommendation: string }> {
  return adminPost(`/admin/skills/${skillId}/rescan`, token, {});
}

export async function emergencyDisableAllSkills(
  token: string,
  body: { clear?: boolean; confirm?: boolean; ttl_seconds?: number },
): Promise<{ cutoff: boolean; key: string; ttl_seconds?: number }> {
  return adminPost('/admin/skills/emergency-disable-all', token, body);
}

export async function fetchSkillHealth(token: string): Promise<SkillHealth> {
  return adminGet<SkillHealth>('/admin/skills/health', token);
}

export async function deleteSkillDraft(
  token: string,
  skillId: number,
): Promise<{ deleted: boolean; id: number; archived: boolean }> {
  return adminDelete<{ deleted: boolean; id: number; archived: boolean }>(`/admin/skills/${skillId}`, token);
}


export type SkillAuditFinding = {
  rule_id: string;
  severity: 'LOW' | 'HIGH' | 'CRITICAL' | string;
  file: string;
  line: number | null;
  message: string;
};

export type SkillAuditReport = {
  blocked: boolean;
  summary: string;
  counts: Record<string, number>;
  findings: SkillAuditFinding[];
  skipped_files?: string[];
};

export type SkillImportReport = {
  ok: boolean;
  skill_key: string;
  warnings: string[];
  audit: SkillAuditReport;
  skill: { id: number; skill_key: string; stage: string; status: string; current_version: number } | null;
};

export async function importSkillFolder(token: string, files: File[]): Promise<SkillImportReport> {

  const form = new FormData();
  for (const f of files) {
    const rel = (f as File & { webkitRelativePath?: string }).webkitRelativePath || f.name;
    form.append('files', f, f.name);
    form.append('paths', rel);
  }
  return withAuthRetry<SkillImportReport>(async (accessToken) => {
    const response = await fetch(`${API_BASE}/admin/skills/import`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${accessToken}` },
      body: form,
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw httpError(response.status, payload, `请求失败 ${response.status}`);
    }
    return payload as SkillImportReport;
  }, token);
}
