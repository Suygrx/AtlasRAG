export type Role = 'visitor' | 'researcher' | 'docent' | 'admin' | 'superadmin';

export type UserSession = {
  userId?: string;
  username: string;
  displayName?: string;
  phone?: string;
  role: Role;
  token?: string;
  refreshToken?: string;
  expiresAt?: number; // epoch ms，访问令牌过期时间
};

export const roleLabels: Record<Role, string> = {
  visitor: '游客',
  researcher: '研究人员',
  docent: '讲解员',
  admin: '知识库管理员',
  superadmin: '超级管理员',
};

/** 知识库实体（对应后端 /admin/knowledge/databases 返回结构）。 */
export type KnowledgeBase = {
  kb_id: string;
  name: string;
  description?: string | null;
  embedding_model_spec?: string | null;
  llm_model_spec?: string | null;
  query_params?: Record<string, unknown> | null;
  additional_params?: Record<string, unknown> | null;
  share_config?: Record<string, unknown> | null;
  sample_questions?: unknown[] | null;
  is_system?: boolean;
  created_by?: string | null;
  created_at: string;
  updated_at: string;
};


/** 用户记忆偏好/开关（对应后端 /user/memories/preferences）。 */
export type MemoryPreference = {
  memory_enabled: boolean;
  store_preferences: boolean;
  inject_memories: boolean;
};

/** 单条跨会话长期记忆。
 *
 * 两套数据形状并存（服务端按 `memory_schema` 说明用的是哪套）：
 * - v1（旧链路）：`entity`（主题名）+ `preference`（一句偏好）；
 * - v2（类型化记忆）：`title`（短标签）+ `content`（自含陈述）+ 类型（事实/经历/流程）。
 * 展示层统一按 「title ?? entity」/「content ?? preference」取值，不对模式分支。
 */
export type MemoryItem = {
  memory_id: string;
  entity?: string;
  preference?: string;
  title?: string;
  content?: string;
  memory_type: string;
  /** 服务端给出的中文类型标签（v2 提供）；缺失时前端按 memory_type 兜底映射。 */
  type_label?: string;
  importance: number;
  confidence: number;
  recurrence_count?: number;
  last_active_at: string | null;
  occurred_at?: string | null;
  access_count?: number;
  expires_at?: string | null;
};

/** 记忆概览：偏好 + 记忆列表。 */
export type MemoryOverview = {
  preferences: MemoryPreference;
  memories: MemoryItem[];
  /** 记忆数据源：v1 = 旧链路（按 entity 删除），v2 = 类型化记忆（按 memory_id 删除）。 */
  memory_schema?: 'v1' | 'v2';
};


/** 可视化图谱配置角色：游客/讲解员/研究人员。 */
export type VisualizationGraphRole = 'visitor' | 'docent' | 'researcher';

/** 角色可视化图谱配置项。 */
export type VisualizationGraphConfigItem = {
  role: string;
  kb_id: string;
  sort_order: number;
  enabled: boolean;
};

/** 角色可视化图谱配置响应（按角色分组的列表）。 */
export type VisualizationGraphConfigOut = {
  configs: Record<string, VisualizationGraphConfigItem[]>;
};

/** 常用知识库中可导入的文件/文件夹（含层级信息，用于目录式选择）。 */
export type CommonKbImportableFile = {
  file_id: string;
  filename: string;
  /** 展示名（文件/文件夹名，不含父目录前缀）。 */
  name?: string;
  is_folder?: boolean;
  parent_id?: string | null;
  file_type?: string | null;
  status?: string | null;
  file_size?: number | null;
  parse_status?: string;
  review_status?: string;
  has_document?: boolean;
  kb_id?: string;
  /** 是否已导入到当前目标知识库（基于 KnowledgeFileImport 映射判断）。 */
  is_imported?: boolean;
};

/** 从常用知识库导入后的投影文件信息。 */
export type CommonKbImportResult = {
  file_id: string;
  kb_id: string;
  document_id?: string | null;
  source_file_id: string;
  source_document_id?: string | null;
  filename: string;
  status: string;
  parse_status: string;
  is_readonly: boolean;
  sync_status: string;
};
