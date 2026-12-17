import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  KeyRound, Pencil, RefreshCw, TriangleAlert, UserPlus, Users,
} from 'lucide-react';
import {
  createAdminUser, deleteAdminUser, fetchAdminUsers, updateAdminUser,
  type AdminUser, type AdminUserListResponse,
} from '../api';
import { roleLabels, type Role } from '../types';

type UserManagementPanelProps = {
  token: string;
  currentUserId?: string;
};

type EditorState = {
  open: boolean;
  editing: AdminUser | null;
  phone: string;
  display_name: string;
  password: string;
  role: Role;
  status: 'active' | 'disabled';
};

const PAGE_SIZE = 20;
const PHONE_RE = /^1[3-9]\d{9}$/;
const EMPTY_EDITOR: EditorState = {
  open: false,
  editing: null,
  phone: '',
  display_name: '',
  password: '',
  role: 'visitor',
  status: 'active',
};

function formatTime(value?: string | null) {
  if (!value) return '-';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return '-';
  const pad = (num: number) => String(num).padStart(2, '0');
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

function UserManagementPanel({ token, currentUserId }: UserManagementPanelProps) {
  const [users, setUsers] = useState<AdminUser[]>([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(1);
  const [search, setSearch] = useState('');
  const [roleFilter, setRoleFilter] = useState('');
  const [statusFilter, setStatusFilter] = useState('');
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [success, setSuccess] = useState('');
  const [editor, setEditor] = useState<EditorState>(EMPTY_EDITOR);

  const applyPayload = useCallback((payload: AdminUserListResponse) => {
    setUsers(payload.users || []);
    setTotal(payload.total || 0);
  }, []);

  const load = useCallback(async (showLoading = false) => {
    if (showLoading) setLoading(true);
    setError('');
    try {
      applyPayload(await fetchAdminUsers(token, {
        search: search || undefined,
        role: roleFilter || undefined,
        status: statusFilter || undefined,
        page,
        page_size: PAGE_SIZE,
      }));
    } catch (err) {
      setError(err instanceof Error ? err.message : '用户列表加载失败');
    } finally {
      if (showLoading) setLoading(false);
    }
  }, [token, applyPayload, search, roleFilter, statusFilter, page]);

  useEffect(() => {
    void load(true);
  }, [load]);

  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));
  useEffect(() => {
    if (!loading && total > 0 && page > totalPages) setPage(totalPages);
  }, [loading, total, totalPages, page]);

  const openCreate = () => {
    setError('');
    setSuccess('');
    setEditor({ ...EMPTY_EDITOR, open: true });
  };

  const openEdit = (user: AdminUser) => {
    setError('');
    setSuccess('');
    setEditor({
      open: true,
      editing: user,
      phone: user.phone,
      display_name: user.display_name,
      password: '',
      role: user.role,
      status: user.status,
    });
  };

  const closeEditor = () => setEditor(EMPTY_EDITOR);

  const saveUser = async () => {
    if (busy || !editor.open) return;
    if (!PHONE_RE.test(editor.phone.trim())) {
      setError('请输入正确的手机号');
      return;
    }
    if (editor.editing) {
      if (editor.password && (
        editor.password.length < 8
        || editor.password.length > 64
        || !/[A-Za-z]/.test(editor.password)
        || !/\d/.test(editor.password)
      )) {
        setError('密码需为 8-64 位，且同时包含字母和数字');
        return;
      }
    } else if (
      editor.password.length < 8
      || editor.password.length > 64
      || !/[A-Za-z]/.test(editor.password)
      || !/\d/.test(editor.password)
    ) {
      setError('密码需为 8-64 位，且同时包含字母和数字');
      return;
    }

    setBusy(true);
    setError('');
    try {
      if (editor.editing) {
        await updateAdminUser(token, editor.editing.user_id, {
          phone: editor.phone,
          display_name: editor.display_name,
          password: editor.password || undefined,
          role: editor.role,
          status: editor.status,
        });
        setSuccess('用户信息已更新');
      } else {
        await createAdminUser(token, {
          phone: editor.phone,
          password: editor.password,
          display_name: editor.display_name || undefined,
          role: editor.role,
        });
        setSuccess('用户已创建');
      }
      closeEditor();
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : '用户保存失败');
    } finally {
      setBusy(false);
    }
  };

  const removeUser = async (user: AdminUser) => {
    if (busy || user.user_id === currentUserId) return;
    if (!window.confirm(`确定删除用户「${user.display_name || user.phone}」吗？`)) return;
    setBusy(true);
    setError('');
    setSuccess('');
    try {
      await deleteAdminUser(token, user.user_id);
      setSuccess('用户已删除');
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : '用户删除失败');
    } finally {
      setBusy(false);
    }
  };

  const visibleRange = useMemo(() => {
    if (!total) return '共 0 条';
    return `第 ${(page - 1) * PAGE_SIZE + 1}-${Math.min(page * PAGE_SIZE, total)} 条，共 ${total} 条`;
  }, [page, total]);

  return (
    <section className="task-panel user-management-panel">
      <header className="task-panel-header">
        <div className="task-panel-title">
          <span className="task-panel-icon"><Users size={20} /></span>
          <div>
            <h2>用户管理</h2>
            <p>维护平台账号、角色权限与启用状态</p>
          </div>
        </div>
        <div className="task-panel-actions">
          <input
            className="user-search-input"
            value={search}
            placeholder="搜索手机号或昵称"
            onChange={(event) => {
              setSearch(event.target.value);
              setPage(1);
            }}
          />
          <label className="task-filter">
            角色
            <select
              value={roleFilter}
              onChange={(event) => {
                setRoleFilter(event.target.value);
                setPage(1);
              }}
            >
              <option value="">全部</option>
              {(Object.keys(roleLabels) as Role[]).map((role) => (
                <option key={role} value={role}>{roleLabels[role]}</option>
              ))}
            </select>
          </label>
          <label className="task-filter">
            状态
            <select
              value={statusFilter}
              onChange={(event) => {
                setStatusFilter(event.target.value);
                setPage(1);
              }}
            >
              <option value="">全部</option>
              <option value="active">启用</option>
              <option value="disabled">禁用</option>
            </select>
          </label>
          <button type="button" className="task-refresh-button" onClick={() => void load(true)} disabled={loading || busy}>
            <RefreshCw size={15} className={loading ? 'spin' : ''} />
            刷新
          </button>
          <button type="button" className="user-create-button" onClick={openCreate} disabled={busy}>
            <UserPlus size={15} />
            新增用户
          </button>
        </div>
      </header>

      {success ? <div className="model-toast success">{success}</div> : null}
      {error ? <div className="model-toast error"><TriangleAlert size={15} />{error}</div> : null}

      {editor.open ? (
        <div className="user-editor">
          <div className="user-editor-heading">
            <strong>{editor.editing ? '编辑用户' : '新增用户'}</strong>
            <button type="button" onClick={closeEditor}>取消</button>
          </div>
          <div className="user-editor-grid">
            <label>
              手机号
              <input
                value={editor.phone}
                inputMode="numeric"
                onChange={(event) => setEditor((state) => ({
                  ...state,
                  phone: event.target.value.replace(/[^\d]/g, '').slice(0, 11),
                }))}
              />
            </label>
            <label>
              昵称
              <input
                value={editor.display_name}
                onChange={(event) => setEditor((state) => ({ ...state, display_name: event.target.value }))}
                placeholder="默认手机号脱敏显示"
              />
            </label>
            <label>
              {editor.editing ? '重置密码' : '密码'}
              <input
                type="password"
                value={editor.password}
                autoComplete="new-password"
                placeholder={editor.editing ? '留空则不修改' : '8-64 位，包含字母和数字'}
                onChange={(event) => setEditor((state) => ({ ...state, password: event.target.value }))}
              />
            </label>
            <label>
              权限角色
              <select
                value={editor.role}
                onChange={(event) => setEditor((state) => ({ ...state, role: event.target.value as Role }))}
              >
                {(Object.keys(roleLabels) as Role[]).map((role) => (
                  <option key={role} value={role}>{roleLabels[role]}</option>
                ))}
              </select>
            </label>
            {editor.editing ? (
              <label>
                状态
                <select
                  value={editor.status}
                  onChange={(event) => setEditor((state) => ({
                    ...state,
                    status: event.target.value as EditorState['status'],
                  }))}
                >
                  <option value="active">启用</option>
                  <option value="disabled">禁用</option>
                </select>
              </label>
            ) : null}
          </div>
          <div className="user-editor-actions">
            <button type="button" className="primary" onClick={() => void saveUser()} disabled={busy}>
              <KeyRound size={15} />
              {busy ? '保存中...' : '保存'}
            </button>
          </div>
        </div>
      ) : null}

      <div className="admin-table-wrap user-table-wrap">
        <table className="admin-table user-table">
          <thead>
            <tr>
              <th>用户</th>
              <th>手机号</th>
              <th>权限角色</th>
              <th>状态</th>
              <th>注册时间</th>
              <th>最后登录</th>
              <th>操作</th>
            </tr>
          </thead>
          <tbody>
            {users.map((user) => (
              <tr key={user.user_id}>
                <td>
                  <div className="kb-table-title">{user.display_name || user.username}</div>
                  <div className="kb-table-caption">{user.is_system ? '系统账号' : user.user_id}</div>
                </td>
                <td>{user.phone}</td>
                <td>{roleLabels[user.role] || user.role}</td>
                <td>
                  <span className={`kb-status-pill ${user.status === 'active' ? 'ok' : 'idle'}`}>
                    {user.status === 'active' ? '启用' : '禁用'}
                  </span>
                </td>
                <td>{formatTime(user.created_at)}</td>
                <td>{formatTime(user.last_login_at)}</td>
                <td className="admin-row-actions">
                  <button type="button" onClick={() => openEdit(user)} disabled={busy}>
                    <Pencil size={14} />
                    编辑
                  </button>
                  <button
                    type="button"
                    className="danger"
                    onClick={() => void removeUser(user)}
                    disabled={busy || user.user_id === currentUserId}
                    title={user.user_id === currentUserId ? '不能删除当前登录账号' : '删除用户'}
                  >
                    删除
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="kb-pagination task-pagination">
        <span>{visibleRange}</span>
        <button type="button" disabled={loading || busy || page <= 1} onClick={() => setPage((value) => Math.max(1, value - 1))}>
          上一页
        </button>
        <span>{page} / {totalPages}</span>
        <button type="button" disabled={loading || busy || page >= totalPages} onClick={() => setPage((value) => Math.min(totalPages, value + 1))}>
          下一页
        </button>
      </div>

      {!loading && users.length === 0 ? (
        <div className="task-empty">
          <span>暂无用户</span>
          <p className="task-empty-hint">调整筛选条件或新增平台用户。</p>
        </div>
      ) : null}
    </section>
  );
}

export default UserManagementPanel;
