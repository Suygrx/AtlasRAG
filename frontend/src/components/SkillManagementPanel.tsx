import { useCallback, useEffect, useState } from 'react';
import { FlaskConical, FolderDown, ShieldAlert, Sparkles, TriangleAlert } from 'lucide-react';
import {
  extractSkillErrorRules,
  extractSkillImportErrors,
  deleteSkillDraft,
  dryRunSkill,
  emergencyDisableAllSkills,
  fetchSkillDetail,
  fetchSkillHealth,
  fetchSkills,
  importSkillFolder,
  rescanSkill,
  rollbackSkill,
  type ManagedSkill,
  type ManagedSkillDetail,
  type SkillAuditReport,
  type SkillDryRunResult,
  type SkillHealth,
  type SkillSlot,
} from '../api';

function AuditReportBlock({ audit }: { audit: SkillAuditReport }) {
  return (
    <div className="skill-import-audit">
      <div className="skill-import-audit-summary">
        <span className={`kb-status-pill ${audit.blocked ? 'failed' : 'ok'}`}>{audit.blocked ? '审计阻断' : '审计通过'}</span>
        <code>{audit.summary}</code>
      </div>
      {audit.findings.length > 0 ? (
        <table className="admin-table">
          <thead>
            <tr>
              <th>级别</th>
              <th>规则</th>
              <th>文件</th>
              <th>说明</th>
            </tr>
          </thead>
          <tbody>
            {audit.findings.map((f, idx) => (
              <tr key={idx}>
                <td>
                  <span className={`kb-status-pill ${f.severity === 'CRITICAL' ? 'failed' : f.severity === 'HIGH' ? 'warn' : 'idle'}`}>
                    {f.severity}
                  </span>
                </td>
                <td><code>{f.rule_id}</code></td>
                <td className="skill-audit-file">{f.file}{f.line ? `:${f.line}` : ''}</td>
                <td>{f.message}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : (
        <p className="skill-import-clean">未发现任何安全问题。</p>
      )}
    </div>
  );
}

type SkillManagementPanelProps = {
  token: string;
};

function SkillManagementPanel({ token }: SkillManagementPanelProps) {
  const [skills, setSkills] = useState<ManagedSkill[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [success, setSuccess] = useState('');

  const [importOpen, setImportOpen] = useState(false);
  const [pickedFiles, setPickedFiles] = useState<File[]>([]);
  const [importing, setImporting] = useState(false);
  const [importErrors, setImportErrors] = useState<string[]>([]);
  const [importWarnings, setImportWarnings] = useState<string[]>([]);
  const [importAudit, setImportAudit] = useState<SkillAuditReport | null>(null);

  const [editorOpen, setEditorOpen] = useState(false);
  const [detail, setDetail] = useState<ManagedSkillDetail | null>(null);
  const [ruleHits, setRuleHits] = useState<string[]>([]);

  const [dryRunQuestion, setDryRunQuestion] = useState('');
  const [dryRunSlot, setDryRunSlot] = useState<'' | SkillSlot>('');
  const [dryRunResult, setDryRunResult] = useState<SkillDryRunResult | null>(null);
  const [dryRunning, setDryRunning] = useState(false);

  const [health, setHealth] = useState<SkillHealth | null>(null);
  const [emergencyConfirming, setEmergencyConfirming] = useState(false);

  const flash = useCallback((msg: string) => {
    setSuccess(msg);
    window.setTimeout(() => setSuccess(''), 4000);
  }, []);

  const load = useCallback(async () => {
    setError('');
    try {
      setSkills(await fetchSkills(token));
      setHealth(await fetchSkillHealth(token));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Skill 列表加载失败');
    }
    setLoading(false);
  }, [token]);

  useEffect(() => {
    setLoading(true);
    void load();
  }, [load]);

  const openDetail = useCallback(
    async (skillId: number) => {
      setError('');
      try {
        const d = await fetchSkillDetail(token, skillId);
        setDetail(d);
        setEditorOpen(true);
        setRuleHits([]);
        setDryRunResult(null);
      } catch (err) {
        setError(err instanceof Error ? err.message : '加载失败');
      }
    },
    [token],
  );

  const doImport = useCallback(async () => {
    if (pickedFiles.length === 0 || importing) return;
    setImporting(true);
    setError('');
    setImportErrors([]);
    setImportWarnings([]);
    setImportAudit(null);
    try {
      const report = await importSkillFolder(token, pickedFiles);
      setImportWarnings(report.warnings || []);
      setImportAudit(report.audit || null);
      flash(`Skill「${report.skill_key}」导入成功（审计通过，已生效）`);
      setPickedFiles([]);
      await load();
    } catch (err) {
      const { message, errors, audit } = extractSkillImportErrors(err);
      setImportErrors(errors.length > 0 ? errors : [message]);
      if (audit) setImportAudit(audit);
    } finally {
      setImporting(false);
    }
  }, [token, pickedFiles, importing, load, flash]);



  const doRollback = useCallback(
    async (skill: ManagedSkill) => {
      const input = window.prompt(`回滚到哪个版本？（当前生效 v${skill.current_version}，输入版本号）`);
      if (!input) return;
      const version = Number.parseInt(input, 10);
      if (!Number.isFinite(version) || version < 1) {
        setError('版本号无效');
        return;
      }
      setError('');
      try {
        await rollbackSkill(token, skill.id, version);
        flash(`已回滚到 v${version}`);
        await load();
      } catch (err) {
        setRuleHits(extractSkillErrorRules(err));
        setError(err instanceof Error ? err.message : '回滚失败');
      }
    },
    [token, load, flash],
  );

  const doDelete = useCallback(
    async (skill: ManagedSkill) => {
      if (!window.confirm(`确认删除「${skill.skill_key}」？删除不可恢复。`)) return;
      setError('');
      try {
        const result = await deleteSkillDraft(token, skill.id);
        flash(result.archived ? '已转入归档（archived，留档可查）；再次删除将彻底清除' : '已彻底删除');
        if (editorOpen) setEditorOpen(false);
        await load();
      } catch (err) {
        setRuleHits(extractSkillErrorRules(err));
        setError(err instanceof Error ? err.message : '删除失败');
      }
    },
    [token, load, flash, editorOpen],
  );

  const doDryRun = useCallback(async () => {
    if (!detail || !dryRunQuestion.trim()) return;
    setDryRunning(true);
    setError('');
    try {
      setDryRunResult(
        await dryRunSkill(token, detail.id, {
          question: dryRunQuestion.trim(),
          slot: detail.stage === 'retrieve_route' ? dryRunSlot || null : null,
        }),
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'dry-run 失败');
    } finally {
      setDryRunning(false);
    }
  }, [token, detail, dryRunQuestion, dryRunSlot]);

  const doRescan = useCallback(
    async (skill: ManagedSkill) => {
      setError('');
      try {
        const result = await rescanSkill(token, skill.id);
        if (result.clean) {
          flash('重扫完成：全部版本无命中');
        } else {
          setError(`重扫命中规则 ${result.rules.join('、')}——${result.recommendation}`);
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : '重扫失败');
      }
    },
    [token, flash],
  );

  const doEmergency = useCallback(
    async (clear: boolean) => {
      setError('');
      try {
        const result = await emergencyDisableAllSkills(token, clear ? { clear, confirm: true } : {});
        flash(result.cutoff ? '紧急熔断已开启（TTL 自动过期）' : '紧急熔断已解除');
        setEmergencyConfirming(false);
        await load();
      } catch (err) {
        setError(err instanceof Error ? err.message : '操作失败');
      }
    },
    [token, load, flash],
  );

  const sorted = [...skills].sort((a, b) => a.id - b.id);

  return (
    <section className="model-panel skill-panel">
      <header className="model-panel-header">
        <div className="model-panel-title">
          <span className="model-panel-icon"><Sparkles size={20} /></span>
          <div>
            <h2>Skill 管理</h2>
            <p>可用技能列表：导入文件夹即可用；问答时由模型判断是否需要加载对应技能。</p>
          </div>
        </div>
        <div className="model-panel-actions">
          {health ? (
            <span className="model-summary">
              哨兵{health.sentinel.active ? '熔断中' : health.sentinel.available ? '正常' : '不可用'} ·
              fail-open {Object.values(health.fail_open_counts_last_hour).reduce((a, b) => a + b, 0)} 次/1h
            </span>
          ) : null}
          <button type="button" className="skill-danger-button" onClick={() => setEmergencyConfirming((v) => !v)}>
            <ShieldAlert size={15} />
            {health?.sentinel.active ? '熔断中' : '紧急熔断'}
          </button>
          <button type="button" className="model-refresh-button" onClick={() => setImportOpen((v) => !v)}>
            <FolderDown size={15} /> 导入 Skill
          </button>
        </div>
      </header>

      {emergencyConfirming ? (
        <div className="skill-emergency-bar">
          <span>紧急熔断将秒级屏蔽全部 skill（Redis 哨兵键，TTL 1h 自动过期）。</span>
          {health?.sentinel.active ? (
            <>
              <button type="button" className="skill-danger-button" onClick={() => void doEmergency(true)}>
                确认解除（无观察期）
              </button>
              <button type="button" className="model-refresh-button" onClick={() => setEmergencyConfirming(false)}>
                取消
              </button>
            </>
          ) : (
            <>
              <button type="button" className="skill-danger-button" onClick={() => void doEmergency(false)}>
                确认开启
              </button>
              <button type="button" className="model-refresh-button" onClick={() => setEmergencyConfirming(false)}>
                取消
              </button>
            </>
          )}
        </div>
      ) : null}

      {importOpen ? (
        <div className="skill-import-bar">
          <div className="skill-import-picker">
            <label className="skill-import-picker-button">
              <FolderDown size={15} />
              选择本地文件夹
              {/* webkitdirectory：浏览器文件夹选择器（React 未收录该属性，用展开透传） */}
              <input
                type="file"
                multiple
                {...({ webkitdirectory: '', directory: '' } as Record<string, string>)}
                onChange={(e) => setPickedFiles(Array.from(e.target.files ?? []))}
                disabled={importing}
              />
            </label>
            <span className="skill-import-picked">
              {pickedFiles.length > 0
                ? `已选「${(pickedFiles[0] as File & { webkitRelativePath?: string }).webkitRelativePath?.split('/')[0] || pickedFiles[0].name}」——${pickedFiles.length} 个文件`
                : '未选择文件夹（须含 SKILL.md，name 与文件夹名一致）'}
            </span>
          </div>
          <button type="button" className="skill-primary-button" disabled={importing || pickedFiles.length === 0} onClick={() => void doImport()}>
            {importing ? '校验与审计中...' : '导入（spec 校验 + 安全审计）'}
          </button>
          {importErrors.length > 0 ? (
            <div className="model-toast error">
              <TriangleAlert size={15} />
              <div>
                {importErrors.map((e, i) => (
                  <div key={i}>{e}</div>
                ))}
              </div>
            </div>
          ) : null}
          {importWarnings.length > 0 ? (
            <div className="model-toast warn">
              <TriangleAlert size={15} />
              <div>
                {importWarnings.map((w, i) => (
                  <div key={i}>{w}</div>
                ))}
              </div>
            </div>
          ) : null}
          {importAudit ? <AuditReportBlock audit={importAudit} /> : null}
        </div>
      ) : null}

      {success ? <div className="model-toast success">{success}</div> : null}
      {error ? <div className="model-toast error"><TriangleAlert size={15} />{error}</div> : null}

      <div className="admin-table-wrap model-table-wrap">
        <table className="admin-table model-table">
          <thead>
            <tr>
              <th>Skill</th>
              <th>版本</th>
              <th>更新时间</th>
              <th>操作</th>
            </tr>
          </thead>
          <tbody>
            {loading && skills.length === 0 ? (
              <tr><td colSpan={4} className="model-empty-cell">正在加载...</td></tr>
            ) : null}
            {!loading && sorted.length === 0 && !error ? (
              <tr><td colSpan={4} className="model-empty-cell">暂无可用 skill——点击「导入 Skill」从文件夹导入第一个。</td></tr>
            ) : null}
            {sorted.map((skill) => (
              <tr key={skill.id}>
                <td>
                  <div className="model-name-cell">
                    <div className="model-name-copy">
                      <strong>{skill.metadata.display_name}</strong>
                      <span><code>{skill.skill_key}</code> · {skill.metadata.description.slice(0, 60)}</span>
                    </div>
                  </div>
                </td>
                <td>
                  <span className="skill-version-badge">v{skill.current_version}</span>
                  {skill.has_unpublished ? (
                    <span className="skill-version-badge unpublished" title="存在已保存但未发布的快照">
                      未发布 v{skill.current_version + 1}
                    </span>
                  ) : null}
                </td>
                <td><span className="skill-updated">{skill.updated_at?.slice(0, 16).replace('T', ' ')}</span></td>
                <td className="skill-actions-cell">
                  <button type="button" className="skill-action" onClick={() => void openDetail(skill.id)}>详情</button>
                  {skill.has_unpublished || skill.version_count > 1 ? (
                    <button type="button" className="skill-action" onClick={() => void doRollback(skill)}>回滚</button>
                  ) : null}
                  <button type="button" className="skill-action" onClick={() => void doRescan(skill)}>重扫</button>
                  <button type="button" className="skill-action danger" onClick={() => void doDelete(skill)}>删除</button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {editorOpen && detail ? (
        <div className="skill-detail">
          <div className="skill-detail-header">
            <h3>详情（当前生效 v{detail.current_version}）</h3>
            <button
              type="button"
              className="model-refresh-button"
              onClick={() => { setEditorOpen(false); setDetail(null); }}
            >
              关闭
            </button>
          </div>
          {ruleHits.length > 0 ? (
            <div className="model-toast error">
              <TriangleAlert size={15} />{ruleHits.join('、')}
            </div>
          ) : null}
          <div className="admin-table-wrap">
            <table className="admin-table">
              <thead>
                <tr>
                  <th>版本</th>
                  <th>变更说明</th>
                  <th>instructions 摘要</th>
                  <th>保存时间</th>
                </tr>
              </thead>
              <tbody>
                {detail.versions.map((v) => (
                  <tr key={v.version} className={v.is_current ? 'skill-current-row' : ''}>
                    <td>
                      <span className="skill-version-badge">{v.is_current ? `v${v.version}（在线）` : `v${v.version}`}</span>
                    </td>
                    <td>{v.change_note || '—'}</td>
                    <td><code className="skill-instructions-preview">{v.instructions.slice(0, 80)}</code></td>
                    <td>{v.created_at?.slice(0, 16).replace('T', ' ')}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <h3><FlaskConical size={16} /> dry-run 预览（只渲染，不调 LLM）</h3>
          <div className="skill-dryrun-bar">
            <input
              value={dryRunQuestion}
              onChange={(e) => setDryRunQuestion(e.target.value)}
              placeholder="输入样例问题，如：项目A何时启动？"
            />
            {detail.stage === 'retrieve_route' ? (
              <select value={dryRunSlot} onChange={(e) => setDryRunSlot(e.target.value as '' | SkillSlot)} aria-label="槽位">
                <option value="">选择槽位 slot</option>
                <option value="tool_intent">tool_intent</option>
                <option value="query_rewrite">query_rewrite</option>
              </select>
            ) : null}
            <button type="button" className="skill-primary-button" disabled={dryRunning || !dryRunQuestion.trim()} onClick={() => void doDryRun()}>
              {dryRunning ? '渲染中...' : '运行 dry-run'}
            </button>
          </div>
          {dryRunResult ? (
            <div className="skill-dryrun-result">
              <div className="skill-dryrun-meta">
                <span>注入：{dryRunResult.injected_keys.join('、') || '（无）'}</span>
                <span>命中触发词：{dryRunResult.matched_triggers.join('、') || '（无）'}</span>
                <span>字符：{dryRunResult.bundle_chars}{dryRunResult.char_budget ? ` / ${dryRunResult.char_budget}` : ''}</span>
                <span>估算 token：{dryRunResult.token_estimate}</span>
                {dryRunResult.truncated_at ? (
                  <span className="skill-truncated">截断于 {dryRunResult.truncated_at}</span>
                ) : null}
                {dryRunResult.scanner_hits.length > 0 ? (
                  <span className="skill-truncated">scanner 命中：{dryRunResult.scanner_hits.join('、')}</span>
                ) : null}
                {dryRunResult.note ? <span>{dryRunResult.note}</span> : null}
              </div>
              <div className="skill-dryrun-panels">
                <div>
                  <h4>不带 skill</h4>
                  <pre>{dryRunResult.without_skill}</pre>
                </div>
                <div>
                  <h4>带 skill</h4>
                  <pre>{dryRunResult.with_skill}</pre>
                </div>
              </div>
            </div>
          ) : null}
        </div>
      ) : null}
    </section>
  );
}

export default SkillManagementPanel;
