import { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertCircle, CheckCircle2, ChevronDown, FileText, FileUp, FolderOpen, FolderUp,
  Loader2, RefreshCw, Upload, X, XCircle,
} from 'lucide-react';
import { fetchOcrEngines, uploadDocuments, type KnowledgeDocument, type OcrEngine } from '../api';

type UploadMode = 'file' | 'folder';

type UploadProgress = {
  completedFiles: number;
  currentFile: string;
  loadedBytes: number;
  percent: number;
  totalBytes: number;
};

type FileUploadModalProps = {
  token: string;
  kbId: string;
  parentId?: string;
  parentName?: string;
  open: boolean;
  onClose: () => void;
  onUploaded: (created: KnowledgeDocument[]) => void;
};

const SUPPORTED_EXTENSIONS = ['.txt', '.pdf', '.jpg', '.jpeg', '.png', '.md', '.docx', '.pptx', '.xlsx', '.zip'];
const ACCEPT_TYPES = SUPPORTED_EXTENSIONS.join(',');
const UPLOAD_BATCH_SIZE = 10;

function formatBytes(value: number): string {
  if (value < 1024) return `${value} B`;
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KB`;
  return `${(value / 1024 / 1024).toFixed(1)} MB`;
}

function isSupportedFile(name: string): boolean {
  const dot = name.lastIndexOf('.');
  if (dot === -1) return false;
  const ext = name.slice(dot).toLowerCase();
  return SUPPORTED_EXTENSIONS.includes(ext);
}

function statusInfo(engine: OcrEngine | undefined, healthLoading: boolean): { tone: string; label: string } {
  if (engine?.available) return { tone: 'ok', label: '可用' };
  if (healthLoading && !engine) return { tone: 'checking', label: '检测中' };
  if (!engine) return { tone: 'unknown', label: '未检测' };
  return { tone: 'bad', label: '不可用' };
}

export default function FileUploadModal({
  token, kbId, parentId, parentName, open, onClose, onUploaded,
}: FileUploadModalProps) {
  const [mode, setMode] = useState<UploadMode>('file');
  const [files, setFiles] = useState<File[]>([]);
  const [ocrEngine, setOcrEngine] = useState('');
  const [engines, setEngines] = useState<OcrEngine[]>([]);
  const [enginesLoading, setEnginesLoading] = useState(false);
  const [healthLoading, setHealthLoading] = useState(false);
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [dragActive, setDragActive] = useState(false);
  const [error, setError] = useState('');
  const [progress, setProgress] = useState<UploadProgress | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const folderInputRef = useRef<HTMLInputElement>(null);
  const abortRef = useRef<AbortController | null>(null);
  const completedBytesRef = useRef(0);

  const loadEngines = useCallback(async () => {
    setEnginesLoading(true);
    setError('');
    try {
      const list = await fetchOcrEngines(token);
      setEngines(list);
      setOcrEngine((current) => {
        if (current && list.some((engine) => engine.engine_id === current && engine.available)) return current;
        return '';
      });
    } catch (err) {
      setEngines([]);
      setOcrEngine('');
      setError(err instanceof Error ? err.message : 'OCR 引擎健康检查失败');
    } finally {
      setEnginesLoading(false);
    }
  }, [token]);

  useEffect(() => {

    void loadEngines();
  }, [loadEngines]);

  const handleDropdownOpen = () => {
    if (!dropdownOpen) {
      setHealthLoading(true);
      void fetchOcrEngines(token)
        .then((list) => {
          setEngines(list);
          setOcrEngine((current) => {
            if (current && list.some((engine) => engine.engine_id === current && engine.available)) return current;
            return '';
          });
        })
        .catch(() => {

        })
        .finally(() => setHealthLoading(false));
    }
    setDropdownOpen((value) => !value);
  };

  const resetAndClose = () => {
    if (uploading) return;
    setDropdownOpen(false);
    setProgress(null);
    onClose();
  };

  const handleModeChange = (next: UploadMode) => {
    if (next === mode) return;
    setMode(next);
    setFiles([]);
    setError('');
  };

  const addFiles = (list: FileList | File[]) => {
    const incoming = Array.from(list);
    if (incoming.length === 0) return;
    setFiles((current) => {
      const seen = new Set(current.map((file) => `${file.name}:${file.size}`));
      const merged = [...current];
      incoming.forEach((file) => {
        const key = `${file.name}:${file.size}`;
        if (!seen.has(key)) {
          seen.add(key);
          merged.push(file);
        }
      });
      return merged;
    });
    setError('');
  };

  const removeFile = (index: number) => {
    setFiles((current) => current.filter((_, i) => i !== index));
  };

  const handleDrop = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragActive(false);
    if (uploading) return;
    addFiles(event.dataTransfer.files);
  };

  const canSubmit = !!ocrEngine && files.length > 0 && !uploading && !enginesLoading;

  const handleUpload = async () => {
    if (!canSubmit) return;
    const controller = new AbortController();
    abortRef.current = controller;
    completedBytesRef.current = 0;
    setUploading(true);
    setError('');
    const totalBytes = files.reduce((sum, file) => sum + file.size, 0);
    const created: KnowledgeDocument[] = [];
    let networkFailures = 0;
    try {
      for (let start = 0; start < files.length; start += UPLOAD_BATCH_SIZE) {
        const batch = files.slice(start, start + UPLOAD_BATCH_SIZE);
        const batchBytes = batch.reduce((sum, file) => sum + file.size, 0);
        const batchLabel = batch.length > 1 ? `${batch[0].name} 等 ${batch.length} 个文件` : batch[0].name;
        if (controller.signal.aborted) throw new DOMException('上传已取消', 'AbortError');
        setProgress({
          completedFiles: start,
          currentFile: batchLabel,
          loadedBytes: completedBytesRef.current,
          percent: totalBytes ? Math.round((completedBytesRef.current / totalBytes) * 100) : 0,
          totalBytes,
        });
        try {
          const uploaded = await uploadDocuments(token, kbId, batch, ocrEngine, {
            signal: controller.signal,
            onProgress: (event) => {
              const loadedBytes = Math.min(
                completedBytesRef.current + Math.min(event.loaded, batchBytes),
                totalBytes,
              );
              setProgress({
                completedFiles: start,
                currentFile: batchLabel,
                loadedBytes,
                percent: totalBytes ? Math.round((loadedBytes / totalBytes) * 100) : 0,
                totalBytes,
              });
            },
          }, parentId);
          created.push(...uploaded);
        } catch (err) {
          if (err instanceof DOMException && err.name === 'AbortError') throw err;
          networkFailures += batch.length;
          setError(err instanceof Error ? err.message : `批次 ${batchLabel} 上传失败`);
        } finally {
          completedBytesRef.current = Math.min(completedBytesRef.current + batchBytes, totalBytes);
          setProgress({
            completedFiles: Math.min(start + batch.length, files.length),
            currentFile: batchLabel,
            loadedBytes: completedBytesRef.current,
            percent: totalBytes ? Math.round((completedBytesRef.current / totalBytes) * 100) : 100,
            totalBytes,
          });
        }
      }

      if (created.length > 0) onUploaded(created);
      if (networkFailures > 0 || created.length === 0) {
        setError((current) => (networkFailures > 0
          ? `已完成 ${created.length}/${files.length} 个文件，${networkFailures} 个失败。${current}`
          : '没有文件上传成功，请检查后重试'));
        return;
      }
      setDropdownOpen(false);
      setProgress(null);
      onClose();
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        if (created.length > 0) onUploaded(created);
        setError(`上传已取消，已成功 ${created.length}/${files.length} 个文件`);
      } else {
        setError(err instanceof Error ? err.message : '上传失败');
      }
    } finally {
      abortRef.current = null;
      setUploading(false);
    }
  };

  const cancelUpload = () => {
    abortRef.current?.abort();
  };

  const selectedEngine = engines.find((engine) => engine.engine_id === ocrEngine);
  const selectedStatus = statusInfo(selectedEngine, healthLoading);
  const availableEngines = engines.filter((engine) => engine.available);
  const unavailableEngines = engines.filter((engine) => !engine.available);

  if (!open) return null;

  return (
    <div className="kb-modal-backdrop" onMouseDown={(event) => {
      if (event.target === event.currentTarget) resetAndClose();
    }}>
      <div className="kb-modal kb-upload-modal" role="dialog" aria-modal="true" aria-label="上传文献">
        <div className="kb-modal-header">
          <div>
            <span className="kb-modal-eyebrow">文档管理</span>
            <h3>上传文献</h3>
            <p className="kb-upload-target">上传到：{parentName || '全部文献'}</p>
          </div>
          <button
            className="kb-modal-close"
            type="button"
            aria-label="关闭"
            disabled={uploading}
            onClick={resetAndClose}
          >
            <X size={18} />
          </button>
        </div>

        <div className="kb-modal-body">
          {/* 1. 上传方式切换：仅保留「上传文件」与「上传文件夹」 */}
          <div className="upload-mode-switch" role="tablist" aria-label="上传方式">
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'file'}
              className={mode === 'file' ? 'upload-mode-item active' : 'upload-mode-item'}
              onClick={() => handleModeChange('file')}
            >
              <FileUp size={16} />
              <span>上传文件</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'folder'}
              className={mode === 'folder' ? 'upload-mode-item active' : 'upload-mode-item'}
              onClick={() => handleModeChange('folder')}
            >
              <FolderUp size={16} />
              <span>上传文件夹</span>
            </button>
          </div>

          {/* 2. OCR 引擎选择：选择时进行模型健康检查 */}
          <div className="kb-field">
            <span>
              OCR 引擎（仅应用于 PDF/图片文件）
              <em className="required-mark">*</em>
            </span>
            <div className="ocr-selector">
              <button
                type="button"
                className="ocr-selector-trigger"
                aria-expanded={dropdownOpen}
                disabled={enginesLoading}
                onClick={handleDropdownOpen}
              >
                <span className="ocr-selector-trigger-text">
                  {enginesLoading ? '正在检测 OCR 模型...' : (
                    selectedEngine ? (
                      <>
                        <span className={`ocr-status-dot ${selectedStatus.tone}`} />
                        {selectedEngine.display_name}
                        <span className={`ocr-status-text ${selectedStatus.tone}`}>{selectedStatus.label}</span>
                      </>
                    ) : (
                      '请选择 OCR 引擎'
                    )
                  )}
                </span>
                {healthLoading ? <Loader2 size={14} className="spin" /> : <ChevronDown size={14} />}
              </button>

              {dropdownOpen ? (
                <>
                  <div className="ocr-dropdown-overlay" onClick={() => setDropdownOpen(false)} aria-hidden="true" />
                  <div className="ocr-selector-dropdown" role="listbox" aria-label="OCR 引擎列表">
                    <div className="ocr-selector-header">
                      <span>OCR 引擎（自动检测健康状态）</span>
                      <button
                        type="button"
                        className="ocr-refresh-btn"
                        onClick={() => void loadEngines()}
                        disabled={healthLoading || enginesLoading}
                      >
                        <RefreshCw size={12} className={healthLoading ? 'spin' : ''} /> 刷新检测
                      </button>
                    </div>
                    <div className="ocr-selector-options">
                      {enginesLoading ? (
                        <div className="ocr-selector-empty">正在检测 OCR 模型健康状态...</div>
                      ) : engines.length === 0 ? (
                        <div className="ocr-selector-empty">暂无可用 OCR 引擎</div>
                      ) : (
                        <>
                          {availableEngines.map((engine) => (
                            <button
                              key={engine.engine_id}
                              type="button"
                              role="option"
                              aria-selected={ocrEngine === engine.engine_id}
                              className={ocrEngine === engine.engine_id ? 'ocr-selector-option selected' : 'ocr-selector-option'}
                              onClick={() => {
                                setOcrEngine(engine.engine_id);
                                setDropdownOpen(false);
                              }}
                            >
                              <span className="ocr-option-status ok">
                                <CheckCircle2 size={13} /> 可用
                              </span>
                              <span className="ocr-option-main">
                                <span className="ocr-option-name">{engine.display_name}</span>
                                {engine.description ? (
                                  <span className="ocr-option-desc">{engine.description}</span>
                                ) : null}
                              </span>
                            </button>
                          ))}
                          {unavailableEngines.length > 0 ? (
                            <div className="ocr-unavailable-group">
                              <div className="ocr-unavailable-title">
                                不可用（{unavailableEngines.length}）
                              </div>
                              {unavailableEngines.map((engine) => (
                                <button
                                  key={engine.engine_id}
                                  type="button"
                                  role="option"
                                  aria-disabled="true"
                                  className="ocr-selector-option unavailable"
                                  disabled
                                >
                                  <span className="ocr-option-status bad">
                                    <XCircle size={13} /> 不可用
                                  </span>
                                  <span className="ocr-option-main">
                                    <span className="ocr-option-name">{engine.display_name}</span>
                                    <span className="ocr-option-error">{engine.error || '健康检测未通过'}</span>
                                  </span>
                                </button>
                              ))}
                            </div>
                          ) : null}
                        </>
                      )}
                    </div>
                  </div>
                </>
              ) : null}

              <p className="kb-field-hint">
                {ocrEngine
                  ? `已选择「${selectedEngine?.display_name || ocrEngine}」，将用于本次上传文件的 OCR 解析。`
                  : '未选择 OCR 引擎前不允许上传文件。'}
              </p>
            </div>
          </div>

          {/* 3. 上传区域 */}
          <div className="kb-field">
            <span>{mode === 'file' ? '选择文件' : '选择文件夹'}</span>
            <div
              className={dragActive ? 'upload-dropzone active' : 'upload-dropzone'}
              onDragOver={(event) => {
                event.preventDefault();
                if (!uploading) setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={handleDrop}
            >
              <button
                type="button"
                className="upload-pick-button"
                disabled={uploading}
                onClick={() => {
                  if (mode === 'file') fileInputRef.current?.click();
                  else folderInputRef.current?.click();
                }}
              >
                {mode === 'file' ? <FileUp size={18} /> : <FolderOpen size={18} />}
                {mode === 'file' ? '点击选择文件，或拖拽文件到此处' : '点击选择文件夹'}
              </button>
              <p className="upload-dropzone-hint">
                支持类型: {SUPPORTED_EXTENSIONS.join(', ')}
              </p>
              <input
                ref={fileInputRef}
                type="file"
                multiple
                accept={ACCEPT_TYPES}
                hidden
                onChange={(event) => {
                  if (event.target.files) addFiles(event.target.files);
                  event.target.value = '';
                }}
              />
              <input
                ref={folderInputRef}
                type="file"
                multiple
                accept={ACCEPT_TYPES}
                hidden
                {...({ webkitdirectory: '', directory: '' } as Record<string, string>)}
                onChange={(event) => {
                  if (event.target.files) addFiles(event.target.files);
                  event.target.value = '';
                }}
              />
            </div>

            {files.length > 0 ? (
              <div className="upload-file-list">
                <div className="upload-file-list-header">
                  <span>已选择 {files.length} 个文件</span>
                </div>
                {files.map((file, index) => (
                  <div key={`${file.name}:${file.size}`} className="upload-file-item">
                    {mode === 'folder' || file.webkitRelativePath ? <FolderOpen size={15} className="upload-file-icon folder" /> : <FileText size={15} className="upload-file-icon" />}
                    <span className="upload-file-name" title={mode === 'folder' && file.webkitRelativePath ? file.webkitRelativePath : file.name}>
                      {mode === 'folder' && file.webkitRelativePath ? file.webkitRelativePath : file.name}
                    </span>
                    <span className="upload-file-size">{formatBytes(file.size)}</span>
                    {!isSupportedFile(file.name) ? (
                      <span className="upload-file-warn" title="该文件类型不在支持列表中，可能无法正常解析">
                        <AlertCircle size={13} />
                      </span>
                    ) : null}
                    <button type="button" className="upload-file-remove" aria-label={`移除 ${file.name}`} disabled={uploading} onClick={() => removeFile(index)}>
                      <X size={14} />
                    </button>
                  </div>
                ))}
              </div>
            ) : null}
          </div>

          {progress ? (
            <div className="upload-progress" aria-live="polite">
              <div className="upload-progress-header">
                <span className="upload-progress-file" title={progress.currentFile}>
                  {progress.currentFile}
                </span>
                <span>
                  {progress.completedFiles}/{files.length} 个文件 · {formatBytes(progress.loadedBytes)} / {formatBytes(progress.totalBytes)}
                </span>
              </div>
              <div className="upload-progress-track" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={progress.percent}>
                <div className="upload-progress-bar" style={{ width: `${progress.percent}%` }} />
              </div>
              <span className="upload-progress-percent">{progress.percent}%</span>
            </div>
          ) : null}

          {error ? <div className="kb-modal-error">{error}</div> : null}
        </div>

        <div className="kb-modal-footer">
          <button
            className={uploading ? 'kb-secondary-button upload-cancel-button' : 'kb-secondary-button'}
            type="button"
            disabled={!uploading}
            onClick={uploading ? cancelUpload : resetAndClose}
          >
            {uploading ? <XCircle size={14} /> : null}
            {uploading ? '取消上传' : '取消'}
          </button>
          <button
            className="kb-primary-button"
            type="button"
            disabled={!canSubmit}
            onClick={() => void handleUpload()}
          >
            {uploading ? <Loader2 size={14} className="spin" /> : <Upload size={14} />}
            {uploading ? '上传中...' : '开始上传'}
          </button>
        </div>
      </div>
    </div>
  );
}
