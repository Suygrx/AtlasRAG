import { Fragment, lazy, memo, Suspense, useCallback, useEffect, useMemo, useRef, useState, type ComponentPropsWithoutRef, type FormEvent } from 'react';
import type { PDFDocumentLoadingTask, PDFDocumentProxy } from 'pdfjs-dist';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import rehypeRaw from 'rehype-raw';
import rehypeSanitize from 'rehype-sanitize';
import {
  BarChart3, Check, CheckCircle, ChevronLeft, ChevronRight, Database, Download, FileText, Folder, FolderOpen,
  FolderPlus, GitBranch, Layers, ListChecks, MoreHorizontal, Pencil, Play, Plus, RefreshCw, Rows3,
  Cpu, Import, Loader2, Search, Trash2, Upload, X, XCircle, ZoomIn, ZoomOut,
} from 'lucide-react';
import {
  batchDeleteDocuments, buildDocumentIndex, clearDocumentTaskQueue, createDocumentFolder, createEvaluationDataset,
  createEvaluationRun, deleteDocument, deleteDocumentFolder, renameDocumentFolder,
  dispatchPendingIndex, dispatchPendingParse, downloadEvaluationRun, extractKnowledgeGraph,
  fetchDocumentContent, fetchDocumentFile, fetchDocumentPreview,
  fetchDocumentPreviewAsset, fetchDocumentPreviewUrl, fetchDocumentMarkdown, updateDocumentMarkdown,
  fetchDocuments, fetchEvaluationDatasets, fetchEvaluationRunResult, fetchEvaluationRuns,
  fetchBuildableDocuments, fetchGraphFailedChunks, fetchGraphStats,
  fetchGraphSubgraph, fetchGraphTripleDetail, fetchKnowledgeBase,
  fetchGraphBuildStatus, fetchGraphOverview, fetchGraphComponent, deleteGraphIsolatedEntities,
  fetchAdminGraphSuggest, fetchGraphFull,
  fetchOcrEngines, updateDocumentOcrEngine, updateFolderOcrEngine,
  fetchSampleQuestions, generateEvaluationDataset, generateSampleQuestions, importEvaluationDataset,
  approveMetadataReview, fetchMetadataReviewQueue, parseDocument, queueGraphVectorIndex,
  reconcileKnowledgeGraph, resetKnowledgeGraph, reviewDocument,
  fetchCommonKbImportable, importCommonKbFiles, removeCommonKbImport,
  testKnowledgeSearch, type ChunkParserConfig, type DocumentChunkItem, type DocumentListResponse, type DocumentPreviewUrlResponse, type EvaluationDataset,
  type BuildableDocument, type CommonKbImportableFile, type EvaluationRun, type GraphStats, type GraphSubgraph,
  type GraphOverview, type GraphSuggestItem, type GraphFullNode, type GraphFullEdge,
  type KnowledgeDocument,
  type OcrEngine,
  type MetadataReviewItem,
  type IndexParams,
  type SearchFusionStrategy, type SearchMode, type SearchResponse,
} from '../api';
import FileUploadModal from '../components/FileUploadModal';
import IndexParamsConfig from '../components/IndexParamsConfig';


import type { CosmosGraphCanvasHandle } from '../components/CosmosGraphCanvas';
import { getMaxRenderNodes, isDesktopGraphDevice, type GraphDataInput } from '../components/graphVisual';
import { zhEntityType } from '../graphType';
import GraphDetailPanel, { type GraphDetailItem } from '../components/GraphDetailPanel';
import GraphSearchBox from '../components/GraphSearchBox';

const CosmosGraphCanvas = lazy(() => import('../components/CosmosGraphCanvas'));

type ModuleProps = { token: string; kbId: string };

type DocumentStage = 'folder' | 'not_uploaded' | 'uploading' | 'uploaded' | 'not_parsed'
  | 'queued' | 'parsing' | 'parsed' | 'not_indexed' | 'indexing' | 'indexed'
  | 'upload_failed' | 'parse_failed' | 'index_failed';

type FolderDialogState = {
  mode: 'create' | 'rename';
  target: KnowledgeDocument | null;
  name: string;
};

type PreviewFileKind = 'pdf' | 'image' | 'text' | 'docx' | 'unsupported';

type PreviewOriginalState =


  | { kind: 'pdf'; blob?: Blob; url?: string }
  | { kind: 'image'; url: string }
  | { kind: 'text'; text: string; truncated: boolean; totalBytes: number }
  | { kind: 'docx'; html: string }
  | { kind: 'unsupported'; extension: string }
  | { kind: 'error'; message: string };

type PreviewMarkdownImageProps = ComponentPropsWithoutRef<'img'> & {
  token: string;
  documentId: string;
};

type PdfJsModule = typeof import('pdfjs-dist');

const documentStageLabels: Record<DocumentStage, string> = {
  folder: '文件夹',
  not_uploaded: '未上传',
  uploading: '上传中',
  uploaded: '已上传',
  not_parsed: '未解析',
  queued: '排队中',
  parsing: '解析中',
  parsed: '已解析',
  not_indexed: '未入库',
  indexing: '入库中',
  indexed: '已入库',
  upload_failed: '上传失败',
  parse_failed: '解析失败',
  index_failed: '入库失败',
};

const l3FieldLabels: Record<string, string> = {
  authority_level: '权威级别',
  permission_level: '访问权限',
  copyright: '版权',
};

type L3Option = {
  value: string;
  label: string;
  description: string;
};

const authorityLevelOptions: L3Option[] = [
  { value: 'official', label: '官方权威', description: '专业机构、藏品主管部门正式发布' },
  { value: 'academic', label: '学术可靠', description: '同行评议论文、学术专著等研究成果' },
  { value: 'secondary', label: '转引汇编', description: '综述、数据库、教材等二手整理资料' },
  { value: 'unofficial', label: '待核验', description: '新闻、自媒体或来源暂无法确认的资料' },
];

const permissionLevelOptions: L3Option[] = [
  { value: 'public', label: '公开可用', description: '游客及全部登录角色可见' },
  { value: 'internal', label: '平台内部', description: '讲解员、研究人员、管理员可见' },
  { value: 'research_only', label: '研究受限', description: '仅研究人员和管理员可见' },
  { value: 'admin_only', label: '管理受限', description: '仅管理员可见，用于未公开敏感资料' },
];

const copyrightPresets = [
  '公开资料，来源和公开授权已确认，可检索与展示',
  '内部资料，仅限平台内部检索和引用，不得对外展示',
  '研究资料，仅限授权研究人员使用，禁止转载和传播',
  '版权未核实，暂限内部测试检索，禁止公开传播',
];

const documentStageTones: Record<DocumentStage, string> = {
  folder: 'idle',
  not_uploaded: 'idle',
  uploading: 'running',
  uploaded: 'idle',
  not_parsed: 'running',
  queued: 'queued',
  parsing: 'running',
  parsed: 'ok',
  not_indexed: 'idle',
  indexing: 'running',
  indexed: 'ok',
  upload_failed: 'failed',
  parse_failed: 'failed',
  index_failed: 'failed',
};

function documentStage(document: KnowledgeDocument, justUploaded: boolean): DocumentStage {
  if (document.is_folder) return 'folder';
  if (document.status === 'error_uploading') return 'upload_failed';
  if (document.parse_status === 'failed' || document.status === 'error_parsing') return 'parse_failed';
  if (document.status === 'error_indexing') return 'index_failed';
  if (!document.path && !document.minio_url) return 'not_uploaded';
  if (document.parse_status === 'queued' || document.status === 'queued') return 'queued';
  if (document.status === 'indexing') return 'indexing';
  if (document.parse_status === 'indexed' || ['indexed', 'done'].includes(document.status)) return 'indexed';
  if (document.parse_status === 'parsing' || document.status === 'parsing') return 'parsing';
  if (document.parse_status === 'parsed' || document.status === 'parsed') {

    return document.review_status === 'approved' ? 'not_indexed' : 'parsed';
  }
  if (document.status === 'manual_review') return 'not_indexed';
  return justUploaded ? 'uploaded' : 'not_parsed';
}

function statusClass(value: string): string {
  if (['ok', 'approved', 'success', 'completed', 'indexed', 'available'].includes(value)) return 'ok';
  if (['queued'].includes(value)) return 'queued';
  if (['pending', 'running', 'parsing', 'processing', 'retrying'].includes(value)) return 'running';
  if (['failed', 'rejected', 'error'].includes(value)) return 'failed';
  return 'idle';
}

function StatusPill({ value, label }: { value: string; label?: string }) {
  return <span className={`kb-status-pill ${statusClass(value)}`}>{label || value}</span>;
}

function Notice({ error, success, info }: { error?: string; success?: string; info?: string }) {
  if (!error && !success && !info) return null;
  const tone = error ? '' : info ? 'info' : 'success';
  return <div className={`admin-notice${tone ? ` ${tone}` : ''}`}>{error || info || success}</div>;
}

function EmptyState({ title, hint }: { title: string; hint?: string }) {
  return (
    <div className="kb-workspace-empty">
      <span>{title}</span>
      {hint ? <p className="kb-workspace-hint">{hint}</p> : null}
    </div>
  );
}

function formatDateTime(value?: string | null): string {
  if (!value) return '-';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return '-';
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

function formatBytes(value?: number | null): string {
  if (!value) return '-';
  if (value < 1024) return `${value} B`;
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KB`;
  return `${(value / 1024 / 1024).toFixed(1)} MB`;
}

function previewContentType(filename: string): string {
  const extension = filename.toLowerCase().split('.').pop() || '';
  if (extension === 'pdf') return 'application/pdf';
  if (extension === 'png') return 'image/png';
  if (['jpg', 'jpeg'].includes(extension)) return 'image/jpeg';
  if (extension === 'webp') return 'image/webp';
  if (extension === 'gif') return 'image/gif';
  if (extension === 'bmp') return 'image/bmp';
  return 'application/octet-stream';
}

function typedPreviewBlob(blob: Blob, filename: string): Blob {
  if (blob.type && blob.type !== 'application/octet-stream') return blob;
  return new Blob([blob], { type: previewContentType(filename) });
}

let pdfJsModulePromise: Promise<PdfJsModule> | null = null;

async function loadPdfJs(): Promise<PdfJsModule> {
  pdfJsModulePromise ??= (async () => {
    const [pdfjs, workerUrl] = await Promise.all([
      import('pdfjs-dist'),
      import('pdfjs-dist/build/pdf.worker.min.mjs?url'),
    ]);

    const workerAsset = new URL(workerUrl.default, window.location.href);
    workerAsset.searchParams.set('pdfjs-version', pdfjs.version);
    pdfjs.GlobalWorkerOptions.workerSrc = workerAsset.toString();
    return pdfjs;
  })();
  return pdfJsModulePromise;
}

function pdfjsResourceUrl(directory: 'cmaps' | 'standard_fonts' | 'wasm' | 'iccs'): string {
  const base = import.meta.env.BASE_URL.endsWith('/') ? import.meta.env.BASE_URL : `${import.meta.env.BASE_URL}/`;
  return `${base}pdfjs/${directory}/`;
}

function previewFileKind(filename: string): PreviewFileKind {
  const extension = filename.toLowerCase().split('.').pop() || '';
  if (extension === 'pdf') return 'pdf';
  if (extension === 'docx') return 'docx';
  if (['png', 'jpg', 'jpeg', 'webp', 'gif', 'bmp'].includes(extension)) return 'image';
  if (['txt', 'md', 'markdown', 'csv', 'tsv', 'json', 'xml', 'log', 'yml', 'yaml', 'html', 'htm'].includes(extension)) return 'text';
  return 'unsupported';
}

function previewFileName(filename: string): string {
  try {
    return decodeURIComponent(filename);
  } catch {
    return filename;
  }
}

function docxPreviewHtml(bodyHtml: string): string {
  return `<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
body { margin: 0; padding: 24px 28px; color: #111827; background: #fff; font-family: "Microsoft YaHei", "PingFang SC", Arial, sans-serif; font-size: 14px; line-height: 1.8; overflow-wrap: anywhere; }
h1, h2, h3, h4 { line-height: 1.45; }
img { max-width: 100%; height: auto; }
table { width: 100%; border-collapse: collapse; }
td, th { border: 1px solid #d1d5db; padding: 6px 8px; }
</style>
</head>
<body>${bodyHtml}</body>
</html>`;
}


type PreviewTab = 'markdown' | 'original' | 'chunks';

const PREVIEW_CHUNKS_PAGE_SIZE = 20;

const PREVIEW_MARKDOWN_RENDER_LIMIT = 60_000;

const PREVIEW_ORIGINAL_TEXT_BYTE_LIMIT = 240 * 1024;

const PREVIEW_DOCX_AUTO_PREVIEW_LIMIT = 30 * 1024 * 1024;


const PREVIEW_ORIGINAL_AUTO_MAX_BYTES = 60 * 1024 * 1024;



function previewInitialTab(document: KnowledgeDocument): PreviewTab {
  const kind = previewFileKind(document.filename);
  const hasOriginal = !!(document.path || document.minio_url || document.file_size);
  const fileSize = typeof document.file_size === 'number' ? document.file_size : 0;
  if (!hasOriginal) return 'markdown';
  if (kind === 'unsupported') return 'markdown';

  if (kind === 'docx' && fileSize > PREVIEW_DOCX_AUTO_PREVIEW_LIMIT) return 'markdown';
  if (fileSize > PREVIEW_ORIGINAL_AUTO_MAX_BYTES) return 'markdown';
  return 'original';
}

async function buildOriginalPreview(blob: Blob, filename: string): Promise<PreviewOriginalState> {
  const kind = previewFileKind(filename);
  if (kind === 'pdf') {


    return { kind, blob };
  }

  if (kind === 'image') {
    return { kind, url: URL.createObjectURL(typedPreviewBlob(blob, filename)) };
  }

  if (kind === 'text') {
    try {

      const text = await blob.slice(0, PREVIEW_ORIGINAL_TEXT_BYTE_LIMIT).text();
      return {
        kind,
        text,
        truncated: blob.size > PREVIEW_ORIGINAL_TEXT_BYTE_LIMIT,
        totalBytes: blob.size,
      };
    } catch (error) {
      return { kind: 'error', message: errorMessage(error, '原文档解码失败') };
    }
  }

  if (kind === 'docx') {
    if (blob.size > PREVIEW_DOCX_AUTO_PREVIEW_LIMIT) {
      return {
        kind: 'error',
        message: `Word 文档较大（${formatBytes(blob.size)}），为避免页面卡顿已停止在线转换，请下载后查看`,
      };
    }
    try {
      const arrayBuffer = await blob.arrayBuffer();
      const mammoth = await import('mammoth');
      const result = await mammoth.convertToHtml({ arrayBuffer });
      return { kind, html: docxPreviewHtml(result.value) };
    } catch (error) {
      return { kind: 'error', message: errorMessage(error, 'Word 文档转换失败') };
    }
  }

  return { kind: 'unsupported', extension: previewFileName(filename).split('.').pop()?.toLowerCase() || '未知' };
}



async function buildOriginalPreviewFromUrl(
  url: string,
  filename: string,
  totalBytes: number | null,
): Promise<PreviewOriginalState | null> {
  const kind = previewFileKind(filename);
  if (kind === 'pdf') {

    return { kind, url };
  }
  if (kind === 'image') {
    return { kind, url };
  }
  if (kind === 'text') {
    try {

      const response = await fetch(url, { headers: { Range: `bytes=0-${PREVIEW_ORIGINAL_TEXT_BYTE_LIMIT - 1}` } });
      if (!response.ok && response.status !== 206) throw new Error(`原文档前缀读取失败 ${response.status}`);
      let blob = await response.blob();
      let truncated: boolean;
      if (response.status === 206) {

        truncated = totalBytes == null ? blob.size >= PREVIEW_ORIGINAL_TEXT_BYTE_LIMIT : totalBytes > blob.size;
      } else {

        truncated = blob.size > PREVIEW_ORIGINAL_TEXT_BYTE_LIMIT;
        blob = blob.slice(0, PREVIEW_ORIGINAL_TEXT_BYTE_LIMIT);
      }
      const text = await blob.text();
      return { kind, text, truncated, totalBytes: totalBytes ?? blob.size };
    } catch (error) {

      console.warn('预签名直连前缀读取失败，回退后端下载', error);
      return null;
    }
  }
  return null;
}

function previewImageAssetPath(source: string, documentId: string): string | null {
  const path = source.split(/[?#]/, 1)[0].replace(/^\/+/, '');
  if (path.startsWith('minio://')) {
    try {
      const objectPath = decodeURIComponent(new URL(source).pathname.replace(/^\/+/, ''));
      const prefix = `parsed/${documentId}/`;
      return objectPath.startsWith(prefix) ? objectPath.slice(prefix.length) : null;
    } catch {
      return null;
    }
  }
  return path || null;
}


const previewAssetCache = new Map<string, { url?: string; promise?: Promise<string> }>();
let previewAssetCacheGeneration = 0;

function clearPreviewAssetCache(): void {
  previewAssetCacheGeneration += 1;
  for (const entry of previewAssetCache.values()) {
    if (entry.url) URL.revokeObjectURL(entry.url);
  }
  previewAssetCache.clear();
}

const previewFileCache = new Map<string, { request: Promise<Blob>; controller: AbortController }>();

function clearPreviewFileCache(): void {
  for (const entry of previewFileCache.values()) entry.controller.abort();
  previewFileCache.clear();
}


const PREVIEW_ASSET_MAX_CONCURRENCY = 3;
let previewAssetActiveCount = 0;
const previewAssetWaitQueue: (() => void)[] = [];

async function withPreviewAssetSlot<T>(task: () => Promise<T>): Promise<T> {
  if (previewAssetActiveCount >= PREVIEW_ASSET_MAX_CONCURRENCY) {
    await new Promise<void>((resolve) => previewAssetWaitQueue.push(resolve));
  }
  previewAssetActiveCount += 1;
  try {
    return await task();
  } finally {
    previewAssetActiveCount -= 1;
    previewAssetWaitQueue.shift()?.();
  }
}

function disposePreviewOriginal(original: PreviewOriginalState | null): void {

  if (original?.kind === 'image' && original.url && original.url.startsWith('blob:')) {
    URL.revokeObjectURL(original.url);
  }
}

function fetchPreviewFile(
  token: string,
  documentId: string,
  onProgress?: (receivedBytes: number, totalBytes: number) => void,
): Promise<Blob> {
  const cached = previewFileCache.get(documentId);
  if (cached) {
    if (onProgress) void cached.request.then((blob) => onProgress(blob.size, blob.size)).catch(() => undefined);
    return cached.request;
  }

  const controller = new AbortController();
  const request = fetchDocumentFile(token, documentId, onProgress, { signal: controller.signal }).catch((err) => {
    const current = previewFileCache.get(documentId);
    if (current?.request === request) previewFileCache.delete(documentId);
    throw err;
  });
  previewFileCache.set(documentId, { request, controller });
  return request;
}

const PreviewMarkdownImage = memo(function PreviewMarkdownImage({ src, alt, token, documentId }: PreviewMarkdownImageProps) {
  const source = typeof src === 'string' ? src : '';
  const isExternalImage = /^(data:|https?:)/i.test(source);
  const assetPath = isExternalImage ? null : previewImageAssetPath(source, documentId);
  const cacheKey = assetPath ? `${documentId}:${assetPath}` : '';
  const cachedUrl = assetPath ? previewAssetCache.get(cacheKey)?.url : undefined;
  const [assetUrl, setAssetUrl] = useState<string>(isExternalImage ? source : (cachedUrl || ''));
  const [error, setError] = useState('');
  const [shouldLoad, setShouldLoad] = useState(false);
  const placeholderRef = useRef<HTMLSpanElement | null>(null);
  const needsVisibility = !isExternalImage && !!assetPath && !!cacheKey && !assetUrl;

  useEffect(() => {
    if (!needsVisibility || typeof IntersectionObserver === 'undefined') return;
    const element = placeholderRef.current;
    if (!element) return;
    const observer = new IntersectionObserver((entries) => {
      if (entries.some((entry) => entry.isIntersecting)) setShouldLoad(true);
    }, { rootMargin: '160px 0px' });
    observer.observe(element);
    return () => observer.disconnect();
  }, [needsVisibility]);

  useEffect(() => {
    if (isExternalImage || !assetPath || !cacheKey) return;

    if (!shouldLoad && typeof IntersectionObserver !== 'undefined') return;

    let active = true;
    const cached = previewAssetCache.get(cacheKey);
    if (cached?.url) {

      return () => { active = false; };
    }
    if (cached?.promise) {

      void cached.promise
        .then((url) => { if (active) setAssetUrl(url); })
        .catch(() => { if (active) setError('解析图片加载失败'); });
      return () => { active = false; };
    }

    const generation = previewAssetCacheGeneration;
    const request = withPreviewAssetSlot(() => fetchDocumentPreviewAsset(token, documentId, assetPath))
      .then((blob) => {
        const objectUrl = URL.createObjectURL(blob);
        if (generation !== previewAssetCacheGeneration) {
          URL.revokeObjectURL(objectUrl);
          return objectUrl;
        }
        previewAssetCache.set(cacheKey, { url: objectUrl });
        if (active) setAssetUrl(objectUrl);
        return objectUrl;
      })
      .catch((err) => {
        previewAssetCache.delete(cacheKey);
        if (active) setError(errorMessage(err, '解析图片加载失败'));
        throw err;
      });
    previewAssetCache.set(cacheKey, { promise: request });
    return () => { active = false; };
  }, [documentId, isExternalImage, source, token, assetPath, cacheKey, shouldLoad]);

  if (!isExternalImage && !assetPath) {
    return <span className="kb-preview-image-message failed">图片路径无法解析</span>;
  }
  if (error) return <span className="kb-preview-image-message failed">{error}</span>;
  if (!assetUrl) {
    return (
      <span ref={placeholderRef} className="kb-preview-image-message">
        {shouldLoad || typeof IntersectionObserver === 'undefined' ? '解析图片加载中...' : '滚动到此处后加载解析图片'}
      </span>
    );
  }
  return <img className="kb-preview-markdown-image" src={assetUrl} alt={alt || '解析图片'} loading="lazy" />;
});

function PdfPreview({ blob, url }: { blob?: Blob; url?: string }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const pageContainerRef = useRef<HTMLDivElement>(null);
  const [pdfDocument, setPdfDocument] = useState<PDFDocumentProxy | null>(null);
  const [pageNumber, setPageNumber] = useState(1);
  const [pageCount, setPageCount] = useState(0);
  const [zoom, setZoom] = useState(1);
  const [error, setError] = useState('');

  useEffect(() => {
    let active = true;
    let loadingTask: PDFDocumentLoadingTask | null = null;
    let loadedDocument: PDFDocumentProxy | null = null;
    let objectUrl: string | null = null;
    void (async () => {
      try {
        const pdfjs = await loadPdfJs();
        let sourceUrl: string;
        if (url) {


          sourceUrl = url;
        } else if (blob) {


          objectUrl = URL.createObjectURL(blob);
          sourceUrl = objectUrl;
        } else {
          return;
        }
        loadingTask = pdfjs.getDocument({
          url: sourceUrl,
          disableAutoFetch: true,
          disableStream: false,
          disableRange: false,
          rangeChunkSize: 1024 * 1024,
          cMapUrl: pdfjsResourceUrl('cmaps'),
          cMapPacked: true,
          standardFontDataUrl: pdfjsResourceUrl('standard_fonts'),
          wasmUrl: pdfjsResourceUrl('wasm'),
          iccUrl: pdfjsResourceUrl('iccs'),
        });
        loadedDocument = await loadingTask.promise;
        if (!active) {
          void loadingTask.destroy();
          return;
        }
        setPdfDocument(loadedDocument);
        setPageCount(loadedDocument.numPages);
        setPageNumber(1);
        setError('');
      } catch (err) {
        if (active) setError(errorMessage(err, 'PDF 文档解析失败'));
      }
    })();

    return () => {
      active = false;
      void loadingTask?.destroy();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [blob, url]);

  useEffect(() => {
    if (!pdfDocument || pageNumber < 1 || pageNumber > pdfDocument.numPages) return;

    let active = true;
    let renderTask: { cancel: () => void; promise: Promise<void> } | null = null;
    void (async () => {
      try {
        const canvas = canvasRef.current;
        const pageContainer = pageContainerRef.current;
        if (!canvas || !pageContainer) return;

        const page = await pdfDocument.getPage(pageNumber);
        const baseViewport = page.getViewport({ scale: 1 });
        const availableWidth = Math.max(240, pageContainer.clientWidth - 32);
        const scale = Math.min(2, Math.max(0.3, availableWidth / baseViewport.width)) * zoom;
        const viewport = page.getViewport({ scale });
        const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
        canvas.width = Math.floor(viewport.width * pixelRatio);
        canvas.height = Math.floor(viewport.height * pixelRatio);
        canvas.style.width = `${Math.floor(viewport.width)}px`;
        canvas.style.height = `${Math.floor(viewport.height)}px`;

        renderTask = page.render({
          canvas,
          transform: [pixelRatio, 0, 0, pixelRatio, 0, 0],
          viewport,
        });
        await renderTask.promise;
        if (active) setError('');
      } catch (err) {
        if (active && !(err instanceof Error && err.name === 'RenderingCancelledException')) {
          setError(errorMessage(err, 'PDF 页面渲染失败'));
        }
      }
    })();

    return () => {
      active = false;
      renderTask?.cancel();
    };
  }, [pdfDocument, pageNumber, zoom]);

  return (
    <div className="kb-pdf-preview">
      <div className="kb-pdf-toolbar">
        <button type="button" aria-label="上一页" disabled={pageNumber <= 1} onClick={() => setPageNumber((value) => value - 1)}>
          <ChevronLeft size={15} />
        </button>
        <span>{pageCount ? `${pageNumber} / ${pageCount}` : '-'}</span>
        <button
          type="button"
          aria-label="下一页"
          disabled={!pageCount || pageNumber >= pageCount}
          onClick={() => setPageNumber((value) => value + 1)}
        >
          <ChevronRight size={15} />
        </button>
        <button type="button" aria-label="缩小" disabled={zoom <= 0.5} onClick={() => setZoom((value) => Math.max(0.5, value - 0.15))}>
          <ZoomOut size={15} />
        </button>
        <button type="button" aria-label="放大" disabled={zoom >= 2} onClick={() => setZoom((value) => Math.min(2, value + 0.15))}>
          <ZoomIn size={15} />
        </button>
      </div>
      <div className="kb-pdf-page" ref={pageContainerRef}>
        {error ? (
          <div className="kb-preview-placeholder">{error}</div>
        ) : pdfDocument ? (
          <canvas ref={canvasRef} aria-label="PDF 原文页面" />
        ) : (
          <div className="kb-preview-placeholder">PDF 原文渲染中...</div>
        )}
      </div>
    </div>
  );
}

function errorMessage(error: unknown, fallback: string): string {
  return error instanceof Error ? error.message : fallback;
}

function indexParamsFromProcessing(params: Record<string, unknown> | null | undefined): IndexParams | null {
  if (!params || typeof params !== 'object') return null;
  const result: IndexParams = {};
  if (
    params.chunk_strategy === 'structured'
    || params.chunk_strategy === 'parent_child'
    || params.chunk_strategy === 'context_retrieval'
    || params.chunk_strategy === 'qa_structure'
  ) {
    result.chunk_strategy = params.chunk_strategy;
  }
  if (params.chunk_strategy === 'qa_structure') {
    return result;
  }

  if (typeof params.chunk_preset_id === 'string' && params.chunk_preset_id && params.chunk_preset_id !== 'parent_child') {
    result.chunk_preset_id = params.chunk_preset_id;
  }
  const parser = params.chunk_parser_config;
  if (parser && typeof parser === 'object' && !Array.isArray(parser)) {
    const record = parser as Record<string, unknown>;
    const config: ChunkParserConfig = {};
    if (typeof record.chunk_token_num === 'number') config.chunk_token_num = record.chunk_token_num;
    if (typeof record.overlapped_percent === 'number') config.overlapped_percent = record.overlapped_percent;
    if (typeof record.delimiter === 'string' && record.delimiter) config.delimiter = record.delimiter;
    if (typeof record.parent_context_max_chars === 'number') config.parent_context_max_chars = record.parent_context_max_chars;
    if (typeof record.parent_context_hard_max_chars === 'number') config.parent_context_hard_max_chars = record.parent_context_hard_max_chars;
    if (typeof record.retrieval_context_max_chars === 'number') config.retrieval_context_max_chars = record.retrieval_context_max_chars;
    if (typeof record.retrieval_context_hard_max_chars === 'number') config.retrieval_context_hard_max_chars = record.retrieval_context_hard_max_chars;
    if (Object.keys(config).length > 0) result.chunk_parser_config = config;
  }
  return Object.keys(result).length > 0 ? result : null;
}

type ChunkStrategy = 'structured' | 'parent_child' | 'context_retrieval' | 'qa_structure';

function chunkStrategyFromKnowledgeBase(params: Record<string, unknown> | null | undefined): ChunkStrategy {
  if (params?.chunk_strategy === 'context_retrieval') {
    return 'context_retrieval';
  }
  if (params?.chunk_strategy === 'qa_structure') {
    return 'qa_structure';
  }
  if (params?.chunk_strategy === 'parent_child' || params?.chunk_preset_id === 'parent_child') {
    return 'parent_child';
  }
  return 'structured';
}

export function DocumentManager({ token, kbId, isSystemKB = false }: ModuleProps & { isSystemKB?: boolean }) {
  const [data, setData] = useState<DocumentListResponse | null>(null);
  const [keyword, setKeyword] = useState('');
  const [page, setPage] = useState(1);
  const [folderTrail, setFolderTrail] = useState<KnowledgeDocument[]>([]);
  const [loading, setLoading] = useState(true);
  const [busyId, setBusyId] = useState('');
  const [uploadModalOpen, setUploadModalOpen] = useState(false);
  const [uploadSession, setUploadSession] = useState(0);
  const [justUploadedIds, setJustUploadedIds] = useState<string[]>([]);
  const [rowMenu, setRowMenu] = useState<{ documentId: string; top: number; right: number } | null>(null);
  const [previewDocument, setPreviewDocument] = useState<KnowledgeDocument | null>(null);
  const [previewOriginal, setPreviewOriginal] = useState<PreviewOriginalState | null>(null);
  const [previewMarkdown, setPreviewMarkdown] = useState('');
  const [previewMarkdownTruncated, setPreviewMarkdownTruncated] = useState(false);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewFileLoading, setPreviewFileLoading] = useState(false);
  const [previewFileProgress, setPreviewFileProgress] = useState<number | null>(null);
  const [previewError, setPreviewError] = useState('');
  const [previewChunks, setPreviewChunks] = useState<DocumentChunkItem[]>([]);
  const [previewChunksLoading, setPreviewChunksLoading] = useState(false);
  const [previewChunksError, setPreviewChunksError] = useState('');
  const [previewChunksTotal, setPreviewChunksTotal] = useState(0);
  const [previewChunksLoadingMore, setPreviewChunksLoadingMore] = useState(false);
  const [previewActiveTab, setPreviewActiveTab] = useState<PreviewTab>('markdown');
  const [previewMarkdownExpanded, setPreviewMarkdownExpanded] = useState(false);
  const [editingMarkdown, setEditingMarkdown] = useState(false);
  const [editContent, setEditContent] = useState('');
  const [editLoading, setEditLoading] = useState(false);
  const [editSaving, setEditSaving] = useState(false);
  const [editError, setEditError] = useState('');
  const [editSuccess, setEditSuccess] = useState('');
  const [error, setError] = useState('');
  const [success, setSuccess] = useState('');
  const [info, setInfo] = useState('');
  const rowMenuRef = useRef<HTMLDivElement>(null);
  const previewRequestRef = useRef(0);
  const previewDocumentIdRef = useRef<string | null>(null);
  const pollTimerRef = useRef<number | null>(null);
  const pollTargetsRef = useRef<Set<string>>(new Set());
  const pollUntilRef = useRef<(document: KnowledgeDocument) => boolean>(() => false);
  const pollInitialRef = useRef<Map<string, string>>(new Map());
  const loadRequestRef = useRef(0);
  const [polling, setPolling] = useState(false);
  const [l3Reviews, setL3Reviews] = useState<MetadataReviewItem[]>([]);
  const [l3Values, setL3Values] = useState<Record<string, string>>({});
  const [l3Loading, setL3Loading] = useState(false);
  const [indexModalOpen, setIndexModalOpen] = useState(false);
  const [kbChunkStrategy, setKbChunkStrategy] = useState<ChunkStrategy>('structured');
  const [kbChunkStrategyParams, setKbChunkStrategyParams] = useState<ChunkParserConfig | null>(null);
  const [indexModalMode, setIndexModalMode] = useState<'single' | 'batch'>('single');
  const [indexSession, setIndexSession] = useState(0);
  const [indexTarget, setIndexTarget] = useState<KnowledgeDocument | null>(null);
  const [indexSubmitting, setIndexSubmitting] = useState(false);
  const [indexError, setIndexError] = useState('');
  const [folderDialog, setFolderDialog] = useState<FolderDialogState | null>(null);
  const [folderDialogError, setFolderDialogError] = useState('');
  const [folderSubmitting, setFolderSubmitting] = useState(false);
  const [selectionMode, setSelectionMode] = useState(false);
  const [selectedDocumentIds, setSelectedDocumentIds] = useState<Set<string>>(new Set());
  const [ocrModalDocument, setOcrModalDocument] = useState<KnowledgeDocument | null>(null);
  const [ocrModalIsFolder, setOcrModalIsFolder] = useState(false);
  const [ocrEngines, setOcrEngines] = useState<OcrEngine[]>([]);
  const [ocrEngineLoading, setOcrEngineLoading] = useState(false);
  const [ocrEngineSelected, setOcrEngineSelected] = useState('');
  const [ocrEngineSaving, setOcrEngineSaving] = useState(false);
  const [ocrEngineError, setOcrEngineError] = useState('');

  const [importModalOpen, setImportModalOpen] = useState(false);
  const [importableFiles, setImportableFiles] = useState<CommonKbImportableFile[]>([]);
  const [importPath, setImportPath] = useState<{ file_id: string | null; name: string }[]>([
    { file_id: null, name: '全部文献' },
  ]);
  const [importLoading, setImportLoading] = useState(false);
  const [importSelected, setImportSelected] = useState<Set<string>>(new Set());
  const [importSubmitting, setImportSubmitting] = useState(false);
  const [importError, setImportError] = useState('');

  const previewRemarkPlugins = useMemo(() => [remarkGfm], []);
  const previewRehypePlugins = useMemo(() => [rehypeRaw, rehypeSanitize], []);

  const previewMarkdownComponents = useMemo(() => ({
    img: ({ src, alt }: { src?: unknown; alt?: string }) => (
      <PreviewMarkdownImage
        key={`${previewDocument?.document_id || ''}:${typeof src === 'string' ? src : ''}`}
        src={typeof src === 'string' ? src : ''}
        alt={alt}
        token={token}
        documentId={previewDocument?.document_id || ''}
      />
    ),
  }), [token, previewDocument?.document_id]);

  const loadInFolder = useCallback(async (trail: KnowledgeDocument[], targetPage = page): Promise<DocumentListResponse | null> => {
    const requestId = ++loadRequestRef.current;
    setLoading(true);
    setError('');
    try {
      const folder = trail[trail.length - 1];
      const result = await fetchDocuments(token, {
        kb_id: kbId,
        keyword,
        page: targetPage,
        page_size: 10,
        ...(folder ? { parent_id: folder.file_id } : { root_only: true }),
      });
      if (loadRequestRef.current !== requestId) return null;
      setData(result);
      const visibleIds = new Set(result.documents.map((document) => document.document_id));
      setSelectedDocumentIds((current) => {
        const next = new Set([...current].filter((documentId) => visibleIds.has(documentId)));
        return next.size === current.size ? current : next;
      });
      return result;
    } catch (err) {
      if (loadRequestRef.current !== requestId) return null;
      setError(errorMessage(err, '加载文献失败'));
      return null;
    } finally {
      if (loadRequestRef.current === requestId) setLoading(false);
    }
  }, [keyword, kbId, page, token]);

  const load = useCallback(() => loadInFolder(folderTrail), [folderTrail, loadInFolder]);

  const loadRef = useRef(load);
  loadRef.current = load;

  useEffect(() => {
    void load();
  }, [load]);

  useEffect(() => {

    if (previewDocument) return;
    const timer = window.setInterval(() => {
      void load();
    }, 5000);
    return () => window.clearInterval(timer);
  }, [load, previewDocument]);


  useEffect(() => {
    if (!kbId) return;
    let cancelled = false;
    void fetchKnowledgeBase(token, kbId)
      .then((knowledgeBase) => {
        if (!cancelled) setKbChunkStrategy(chunkStrategyFromKnowledgeBase(knowledgeBase.additional_params));
        if (!cancelled) {
          const params = knowledgeBase.additional_params?.chunk_parser_config;
          setKbChunkStrategyParams(
            params && typeof params === 'object' && !Array.isArray(params)
              ? params as ChunkParserConfig
              : null,
          );
        }
      })
      .catch(() => {
        if (!cancelled) setKbChunkStrategy('structured');
        if (!cancelled) setKbChunkStrategyParams(null);
      });
    return () => {
      cancelled = true;
    };
  }, [kbId, token]);

  useEffect(() => {
    if (!token) return;
    let cancelled = false;
    void fetchOcrEngines(token)
      .then((list) => {
        if (!cancelled) setOcrEngines(list);
      })
      .catch(() => {
        if (!cancelled) setOcrEngines([]);
      });
    return () => {
      cancelled = true;
    };
  }, [token]);

  useEffect(() => {
    if (!previewDocument) return;
    const parsed = ['parsed', 'indexed'].includes(previewDocument.parse_status);
    if (!parsed || previewDocument.review_status === 'approved') return;
    let cancelled = false;
    void fetchMetadataReviewQueue(token, {
      target_type: 'document',
      target_id: previewDocument.document_id,
      status: 'pending',
      page_size: 100,
    })
      .then((result) => {
        if (cancelled) return;
        const reviews = result.reviews.filter(
          (item) => item.target_id === previewDocument.document_id
            && !!item.field
            && ['authority_level', 'permission_level', 'copyright'].includes(item.field),
        );
        setL3Reviews(reviews);
        setL3Values((current) => {
          const next = { ...current };
          reviews.forEach((item) => {
            const field = item.field;
            if (field && next[field] === undefined) next[field] = '';
          });
          return next;
        });
      })
      .catch(() => { if (!cancelled) setL3Reviews([]); })
      .finally(() => { if (!cancelled) setL3Loading(false); });
    return () => { cancelled = true; };
  }, [previewDocument, token]);

  const runAction = async (
    document: KnowledgeDocument,
    action: string,
    task: () => Promise<unknown>,
    options?: { successMessage?: string; onSuccess?: (result: unknown) => void },
  ): Promise<boolean> => {
    setBusyId(`${document.document_id}:${action}`);
    setError('');
    setSuccess('');
    setInfo('');
    try {
      const result = await task();
      const dispatch = result as { duplicate?: boolean; message?: string } | undefined;
      if (dispatch?.duplicate) {
        setInfo(dispatch.message || '该任务正在执行中，请勿重复提交');
      } else {
        setSuccess(options?.successMessage ?? `文献「${document.filename}」操作已提交`);
      }
      await load();
      options?.onSuccess?.(result);
      return true;
    } catch (err) {
      setError(errorMessage(err, '操作失败'));
      return false;
    } finally {
      setBusyId('');
    }
  };

  const runBatchAction = async (
    action: string,
    task: () => Promise<unknown>,
    message: string,
    options?: { onSuccess?: (result: unknown) => void },
  ): Promise<boolean> => {
    setBusyId(`batch:${action}`);
    setError('');
    setSuccess('');
    setInfo('');
    try {
      const result = await task();
      const dispatch = result as { duplicate?: boolean; message?: string } | undefined;
      if (dispatch?.duplicate) {
        setInfo(dispatch.message || '任务正在执行中，请勿重复提交');
      } else {
        setSuccess(message);
      }
      await load();
      options?.onSuccess?.(result);
      return true;
    } catch (err) {
      setError(errorMessage(err, '批量操作失败'));
      return false;
    } finally {
      setBusyId('');
    }
  };

  const currentFolder = folderTrail[folderTrail.length - 1];

  const openFolder = (document: KnowledgeDocument) => {
    setRowMenu(null);
    stopPolling();
    setFolderTrail((current) => [...current, document]);
    setPage(1);
  };

  const navigateToFolder = (index: number) => {
    stopPolling();
    setFolderTrail((current) => current.slice(0, index));
    setPage(1);
  };

  const openCreateFolderDialog = () => {
    setFolderDialog({ mode: 'create', target: null, name: '' });
    setFolderDialogError('');
  };

  const closeFolderDialog = () => {
    if (folderSubmitting) return;
    setFolderDialog(null);
    setFolderDialogError('');
  };

  const submitFolderDialog = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!folderDialog || folderSubmitting) return;
    const name = folderDialog.name.trim();
    if (!name) {
      setFolderDialogError('请输入文件夹名称');
      return;
    }
    if (/[/\\]/.test(name)) {
      setFolderDialogError('文件夹名称不能包含 / 或 \\');
      return;
    }

    setFolderSubmitting(true);
    setBusyId(folderDialog.mode === 'create' ? 'folder:create' : `${folderDialog.target?.document_id}:rename-folder`);
    setError('');
    setSuccess('');
    setInfo('');
    try {
      if (folderDialog.mode === 'create') {
        const folder = await createDocumentFolder(token, {
          kb_id: kbId,
          parent_id: currentFolder?.file_id || null,
          name,
        });
        setSuccess(`文件夹「${folder.filename}」已创建`);
        setPage(1);
      } else if (folderDialog.target) {
        const target = folderDialog.target;
        await renameDocumentFolder(token, target.document_id, name);
        setSuccess(`文件夹「${target.filename}」已重命名`);
        setFolderTrail((current) => current.map((item) => (
          item.document_id === target.document_id ? { ...item, filename: name } : item
        )));
      }
      setFolderDialog(null);
      setFolderDialogError('');
      await load();
    } catch (err) {
      setFolderDialogError(errorMessage(err, folderDialog.mode === 'create' ? '创建文件夹失败' : '重命名文件夹失败'));
    } finally {
      setFolderSubmitting(false);
      setBusyId('');
    }
  };

  const renameFolder = (document: KnowledgeDocument) => {
    setRowMenu(null);
    setFolderDialog({ mode: 'rename', target: document, name: document.filename });
    setFolderDialogError('');
  };

  const removeFolder = async (document: KnowledgeDocument) => {
    setRowMenu(null);
    if (!window.confirm(`确定要删除文件夹「${document.filename}」及其全部内容吗？此操作不可撤销。`)) return;
    setBusyId(`${document.document_id}:delete-folder`);
    setError('');
    setSuccess('');
    setInfo('');
    try {
      await deleteDocumentFolder(token, document.document_id);
      const nextTrail = folderTrail[folderTrail.length - 1]?.document_id === document.document_id
        ? folderTrail.slice(0, -1)
        : folderTrail;
      setFolderTrail(nextTrail);
      setPage(1);
      setSuccess(`文件夹「${document.filename}」已删除`);
      await loadInFolder(nextTrail, 1);
    } catch (err) {
      setError(errorMessage(err, '删除文件夹失败'));
    } finally {
      setBusyId('');
    }
  };

  const stopPolling = useCallback(() => {
    if (pollTimerRef.current !== null) {
      window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
    pollTargetsRef.current.clear();
    setPolling(false);
  }, []);

  useEffect(() => stopPolling, [stopPolling]);

  const loadPreviewChunks = useCallback(async (documentId: string, requestId: number, page = 1) => {
    if (page <= 1) {
      setPreviewChunksLoading(true);
      setPreviewChunksError('');
    } else {
      setPreviewChunksLoadingMore(true);
    }
    try {
      const content = await fetchDocumentContent(token, documentId, { page, page_size: PREVIEW_CHUNKS_PAGE_SIZE });
      if (previewRequestRef.current !== requestId) return;
      const chunks = content.chunks || [];
      setPreviewChunks((current) => (page <= 1 ? chunks : [...current, ...chunks]));
      setPreviewChunksTotal(content.total ?? chunks.length);
    } catch (err) {
      if (previewRequestRef.current !== requestId) return;
      if (page <= 1) {
        setPreviewChunks([]);
        setPreviewChunksError(errorMessage(err, '分块内容加载失败'));
      }
    } finally {
      if (previewRequestRef.current === requestId) {
        if (page <= 1) setPreviewChunksLoading(false);
        else setPreviewChunksLoadingMore(false);
      }
    }
  }, [token]);

  const loadMorePreviewChunks = useCallback(() => {
    const document = previewDocument;
    if (!document || previewChunksLoadingMore) return;
    const nextPage = Math.floor(previewChunks.length / PREVIEW_CHUNKS_PAGE_SIZE) + 1;
    void loadPreviewChunks(document.document_id, previewRequestRef.current, nextPage);
  }, [previewDocument, previewChunks.length, previewChunksLoadingMore, loadPreviewChunks]);

  const defaultPollUntil = useCallback((document: KnowledgeDocument) => {
    return document.status === 'indexed' || document.status === 'error_indexing';
  }, []);

  const parsePollUntil = useCallback((document: KnowledgeDocument) => {
    return ['parsed', 'indexed', 'failed'].includes(document.parse_status)
      || ['error_parsing', 'error_indexing'].includes(document.status);
  }, []);

  const startPolling = useCallback((documentIds: string[], until?: (document: KnowledgeDocument) => boolean) => {
    stopPolling();
    if (documentIds.length === 0) return;
    pollTargetsRef.current = new Set(documentIds);
    pollUntilRef.current = until || defaultPollUntil;
    pollInitialRef.current = new Map(documentIds.map((documentId) => {
      const current = data?.documents.find((item) => item.document_id === documentId);
      return [documentId, current ? `${current.parse_status}|${current.status}` : ''];
    }));
    setPolling(true);
    const deadline = Date.now() + 120_000;
    pollTimerRef.current = window.setInterval(async () => {

      if (previewDocumentIdRef.current !== null) return;
      try {


        const result = await loadRef.current();
        if (!result) return;
        Array.from(pollTargetsRef.current).forEach((documentId) => {
          const document = result.documents.find((item) => item.document_id === documentId);
          const initial = pollInitialRef.current.get(documentId) || '';
          const changed = !initial || `${document?.parse_status || ''}|${document?.status || ''}` !== initial;
          const done = document && changed && pollUntilRef.current(document);
          if (!document || done) {
            pollTargetsRef.current.delete(documentId);
            if (
              document?.parse_status === 'indexed'
              && previewDocumentIdRef.current === documentId
            ) {
              void loadPreviewChunks(documentId, previewRequestRef.current);
            }
          }
        });
        if (pollTargetsRef.current.size === 0 || Date.now() > deadline) stopPolling();
      } catch {
        if (Date.now() > deadline) stopPolling();
      }
    }, 2500);
  }, [data, stopPolling, loadPreviewChunks, defaultPollUntil]);

  const handleUploaded = async (created: KnowledgeDocument[]) => {
    stopPolling();
    setSuccess(`已上传 ${created.length} 篇文献`);
    setInfo('');
    setJustUploadedIds(created.map((document) => document.document_id));
    setPage(1);
    await load();
  };

  const totalPages = data ? Math.max(1, Math.ceil(data.total / data.page_size)) : 1;
  const menuDocument = useMemo(
    () => data?.documents.find((document) => document.document_id === rowMenu?.documentId),
    [data?.documents, rowMenu?.documentId],
  );
  const menuCanParse = menuDocument
    ? !menuDocument.is_folder
      && !menuDocument.is_readonly
      && menuDocument.parse_status === 'pending'
      && !['error_uploading', 'error_parsing', 'error_indexing'].includes(menuDocument.status)
      && (!!menuDocument.path || !!menuDocument.minio_url)
    : false;
  const menuCanReparse = menuDocument
    ? !menuDocument.is_folder
      && !menuDocument.is_readonly
      && (
        ['parsed', 'indexed', 'failed'].includes(menuDocument.parse_status)
        || menuDocument.status === 'error_indexing'
      )
    : false;
  const menuCanIndex = menuDocument
    ? !menuDocument.is_folder
      && !menuDocument.is_readonly
      && (
      (['parsed', 'indexed'].includes(menuDocument.parse_status) && menuDocument.review_status === 'approved')
      || menuDocument.parse_status === 'failed'
      || menuDocument.status === 'error_indexing'
    ) && menuDocument.status !== 'queued'
    : false;
  const menuBusyParse = menuDocument ? busyId === `${menuDocument.document_id}:parse` : false;
  const menuBusyIndex = menuDocument ? busyId === `${menuDocument.document_id}:index` : false;

  useEffect(() => {
    const handleMouseDown = (event: MouseEvent) => {
      const target = event.target as Node | null;
      if (
        rowMenuRef.current
        && target
        && !rowMenuRef.current.contains(target)
        && !(target instanceof Element && target.closest('.kb-row-menu-trigger'))
      ) {
        setRowMenu(null);
      }
    };
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setRowMenu(null);
    };
    const handleClose = () => setRowMenu(null);

    document.addEventListener('mousedown', handleMouseDown);
    document.addEventListener('keydown', handleKeyDown);
    window.addEventListener('scroll', handleClose, true);
    window.addEventListener('resize', handleClose);
    return () => {
      document.removeEventListener('mousedown', handleMouseDown);
      document.removeEventListener('keydown', handleKeyDown);
      window.removeEventListener('scroll', handleClose, true);
      window.removeEventListener('resize', handleClose);
    };
  }, []);

  const openRowMenu = (documentId: string, trigger: HTMLElement) => {
    const rect = trigger.getBoundingClientRect();
    setRowMenu((current) => (current?.documentId === documentId ? null : {
      documentId,
      top: Math.min(rect.bottom + 6, window.innerHeight - 108),
      right: Math.max(8, window.innerWidth - rect.right),
    }));
  };

  const startParse = (document: KnowledgeDocument) => {
    setRowMenu(null);
    setJustUploadedIds((current) => current.filter((id) => id !== document.document_id));
    void runAction(document, 'parse', () => parseDocument(token, document), {
      onSuccess: () => {

        if (previewDocument?.document_id === document.document_id) {
          setPreviewChunks([]);
          setPreviewChunksLoading(false);
          setPreviewChunksError('');
          setPreviewMarkdown('');
        }
        startPolling([document.document_id], parsePollUntil);
      },
    });
  };

  const openOcrEngineModal = (document: KnowledgeDocument, isFolder = false) => {
    setRowMenu(null);
    setOcrModalDocument(document);
    setOcrModalIsFolder(isFolder);
    setOcrEngineSelected(document.ocr_engine || '');
    setOcrEngineError('');
    setOcrEngineSaving(false);
    setOcrEngines([]);
    setOcrEngineLoading(true);
    void fetchOcrEngines(token)
      .then((list) => {
        setOcrEngines(list);
        setOcrEngineSelected((current) => (
          current && list.some((engine) => engine.engine_id === current)
            ? current
            : ''
        ));
      })
      .catch((err) => {
        setOcrEngineError(err instanceof Error ? err.message : 'OCR 引擎健康检查失败');
      })
      .finally(() => setOcrEngineLoading(false));
  };

  const closeOcrEngineModal = () => {
    if (ocrEngineSaving) return;
    setOcrModalDocument(null);
    setOcrModalIsFolder(false);
    setOcrEngineSelected('');
    setOcrEngineError('');
  };

  const saveOcrEngine = async () => {
    if (!ocrModalDocument || !ocrEngineSelected) return;
    const selectedEngine = ocrEngines.find((engine) => engine.engine_id === ocrEngineSelected);
    if (!selectedEngine?.available) {
      setOcrEngineError('请选择当前可用的 OCR 引擎');
      return;
    }
    setOcrEngineSaving(true);
    setOcrEngineError('');
    try {
      let updated: KnowledgeDocument;
      if (ocrModalIsFolder) {
        updated = await updateFolderOcrEngine(
          token,
          ocrModalDocument.document_id,
          ocrEngineSelected,
        );
        setSuccess(`文件夹「${updated.filename}」OCR 引擎已修改，旗下文献统一生效（重新解析时）`);
        setFolderTrail((current) => current.map((item) => (
          item.document_id === updated.document_id ? { ...item, ocr_engine: updated.ocr_engine } : item
        )));
      } else {
        updated = await updateDocumentOcrEngine(
          token,
          ocrModalDocument.document_id,
          ocrEngineSelected,
        );
        setSuccess(`文献「${updated.filename}」OCR 引擎已修改，重新解析时生效`);
      }
      setOcrModalDocument(null);
      setOcrModalIsFolder(false);
      setOcrEngineSelected('');
      setOcrEngineError('');
      await load();
    } catch (err) {
      setOcrEngineError(err instanceof Error ? err.message : '修改 OCR 引擎失败');
    } finally {
      setOcrEngineSaving(false);
    }
  };

  const startIndex = (document: KnowledgeDocument) => {
    setRowMenu(null);
    setIndexTarget(document);
    setIndexModalMode('single');
    setIndexError('');
    setIndexSession((value) => value + 1);
    setIndexModalOpen(true);
  };

  const startBatchIndex = () => {
    setIndexTarget(null);
    setIndexModalMode('batch');
    setIndexError('');
    setIndexSession((value) => value + 1);
    setIndexModalOpen(true);
  };

  const clearQueue = async () => {
    if (!window.confirm('确定要清空当前任务队列吗？仅排队中的任务会被取消，已开始执行的任务不会被终止。')) return;
    stopPolling();
    await runBatchAction('clear-queue', () => clearDocumentTaskQueue(token), '当前任务队列已清空', {
      onSuccess: (result) => {
        const cleared = result as { purged_messages?: number; cancelled_tasks?: number } | undefined;
        setInfo(`已清除 ${cleared?.purged_messages ?? 0} 条队列消息，回退 ${cleared?.cancelled_tasks ?? 0} 个排队任务`);
      },
    });
  };

  const confirmIndex = async (params: IndexParams) => {
    setIndexError('');
    setIndexSubmitting(true);
    try {
      if (indexModalMode === 'single' && indexTarget) {
        const ok = await runAction(indexTarget, 'index', () => buildDocumentIndex(token, indexTarget.document_id, params), {
          successMessage: `文献「${indexTarget.filename}」入库任务已提交，正在更新状态...`,
          onSuccess: () => {
            startPolling([indexTarget.document_id]);
            if (previewDocument?.document_id === indexTarget.document_id) {
              const requestId = previewRequestRef.current;
              void loadPreviewChunks(indexTarget.document_id, requestId);
            }
          },
        });
        if (ok) setIndexModalOpen(false);
      } else {
        if (!window.confirm(
          currentFolder
            ? `确定要重新入库「${currentFolder.filename}」及子目录的全部已审核且已解析文献吗？提交前会先清空该范围内已有分块、向量、BM25 与图谱数据。`
            : '确定要重新入库全部已审核且已解析文献吗？提交前会先清空当前知识库已有分块、向量、BM25 与图谱数据。',
        )) return;
        const ok = await runBatchAction(
          'index',
          () => dispatchPendingIndex(token, kbId, currentFolder?.file_id, params),
          currentFolder
            ? `「${currentFolder.filename}」及子目录入库任务已提交，正在更新状态...`
            : '全部文献入库任务已提交，正在更新状态...',
          { onSuccess: (result) => {
            const tasks = (result as { tasks?: { document_id?: string }[] } | undefined)?.tasks || [];
            const dispatched = tasks.map((task) => task.document_id).filter((id): id is string => !!id);
            startPolling(dispatched);
          } },
        );
        if (ok) setIndexModalOpen(false);
      }
    } catch (err) {
      setIndexError(errorMessage(err, '入库失败'));
    } finally {
      setIndexSubmitting(false);
    }
  };

  const importByParent = useMemo(() => {
    const map = new Map<string | null, CommonKbImportableFile[]>();
    for (const item of importableFiles) {
      const key = item.parent_id ?? null;
      const list = map.get(key);
      if (list) list.push(item);
      else map.set(key, [item]);
    }
    for (const list of map.values()) {
      list.sort((a, b) => {
        const fa = a.is_folder ? 0 : 1;
        const fb = b.is_folder ? 0 : 1;
        if (fa !== fb) return fa - fb;
        return (a.name || a.filename || '').localeCompare(b.name || b.filename || '', 'zh-CN');
      });
    }
    return map;
  }, [importableFiles]);

  const importRowById = useMemo(
    () => new Map(importableFiles.map((item) => [item.file_id, item])),
    [importableFiles],
  );

  const currentImportFolderId = importPath[importPath.length - 1]?.file_id ?? null;
  const currentImportEntries = importByParent.get(currentImportFolderId) ?? [];

  const countImportFolderFiles = useCallback(
    (folderId: string): number => {
      let total = 0;
      for (const child of importByParent.get(folderId) ?? []) {
        total += child.is_folder ? countImportFolderFiles(child.file_id) : 1;
      }
      return total;
    },
    [importByParent],
  );

  const resolvedImportFileIds = useMemo(() => {
    const result = new Set<string>();
    const collectFolder = (folderId: string) => {
      for (const child of importByParent.get(folderId) ?? []) {
        if (child.is_folder) collectFolder(child.file_id);
        else result.add(child.file_id);
      }
    };
    for (const id of importSelected) {
      const row = importRowById.get(id);
      if (!row) continue;
      if (row.is_folder) collectFolder(id);
      else result.add(id);
    }
    return result;
  }, [importSelected, importByParent, importRowById]);

  const openImportModal = async () => {
    setImportModalOpen(true);
    setImportLoading(true);
    setImportError('');
    setImportSelected(new Set());
    setImportPath([{ file_id: null, name: '全部文献' }]);
    try {
      const payload = await fetchCommonKbImportable(token, kbId ?? undefined);
      setImportableFiles(payload.files ?? []);
    } catch (err) {
      setImportError(errorMessage(err, '加载常用知识库文件失败'));
    } finally {
      setImportLoading(false);
    }
  };

  const closeImportModal = () => {
    if (importSubmitting) return;
    setImportModalOpen(false);
    setImportError('');
    setImportSelected(new Set());
    setImportPath([{ file_id: null, name: '全部文献' }]);
  };

  const toggleImportFile = (fileId: string, checked: boolean) => {
    setImportSelected((current) => {
      const next = new Set(current);
      if (checked) next.add(fileId);
      else next.delete(fileId);
      return next;
    });
    setImportError('');
  };

  const enterImportFolder = (folder: CommonKbImportableFile) => {
    setImportPath((current) => [
      ...current,
      { file_id: folder.file_id, name: folder.name || folder.filename },
    ]);
  };

  const goImportPath = (index: number) => {
    setImportPath((current) => current.slice(0, index + 1));
  };

  const submitCommonKbImport = async () => {
    if (importSubmitting || resolvedImportFileIds.size === 0) return;
    setImportSubmitting(true);
    setImportError('');
    setError('');
    try {
      await importCommonKbFiles(token, kbId, Array.from(resolvedImportFileIds));
      setImportModalOpen(false);
      setImportSelected(new Set());
      setImportPath([{ file_id: null, name: '全部文献' }]);
      setSuccess(`已从常用知识库导入 ${resolvedImportFileIds.size} 个文件，正在同步处理状态`);
      await load();
    } catch (err) {
      setImportError(errorMessage(err, '导入常用知识库文件失败'));
    } finally {
      setImportSubmitting(false);
    }
  };

  const removeDocument = (document: KnowledgeDocument) => {
    setRowMenu(null);
    if (document.is_readonly || document.is_imported) {
      if (window.confirm(`确定要删除当前知识库中的「${document.filename}」吗？仅删除当前知识库的文件引用与索引，不会删除常用知识库中的源文件。`)) {
        setJustUploadedIds((current) => current.filter((id) => id !== document.document_id));
        void runAction(
          document,
          'remove-import',
          () => removeCommonKbImport(token, kbId, document.file_id),
          { successMessage: `已从当前知识库删除「${document.filename}」；常用知识库源文件保持不变` },
        );
      }
      return;
    }
    if (window.confirm(`确定要删除文献「${document.filename}」吗？此操作不可撤销。`)) {
      setJustUploadedIds((current) => current.filter((id) => id !== document.document_id));
      void runAction(document, 'delete', () => deleteDocument(token, document.document_id));
    }
  };

  const visibleDocuments = data?.documents || [];
  const selectedDocuments = visibleDocuments.filter((document) => selectedDocumentIds.has(document.document_id));
  const selectedFileDocuments = selectedDocuments.filter((document) => !document.is_folder);
  const selectedImportedDocuments = selectedDocuments.filter((document) => document.is_readonly || document.is_imported);
  const selectedOwnDocuments = selectedFileDocuments.filter((document) => !document.is_readonly && !document.is_imported);
  const selectedFolders = selectedDocuments.filter((document) => document.is_folder);
  const selectedOwnFolders = selectedFolders.filter((document) => !document.is_readonly && !document.is_imported);
  const allVisibleSelected = visibleDocuments.length > 0
    && visibleDocuments.every((document) => selectedDocumentIds.has(document.document_id));
  const deletingSelected = busyId === 'batch:delete-selected';

  const toggleDocumentSelected = (documentId: string, checked: boolean) => {
    setSelectedDocumentIds((current) => {
      const next = new Set(current);
      if (checked) next.add(documentId);
      else next.delete(documentId);
      return next;
    });
  };

  const toggleAllVisibleDocuments = (checked: boolean) => {
    setSelectedDocumentIds(() => (
      checked ? new Set(visibleDocuments.map((document) => document.document_id)) : new Set()
    ));
  };

  const enterSelectionMode = () => {
    setRowMenu(null);
    setSelectedDocumentIds(new Set());
    setSelectionMode(true);
  };

  const exitSelectionMode = () => {
    setRowMenu(null);
    setSelectedDocumentIds(new Set());
    setSelectionMode(false);
  };

  const deleteSelectedDocuments = async () => {
    if (selectedDocuments.length === 0 || deletingSelected) return;
    const fileCount = selectedFileDocuments.length;
    const folderCount = selectedFolders.length;
    const targetText = [
      fileCount ? `${fileCount} 篇文献` : '',
      folderCount ? `${folderCount} 个文件夹` : '',
    ].filter(Boolean).join('和');
    const confirmText = selectedImportedDocuments.length > 0
      ? `确定要删除选中的常用知识库引用并删除其他选中内容吗？常用知识库引用仅从当前知识库删除文件引用与索引，不会删除源文件。`
      : `确定要删除选中的${targetText}吗？文件夹会连同全部子内容一起删除，此操作不可撤销。`;
    if (!window.confirm(confirmText)) return;

    setRowMenu(null);
    stopPolling();
    const fileIds = selectedOwnDocuments.map((document) => document.document_id);
    const ok = await runBatchAction(
      'delete-selected',
      async () => {
        let deleted = 0;
        if (fileIds.length > 0) {
          const result = await batchDeleteDocuments(token, fileIds);
          deleted += result.deleted;
        }
        for (const document of selectedImportedDocuments) {
          await removeCommonKbImport(token, kbId, document.file_id);
          deleted += 1;
        }
        for (const folder of selectedOwnFolders) {
          await deleteDocumentFolder(token, folder.document_id);
          deleted += 1;
        }
        return { deleted };
      },
      `已删除${targetText}`,
    );
    if (ok) {
      setJustUploadedIds((current) => current.filter((id) => !selectedDocumentIds.has(id)));
      setSelectedDocumentIds(new Set());
      setSelectionMode(false);
      if (previewDocument && selectedDocumentIds.has(previewDocument.document_id)) closePreview();
    }
  };

  const openPreview = (document: KnowledgeDocument) => {
    disposePreviewOriginal(previewOriginal);
    clearPreviewAssetCache();
    clearPreviewFileCache();
    const requestId = previewRequestRef.current + 1;
    previewRequestRef.current = requestId;
    previewDocumentIdRef.current = document.document_id;
    setPreviewDocument(document);
    setPreviewOriginal(null);
    setPreviewMarkdown('');
    setPreviewMarkdownTruncated(false);
    setPreviewLoading(true);

    setPreviewFileLoading(false);
    setPreviewFileProgress(null);
    setPreviewError('');
    setL3Reviews([]);
    setL3Values({});
    setL3Loading(['parsed', 'indexed'].includes(document.parse_status) && document.review_status !== 'approved');

    setPreviewChunks([]);
    setPreviewChunksTotal(0);
    setPreviewChunksLoading(false);
    setPreviewChunksError('');
    const initialTab = previewInitialTab(document);
    setPreviewActiveTab(initialTab);
    setPreviewMarkdownExpanded(false);

    void (async () => {
      try {
        const previewResult = await fetchDocumentPreview(token, document.document_id);
        if (previewRequestRef.current !== requestId) return;
        setPreviewMarkdown(previewResult.markdown || '');
        setPreviewMarkdownTruncated(!!previewResult.markdown_truncated);
      } catch (err) {
        if (previewRequestRef.current !== requestId) return;
        setPreviewError(errorMessage(err, '解析文档加载失败'));
      } finally {
        if (previewRequestRef.current === requestId) setPreviewLoading(false);
      }
    })();
    if (initialTab === 'original') {
      loadOriginalPreview(document);
    }
  };

  const loadOriginalPreview = (document: KnowledgeDocument) => {
    const requestId = previewRequestRef.current;
    setPreviewFileLoading(true);
    setPreviewFileProgress(null);
    void (async () => {
      try {

        let presigned: DocumentPreviewUrlResponse | null = null;
        try {
          presigned = await fetchDocumentPreviewUrl(token, document.document_id);
        } catch {

          presigned = null;
        }
        if (presigned) {
          const fromUrl = await buildOriginalPreviewFromUrl(presigned.url, document.filename, presigned.file_size);
          if (fromUrl) {
            if (previewRequestRef.current !== requestId) return;
            setPreviewFileProgress(null);
            setPreviewOriginal(fromUrl);
            return;
          }
        }
        const fileResult = await fetchPreviewFile(token, document.document_id, (received, total) => {
          if (previewRequestRef.current !== requestId) return;
          setPreviewFileProgress(total > 0 ? Math.min(99, Math.floor((received / total) * 100)) : null);
        });
        const original = await buildOriginalPreview(fileResult, document.filename);
        if (previewRequestRef.current !== requestId) {
          disposePreviewOriginal(original);
          return;
        }
        setPreviewOriginal(original);
      } catch (err) {
        if (previewRequestRef.current !== requestId) return;
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setPreviewOriginal({ kind: 'error', message: errorMessage(err, '原文档加载失败') });
      } finally {
        if (previewRequestRef.current === requestId) setPreviewFileLoading(false);
      }
    })();
  };

  const switchPreviewTab = (tab: PreviewTab) => {
    setPreviewActiveTab(tab);
    const document = previewDocument;
    if (!document) return;
    const originalFailed = previewOriginal?.kind === 'error';
    if (tab === 'original' && (!previewOriginal || originalFailed) && !previewFileLoading) {
      loadOriginalPreview(document);
    }
    if (tab === 'chunks' && previewChunks.length === 0 && !previewChunksLoading) {
      void loadPreviewChunks(document.document_id, previewRequestRef.current);
    }
  };

  const closePreview = () => {
    clearPreviewAssetCache();
    clearPreviewFileCache();
    disposePreviewOriginal(previewOriginal);
    previewRequestRef.current += 1;
    previewDocumentIdRef.current = null;
    setPreviewDocument(null);
    setPreviewOriginal(null);
    setPreviewMarkdown('');
    setPreviewMarkdownTruncated(false);
    setPreviewLoading(false);
    setPreviewFileLoading(false);
    setPreviewFileProgress(null);
    setPreviewError('');
    setL3Reviews([]);
    setL3Values({});
    setL3Loading(false);
    setPreviewChunks([]);
    setPreviewChunksLoading(false);
    setPreviewChunksError('');
    setPreviewChunksTotal(0);
    setPreviewChunksLoadingMore(false);
    setPreviewActiveTab('markdown');
    setPreviewMarkdownExpanded(false);
    setEditingMarkdown(false);
    setEditContent('');
    setEditLoading(false);
    setEditSaving(false);
    setEditError('');
    setEditSuccess('');
    void load();
  };

  const approveFromPreview = async () => {
    if (!previewDocument) return;
    const missing = l3Reviews
      .filter((item) => item.field && !(l3Values[item.field] || '').trim())
      .map((item) => l3FieldLabels[item.field || ''] || item.field);
    if (missing.length > 0) {
      setError(`请先填写 L3 必审字段：${missing.join('、')}`);
      return;
    }
    setBusyId('preview:approve');
    setError('');
    setSuccess('');
    setInfo('');
    try {
      for (const item of l3Reviews) {
        if (!item.field) continue;
        await approveMetadataReview(token, item.review_id, (l3Values[item.field] || '').trim());
      }
      await reviewDocument(token, previewDocument.document_id, 'approved');
      setSuccess(`文献「${previewDocument.filename}」已审核通过，可执行入库`);
      await load();
      closePreview();
    } catch (err) {
      setError(errorMessage(err, '审核失败'));
    } finally {
      setBusyId('');
    }
  };

  const reparseFromPreview = async () => {
    if (!previewDocument) return;
    setBusyId('preview:reparse');
    setError('');
    setSuccess('');
    setInfo('');
    try {
      await parseDocument(token, previewDocument);
      setSuccess(`文献「${previewDocument.filename}」重新解析任务已提交`);
      await load();
      closePreview();
    } catch (err) {
      setError(errorMessage(err, '重新解析失败'));
    } finally {
      setBusyId('');
    }
  };

  const startEditMarkdown = async () => {
    if (!previewDocument || editLoading) return;
    setEditError('');
    setEditSuccess('');
    setEditLoading(true);
    try {
      const result = await fetchDocumentMarkdown(token, previewDocument.document_id);
      setEditContent(result.markdown);
      setEditingMarkdown(true);
    } catch (err) {
      setEditError(errorMessage(err, '加载 Markdown 失败'));
    } finally {
      setEditLoading(false);
    }
  };

  const saveMarkdown = async () => {
    if (!previewDocument || editSaving || !editContent.trim()) return;
    setEditError('');
    setEditSuccess('');
    setEditSaving(true);
    const wasApproved = previewDocument.review_status === 'approved';
    try {
      await updateDocumentMarkdown(token, previewDocument.document_id, editContent);
      setEditingMarkdown(false);

      try {
        const previewResult = await fetchDocumentPreview(token, previewDocument.document_id);
        setPreviewMarkdown(previewResult.markdown || '');
        setPreviewMarkdownTruncated(!!previewResult.markdown_truncated);
      } catch { /* 预览刷新失败不阻断保存成功 */ }
      setPreviewDocument((prev) => prev ? { ...prev, review_status: 'pending' } : prev);
      setEditSuccess(
        wasApproved
          ? 'Markdown 已保存，审核状态已重置为待审核。原文档已入库，新内容需重新审核通过并点击「重新入库」后才能在知识库生效'
          : 'Markdown 已保存，审核状态已重置为待审核',
      );
    } catch (err) {
      setEditError(errorMessage(err, '保存失败'));
    } finally {
      setEditSaving(false);
    }
  };

  const cancelEditMarkdown = () => {
    setEditingMarkdown(false);
    setEditContent('');
    setEditError('');
    setEditSuccess('');
  };

  const previewCanEditMarkdown = previewDocument
    ? !previewDocument.is_readonly
      && !previewDocument.is_imported
      && previewDocument.parse_status === 'parsed'
      && !previewMarkdownTruncated
    : false;

  useEffect(() => () => {
    disposePreviewOriginal(previewOriginal);
  }, [previewOriginal]);

  const previewCanReparse = previewDocument
    ? !previewDocument.is_readonly
      && !previewDocument.is_imported
      && ['parsed', 'indexed', 'failed'].includes(previewDocument.parse_status)
      && (!!previewDocument.path || !!previewDocument.minio_url)
    : false;
  const previewCanReindex = previewDocument
    ? !previewDocument.is_readonly
      && !previewDocument.is_imported
      && ['parsed', 'indexed'].includes(previewDocument.parse_status)
      && previewDocument.review_status === 'approved'
    : false;


  const previewMarkdownOversized = previewMarkdown.length > PREVIEW_MARKDOWN_RENDER_LIMIT;
  const previewRenderedMarkdown = previewMarkdownOversized && !previewMarkdownExpanded
    ? (() => {
        const cut = previewMarkdown.lastIndexOf('\n\n', PREVIEW_MARKDOWN_RENDER_LIMIT);
        const boundary = cut > PREVIEW_MARKDOWN_RENDER_LIMIT * 0.5 ? cut : PREVIEW_MARKDOWN_RENDER_LIMIT;
        return `${previewMarkdown.slice(0, boundary)}\n\n> ⚠ 内容较长（共 ${previewMarkdown.length.toLocaleString()} 字符），为保持流畅已截断显示。\n`;
      })()
    : previewMarkdown;
  const availableOcrEngines = ocrEngines.filter((engine) => engine.available);
  const unavailableOcrEngines = ocrEngines.filter((engine) => !engine.available);
  const selectedOcrEngine = ocrEngines.find((engine) => engine.engine_id === ocrEngineSelected);
  const ocrEngineLabel = (engineId?: string | null) => {
    if (!engineId) return '未指定';
    const engine = ocrEngines.find((item) => item.engine_id === engineId);
    return engine?.display_name || engineId;
  };

  return (
    <section className="kb-workspace" aria-label="文档管理">
      <div className="kb-workspace-toolbar">
        <div className="kb-inline-search">
          <Search size={15} />
          <input
            value={keyword}
            onChange={(event) => {
              stopPolling();
              setPage(1);
              setKeyword(event.target.value);
            }}
            placeholder="搜索文献"
            aria-label="搜索文献"
          />
        </div>
        <button
          type="button"
          disabled={!!busyId}
          onClick={() => {
            setJustUploadedIds([]);
            void runBatchAction(
              'parse',
              () => dispatchPendingParse(token, kbId, currentFolder?.file_id),
              currentFolder
                ? `「${currentFolder.filename}」及子目录解析任务已提交`
                : '全部文献解析任务已提交',
              {
                onSuccess: (result) => {
                  const tasks = (result as { tasks?: { document_id?: string }[] } | undefined)?.tasks || [];
                  const dispatched = tasks.map((task) => task.document_id).filter((id): id is string => !!id);
                  startPolling(dispatched, parsePollUntil);
                },
              },
            );
          }}
        >
          <Play size={14} /> 解析全部文献
        </button>
        <button
          type="button"
          disabled={!!busyId}
          onClick={startBatchIndex}
        >
          <Database size={14} /> 入库全部文献{ polling ? '（更新中...）' : ''}
        </button>
        {selectionMode ? (
          <>
            <button
              type="button"
              disabled={!!busyId || selectedDocuments.length === 0}
              title={selectedDocuments.length ? '删除当前页选中的文献和文件夹' : '请先勾选要删除的文献或文件夹'}
              onClick={() => void deleteSelectedDocuments()}
            >
              <Trash2 size={14} />
              {' '}{deletingSelected ? '删除中...' : `删除选中（${selectedDocuments.length}）`}
            </button>
            <button
              type="button"
              disabled={!!busyId}
              onClick={exitSelectionMode}
            >
              取消选择
            </button>
          </>
        ) : (
          <button
            type="button"
            disabled={!!busyId || visibleDocuments.length === 0}
            title="点击后显示选择框"
            onClick={enterSelectionMode}
          >
            <Trash2 size={14} /> 批量删除
          </button>
        )}
        <button
          type="button"
          disabled={!!busyId}
          onClick={() => void clearQueue()}
        >
          <XCircle size={14} /> 清空任务队列
        </button>
        <button
          type="button"
          disabled={!!busyId}
          onClick={openCreateFolderDialog}
        >
          <FolderPlus size={14} /> 新建文件夹
        </button>
        {!isSystemKB ? (
          <button
            type="button"
            disabled={!!busyId}
            onClick={() => void openImportModal()}
          >
            <Import size={14} /> 从常用知识库导入
          </button>
        ) : null}
        <button
          className="kb-primary-button"
          type="button"
          onClick={() => {
            setUploadSession((value) => value + 1);
            setUploadModalOpen(true);
          }}
        >
          <Upload size={14} /> 上传文献
        </button>
      </div>

      <Notice error={error} success={success} info={info} />
      <div className="kb-breadcrumb" aria-label="当前文件夹">
        <button type="button" onClick={() => navigateToFolder(0)}>全部文献</button>
        {folderTrail.map((folder, index) => (
          <Fragment key={folder.document_id}>
            <span className="kb-breadcrumb-separator" aria-hidden="true">/</span>
            {index === folderTrail.length - 1
              ? <span>{folder.filename}</span>
              : <button type="button" onClick={() => navigateToFolder(index + 1)}>{folder.filename}</button>}
          </Fragment>
        ))}
        {currentFolder ? (
          <span
            className="kb-folder-engine-badge"
            title={`当前文件夹的 OCR 引擎：${ocrEngineLabel(currentFolder.ocr_engine)}`}
          >
            <Cpu size={12} />
            {ocrEngineLabel(currentFolder.ocr_engine)}
          </span>
        ) : null}
      </div>
      {loading && !data ? <div className="kb-loading">正在加载文献...</div> : null}
      {data ? (
        <div className="admin-table-wrap">
          <table className={`admin-table kb-docs-table${selectionMode ? ' selection-mode' : ''}`}>
            <colgroup>
              {selectionMode ? <col style={{ width: '44px' }} /> : null}
              <col style={{ width: selectionMode ? '212px' : '756px' }} />
              <col style={{ width: '100px' }} />
              <col style={{ width: '100px' }} />
              <col style={{ width: '150px' }} />
              <col style={{ width: '179px' }} />
            </colgroup>
            <thead>
              <tr>
                {selectionMode ? (
                  <th className="kb-document-select-cell">
                    <input
                      type="checkbox"
                      checked={allVisibleSelected}
                      disabled={!!busyId || visibleDocuments.length === 0}
                      aria-label="全选当前页文献"
                      title="全选当前页"
                      onChange={(event) => toggleAllVisibleDocuments(event.target.checked)}
                    />
                  </th>
                ) : null}
                <th>文献</th>
                <th>大小</th>
                <th>状态</th>
                <th>修改时间</th>
                <th>操作</th>
              </tr>
            </thead>
            <tbody>
              {data.documents.map((document) => {
                const id = document.document_id;
                const stage = documentStage(document, justUploadedIds.includes(id));
                const isCommonKbReference = document.is_readonly || document.is_imported;
                return (
                  <tr
                    key={id}
                    className={previewDocument?.document_id === id ? 'selected' : undefined}
                    tabIndex={0}
                    aria-label={document.is_folder ? `打开文件夹：${document.filename}` : `预览文献：${document.filename}`}
                    onClick={() => (document.is_folder ? openFolder(document) : openPreview(document))}
                    onKeyDown={(event) => {
                      if (event.key === 'Enter') {
                        event.preventDefault();
                        if (document.is_folder) openFolder(document);
                        else openPreview(document);
                      }
                    }}
                  >
                    {selectionMode ? (
                      <td className="kb-document-select-cell">
                        <input
                          type="checkbox"
                          checked={selectedDocumentIds.has(id)}
                          disabled={!!busyId}
                          aria-label={`${document.is_folder ? '选择文件夹' : '选择文献'}：${document.filename}`}
                          title={`${document.is_folder ? '选择文件夹' : '选择文献'}：${document.filename}`}
                          onClick={(event) => event.stopPropagation()}
                          onKeyDown={(event) => event.stopPropagation()}
                          onChange={(event) => toggleDocumentSelected(id, event.target.checked)}
                        />
                      </td>
                    ) : null}
                    <td>
                      <button
                        className="kb-document-preview-trigger"
                        type="button"
                        title={document.is_folder ? `打开：${document.filename}` : `预览：${document.filename}`}
                      >
                        <span className="kb-table-title">
                          {document.is_folder ? <FolderOpen size={15} /> : <FileText size={15} />}
                          <span>{document.filename}</span>
                          {(document.is_readonly || document.is_imported) ? (
                            <span className="kb-import-badge" title="来自常用知识库的只读引用">来自常用知识库</span>
                          ) : null}
                        </span>
                      </button>
                      <div className="kb-table-caption">{id}</div>
                      {!document.is_folder && document.ocr_engine ? (
                        <span
                          className="kb-file-engine-badge"
                          title={`OCR 引擎：${ocrEngineLabel(document.ocr_engine)}`}
                        >
                          <Cpu size={11} />
                          {ocrEngineLabel(document.ocr_engine)}
                        </span>
                      ) : null}
                    </td>
                    <td>{document.is_folder ? '-' : formatBytes(document.file_size)}</td>
                    <td>
                      <StatusPill
                        value={documentStageTones[stage]}
                        label={documentStageLabels[stage]}
                      />
                      {!['parsing', 'indexing'].includes(stage) && document.error_message ? (
                        <div className="kb-status-error" title={document.error_message}>
                          {document.error_message}
                        </div>
                      ) : null}
                    </td>
                    <td className="kb-table-time">{formatDateTime(document.updated_at)}</td>
                    <td className="admin-row-actions">
                      {isCommonKbReference ? (
                        <button
                          type="button"
                          className="kb-danger-button"
                          disabled={!!busyId}
                          title="仅删除当前知识库的文件引用与索引，不会删除常用知识库源文件"
                          aria-label={`删除常用知识库引用：${document.filename}`}
                          onClick={(event) => {
                            event.stopPropagation();
                            removeDocument(document);
                          }}
                        >
                          <Trash2 size={14} /> 删除
                        </button>
                      ) : (
                        <>
                          <span className="kb-review-slot">
                            {['parsed', 'indexed'].includes(document.parse_status)
                              && document.review_status !== 'approved' ? (
                              <button
                                type="button"
                                className="kb-review-trigger"
                                disabled={!!busyId}
                                title="打开预览进行人工审核，审核通过后才能入库"
                                onClick={(event) => {
                                  event.stopPropagation();
                                  openPreview(document);
                                }}
                              >
                                <ListChecks size={14} /> 需人工审核
                              </button>
                            ) : null}
                          </span>
                          <button
                            className="kb-row-menu-trigger"
                            type="button"
                            disabled={!!busyId}
                            aria-label={`更多操作：${document.filename}`}
                            aria-haspopup="menu"
                            aria-expanded={rowMenu?.documentId === id}
                            onClick={(event) => {
                              event.stopPropagation();
                              openRowMenu(id, event.currentTarget);
                            }}
                          >
                            <MoreHorizontal size={16} />
                          </button>
                        </>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : null}
      {menuDocument ? (
        <div
          ref={rowMenuRef}
          className="kb-row-menu-panel"
          style={{ top: rowMenu?.top, right: rowMenu?.right }}
          role="menu"
          aria-label={`文献操作：${menuDocument.filename}`}
        >
          {menuDocument?.is_folder ? (
            <>
              <button
                type="button"
                role="menuitem"
                disabled={!!busyId}
                onClick={() => renameFolder(menuDocument)}
              >
                <Pencil size={15} /> 编辑
              </button>
              <button
                type="button"
                role="menuitem"
                disabled={!!busyId}
                onClick={() => openOcrEngineModal(menuDocument, true)}
              >
                <Cpu size={15} /> 修改 OCR 引擎
              </button>
              <button
                type="button"
                role="menuitem"
                className="danger"
                disabled={!!busyId}
                onClick={() => void removeFolder(menuDocument)}
              >
                <Trash2 size={15} /> 删除
              </button>
            </>
          ) : null}
          {menuCanParse ? (
            <button
              type="button"
              role="menuitem"
              disabled={!!busyId || !menuDocument.path && !menuDocument.minio_url}
              onClick={() => startParse(menuDocument)}
            >
              <Play size={15} />
              {' '}{menuBusyParse ? '解析提交中' : '解析'}
            </button>
          ) : null}
          {menuCanReparse ? (
            <button
              type="button"
              role="menuitem"
              disabled={!!busyId || !menuDocument.path && !menuDocument.minio_url}
              onClick={() => startParse(menuDocument)}
            >
              <RefreshCw size={15} />
              {' '}{menuBusyParse ? '解析提交中' : '重新解析'}
            </button>
          ) : null}
          {menuCanIndex ? (
            <button
              type="button"
              role="menuitem"
              disabled={!!busyId}
              onClick={() => startIndex(menuDocument)}
            >
              <Database size={15} />
              {' '}{menuBusyIndex ? '入库提交中' : (menuDocument.parse_status === 'indexed' || menuDocument.parse_status === 'failed' || menuDocument.status === 'error_indexing' ? '重新入库' : '入库')}
            </button>
          ) : null}
          {!menuDocument?.is_folder && !menuDocument?.is_readonly ? (
            <button
              type="button"
              role="menuitem"
              disabled={!!busyId}
              onClick={() => openOcrEngineModal(menuDocument)}
            >
              <Cpu size={15} /> 修改 OCR 引擎
            </button>
          ) : null}
          {!menuDocument?.is_folder ? (
            <button
              type="button"
              role="menuitem"
              className="danger"
              disabled={!!busyId}
              onClick={() => removeDocument(menuDocument)}
            >
              <Trash2 size={15} /> 删除
            </button>
          ) : null}
        </div>
      ) : null}

      {ocrModalDocument ? (
        <div
          className="kb-modal-backdrop"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget) closeOcrEngineModal();
          }}
        >
          <div className="kb-modal kb-ocr-modal" role="dialog" aria-modal="true" aria-label="修改 OCR 引擎">
            <div className="kb-modal-header">
              <div>
                <span className="kb-modal-eyebrow">文档管理</span>
                <h3>{ocrModalIsFolder ? '修改文件夹 OCR 引擎' : '修改 OCR 引擎'}</h3>
                <p className="kb-upload-target">
                  {ocrModalIsFolder
                    ? `当前文件夹：${ocrModalDocument.ocr_engine || '未指定'} · 修改后文件夹下所有文献统一生效（重新解析时）`
                    : `当前：${ocrModalDocument.ocr_engine || '未指定'} · 修改后重新解析时生效`}
                </p>
              </div>
              <button
                className="kb-modal-close"
                type="button"
                aria-label="关闭"
                disabled={ocrEngineSaving}
                onClick={closeOcrEngineModal}
              >
                <X size={18} />
              </button>
            </div>
            <div className="kb-modal-body">
              {ocrEngineError ? <div className="kb-modal-error">{ocrEngineError}</div> : null}
              {ocrEngineLoading ? (
                <p className="ocr-selector-empty">正在检测 OCR 引擎...</p>
              ) : ocrEngines.length === 0 ? (
                <p className="ocr-selector-empty">暂无可用 OCR 引擎</p>
              ) : (
                <div className="ocr-selector-options">
                  {availableOcrEngines.map((engine) => (
                    <button
                      key={engine.engine_id}
                      type="button"
                      className={ocrEngineSelected === engine.engine_id
                        ? 'ocr-selector-option selected'
                        : 'ocr-selector-option'}
                      onClick={() => setOcrEngineSelected(engine.engine_id)}
                    >
                      <span className="ocr-status-dot ok" />
                      <span className="ocr-option-main">
                        <span className="ocr-option-name">{engine.display_name}</span>
                        <span className="ocr-option-desc">{engine.description || '可用'}</span>
                      </span>
                      <span className="ocr-option-status ok">可用</span>
                    </button>
                  ))}
                  {unavailableOcrEngines.length > 0 ? (
                    <div className="ocr-unavailable-group">
                      {unavailableOcrEngines.map((engine) => (
                        <button
                          key={engine.engine_id}
                          type="button"
                          disabled
                          className={ocrEngineSelected === engine.engine_id
                            ? 'ocr-selector-option unavailable selected'
                            : 'ocr-selector-option unavailable'}
                        >
                          <span className="ocr-status-dot bad" />
                          <span className="ocr-option-main">
                            <span className="ocr-option-name">{engine.display_name}</span>
                            <span className="ocr-option-error">{engine.error || '当前不可用'}</span>
                          </span>
                          <span className="ocr-option-status bad">不可用</span>
                        </button>
                      ))}
                    </div>
                  ) : null}
                </div>
              )}
            </div>
            <div className="kb-modal-footer">
              <button type="button" disabled={ocrEngineSaving} onClick={closeOcrEngineModal}>
                取消
              </button>
              <button
                className="kb-primary-button"
                type="button"
                disabled={ocrEngineSaving || !selectedOcrEngine?.available}
                onClick={() => void saveOcrEngine()}
              >
                {ocrEngineSaving ? <Loader2 className="kb-spin" size={15} /> : <Cpu size={15} />}
                {ocrEngineSaving ? '保存中...' : '保存'}
              </button>
            </div>
          </div>
        </div>
      ) : null}

      {previewDocument ? (
        <div className="kb-modal-backdrop" onClick={(event) => { if (event.target === event.currentTarget) closePreview(); }}>
          <div className="kb-modal kb-document-preview-modal" role="dialog" aria-modal="true" aria-label={`文献预览：${previewDocument.filename}`}>
            <div className="kb-modal-header">
              <div className="kb-preview-heading">
                <span className="kb-modal-eyebrow">文档预览</span>
                <h3 title={previewDocument.filename}>{previewDocument.filename}</h3>
              </div>
              <button className="kb-modal-close" type="button" aria-label="关闭预览" onClick={closePreview}>
                <XCircle size={18} />
              </button>
            </div>
            <div className="kb-preview-layout">
              <div className="kb-preview-tabs" role="tablist" aria-label="预览内容切换">
                <button
                  type="button"
                  role="tab"
                  aria-selected={previewActiveTab === 'original'}
                  className={previewActiveTab === 'original' ? 'active' : undefined}
                  onClick={() => switchPreviewTab('original')}
                >
                  原文档
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={previewActiveTab === 'markdown'}
                  className={previewActiveTab === 'markdown' ? 'active' : undefined}
                  onClick={() => switchPreviewTab('markdown')}
                >
                  解析后 Markdown
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={previewActiveTab === 'chunks'}
                  className={previewActiveTab === 'chunks' ? 'active' : undefined}
                  onClick={() => switchPreviewTab('chunks')}
                >
                  <Rows3 size={13} /> Chunk 块{previewChunksTotal > 0 ? ` (${previewChunksTotal})` : ''}
                </button>
              </div>
              {previewActiveTab === 'markdown' ? (
              <section className="kb-preview-pane kb-md-pane" aria-label="解析后 Markdown">
                <header>
                  <span>解析后 Markdown</span>
                </header>
                <div className="kb-md-body">
                {editError ? <div className="kb-preview-notice kb-edit-error">{editError}</div> : null}
                {editSuccess ? <div className="kb-preview-notice kb-edit-success">{editSuccess}</div> : null}
                {editingMarkdown ? (
                  <textarea
                    className="kb-markdown-editor"
                    value={editContent}
                    onChange={(e) => setEditContent(e.target.value)}
                    disabled={editSaving}
                    spellCheck={false}
                    placeholder="在此编辑 Markdown 内容..."
                  />
                ) : previewLoading || editLoading ? (
                  <div className="kb-preview-placeholder">{editLoading ? '正在加载完整 Markdown...' : '解析文档加载中...'}</div>
                ) : previewMarkdown ? (
                  <div className="kb-preview-markdown">
                    {previewMarkdownTruncated ? (
                      <div className="kb-preview-notice">
                        解析文档较大，已加载前 {previewMarkdown.length.toLocaleString()} 字符；完整内容可通过 Chunk 块分页查看或下载原文档。截断文档不支持在线编辑。
                      </div>
                    ) : null}
                    <ReactMarkdown
                      remarkPlugins={previewRemarkPlugins}
                      rehypePlugins={previewRehypePlugins}
                      components={previewMarkdownComponents}
                    >
                      {previewRenderedMarkdown}
                    </ReactMarkdown>
                    {previewMarkdownOversized && !previewMarkdownExpanded && !previewMarkdownTruncated ? (
                      <div className="kb-markdown-expand">
                        <button type="button" className="kb-secondary-button" onClick={() => setPreviewMarkdownExpanded(true)}>
                          渲染全部内容（{previewMarkdown.length.toLocaleString()} 字符）
                        </button>
                      </div>
                    ) : null}
                  </div>
                ) : (
                  <div className="kb-preview-placeholder">{previewError || '文档尚未解析完成'}</div>
                )}
                </div>
                <div className="kb-pane-footer">
                  {editingMarkdown ? (
                    <>
                      <button
                        type="button"
                        className="kb-secondary-button kb-md-save"
                        disabled={editSaving || !editContent.trim()}
                        onClick={() => void saveMarkdown()}
                      >
                        {editSaving ? <Loader2 size={14} className="kb-spin" /> : <Check size={14} />} 保存
                      </button>
                      <button
                        type="button"
                        className="kb-secondary-button"
                        disabled={editSaving}
                        onClick={cancelEditMarkdown}
                      >
                        <X size={14} /> 取消
                      </button>
                    </>
                  ) : (
                    <>
                      <button
                        type="button"
                        className="kb-secondary-button"
                        disabled={!!busyId || !previewCanEditMarkdown || editLoading}
                        title={previewCanEditMarkdown
                          ? '编辑解析后的 Markdown，保存后需重新审核'
                          : '已入库文档不支持编辑 Markdown，需先重新解析或重新入库流程处理；未解析完成或内容被截断的文档也不能编辑'}
                        onClick={() => void startEditMarkdown()}
                      >
                        <Pencil size={14} /> 编辑 Markdown
                      </button>
                      <button
                        type="button"
                        className="kb-secondary-button"
                        disabled={!!busyId || !previewCanReparse}
                        title={previewCanReparse
                          ? '重新解析会删除知识库中原有解析与分块数据，并将文档重置为待人工审核'
                          : '文档尚未解析完成，暂不能重新解析'}
                        onClick={() => void reparseFromPreview()}
                      >
                        <RefreshCw size={14} /> 重新解析
                      </button>
                    </>
                  )}
                </div>
              </section>
              ) : null}
              {previewActiveTab === 'original' ? (
              <section className="kb-preview-pane" aria-label="原文档">
                <header>
                  <span>原文档</span>
                </header>
                {previewFileLoading && !previewOriginal ? (
                  <div className="kb-preview-placeholder">
                    原文档加载中{previewFileProgress === null ? '...' : ` ${previewFileProgress}%...`}
                  </div>
                ) : previewOriginal?.kind === 'pdf' ? (
                  <PdfPreview blob={previewOriginal.blob} url={previewOriginal.url} />
                ) : previewOriginal?.kind === 'image' ? (
                  <img className="kb-preview-image" src={previewOriginal.url} alt={`原文档：${previewDocument.filename}`} />
                ) : previewOriginal?.kind === 'text' ? (
                  <div className="kb-preview-scroll">
                    {previewOriginal.truncated ? (
                      <div className="kb-preview-notice">
                        原文档较大（{formatBytes(previewOriginal.totalBytes)}），已预览前 {previewOriginal.text.length.toLocaleString()} 字符；完整内容请下载查看。
                      </div>
                    ) : null}
                    <pre>{previewOriginal.text}</pre>
                  </div>
                ) : previewOriginal?.kind === 'docx' ? (
                  <iframe
                    className="kb-preview-docx"
                    sandbox=""
                    srcDoc={previewOriginal.html}
                    title={`原文档：${previewDocument.filename}`}
                  />
                ) : (
                  <div className="kb-preview-placeholder">
                    {previewOriginal?.kind === 'error'
                      ? previewOriginal.message
                      : previewOriginal?.kind === 'unsupported'
                        ? `暂不支持预览 .${previewOriginal.extension} 文件，可下载后使用本地应用打开`
                        : '原文档暂不可预览'}
                  </div>
                )}
              </section>
              ) : null}
              {previewActiveTab === 'chunks' ? (
              <section className="kb-preview-pane kb-chunk-pane" aria-label="Chunk 块预览">
                  <header>
                    <Rows3 size={13} />
                    <span>Chunk 块预览</span>
                    {!previewChunksLoading && previewChunksTotal > 0 ? (
                      <span className="kb-chunk-count">
                        {previewChunks.length === previewChunksTotal
                          ? `${previewChunksTotal} 块`
                          : `${previewChunks.length} / ${previewChunksTotal} 块`}
                      </span>
                    ) : null}
                  </header>
                  <div className="kb-chunk-scroll">
                    {previewChunksLoading ? (
                      <div className="kb-preview-placeholder">分块内容加载中...</div>
                    ) : previewChunksError ? (
                      <div className="kb-preview-placeholder">{previewChunksError}</div>
                    ) : previewChunks.length === 0 ? (
                      <div className="kb-preview-placeholder">暂无分块信息</div>
                    ) : (
                      <div className="kb-chunk-grid">
                        {previewChunks.map((chunk) => (
                          <article key={chunk.chunk_id} className="kb-chunk-card">
                            <div className="kb-chunk-card-header">
                              <span className="kb-chunk-order">#{chunk.chunk_index + 1}</span>
                              {chunk.page_start !== null && chunk.page_start !== undefined ? (
                                <span className="kb-chunk-pages">
                                  第 {chunk.page_start}{chunk.page_end !== null && chunk.page_end !== undefined && chunk.page_end !== chunk.page_start ? `-${chunk.page_end}` : ''} 页
                                </span>
                              ) : null}
                              {chunk.chunk_strategy === 'context_retrieval' ? (
                                <span className="kb-chunk-context-badge">上下文检索</span>
                              ) : null}
                            </div>
                            {chunk.retrieval_context ? (
                              <div className="kb-chunk-retrieval-context">
                                <span>检索上下文</span>
                                <p>{chunk.retrieval_context}</p>
                              </div>
                            ) : null}
                            <div className="kb-chunk-card-content">{chunk.content.replace(/\n+/g, ' ')}</div>
                          </article>
                        ))}
                        {previewChunks.length < previewChunksTotal ? (
                          <button
                            type="button"
                            className="kb-chunk-load-more"
                            disabled={previewChunksLoadingMore}
                            onClick={loadMorePreviewChunks}
                          >
                            {previewChunksLoadingMore ? '加载中...' : `加载更多（剩 ${previewChunksTotal - previewChunks.length} 块）`}
                          </button>
                        ) : null}
                      </div>
                    )}
                  </div>
                  <div className="kb-pane-footer">
                    {editSuccess ? <div className="kb-preview-notice kb-edit-success" style={{ flex: 1 }}>{editSuccess}</div> : null}
                    {!previewDocument.is_readonly && !previewDocument.is_imported ? (
                      <button
                        className="kb-secondary-button"
                        type="button"
                        disabled={!!busyId || !previewCanReindex}
                        title={previewCanReindex
                          ? '重新入库会删除知识库中原有分块与索引数据，不会重新解析'
                          : '文档尚未审核通过或未解析完成，暂不能入库'}
                        onClick={() => startIndex(previewDocument)}
                      >
                        <Database size={14} /> 重新入库
                      </button>
                    ) : null}
                  </div>
                </section>
              ) : null}
            </div>
            {!previewDocument.is_readonly
              && !previewDocument.is_imported
              && ['parsed', 'indexed'].includes(previewDocument.parse_status)
              && previewDocument.review_status !== 'approved'
              && l3Reviews.length > 0 ? (
              <div className="kb-preview-review-fields">
                <h4><ListChecks size={15} /> 人工审核 · L3 必审字段</h4>
                {l3Loading ? <p className="kb-preview-review-loading">正在加载审核信息...</p> : (
                  <div className="kb-preview-review-grid">
                    {l3Reviews.map((item) => {
                      const field = item.field;
                      if (!field) return null;
                      if (field === 'authority_level') {
                        const selected = authorityLevelOptions.find((option) => option.value === l3Values[field]);
                        return (
                          <label key={item.review_id}>
                            <span>{l3FieldLabels[field]}</span>
                            <select
                              value={l3Values[field] || ''}
                              onChange={(event) => setL3Values((current) => ({ ...current, [field]: event.target.value }))}
                            >
                              <option value="">请选择</option>
                              {authorityLevelOptions.map((option) => (
                                <option key={option.value} value={option.value} title={option.description}>
                                  {option.label}
                                </option>
                              ))}
                            </select>
                            <em className="kb-preview-review-hint">{selected?.description || '按资料来源和出版审核强度选择'}</em>
                          </label>
                        );
                      }
                      if (field === 'permission_level') {
                        const selected = permissionLevelOptions.find((option) => option.value === l3Values[field]);
                        return (
                          <label key={item.review_id}>
                            <span>{l3FieldLabels[field]}</span>
                            <select
                              value={l3Values[field] || ''}
                              onChange={(event) => setL3Values((current) => ({ ...current, [field]: event.target.value }))}
                            >
                              <option value="">请选择</option>
                              {permissionLevelOptions.map((option) => (
                                <option key={option.value} value={option.value} title={option.description}>
                                  {option.label}
                                </option>
                              ))}
                            </select>
                            <em className="kb-preview-review-hint">{selected?.description || '按当前资料允许访问的最小角色范围选择'}</em>
                          </label>
                        );
                      }
                      return (
                        <label key={item.review_id}>
                          <span>{l3FieldLabels[field]}</span>
                          <input
                            list="l3-copyright-presets"
                            value={l3Values[field] || ''}
                            onChange={(event) => setL3Values((current) => ({ ...current, [field]: event.target.value }))}
                            placeholder="选择建议或填写实际版权与使用限制"
                          />
                          <datalist id="l3-copyright-presets">
                            {copyrightPresets.map((preset) => <option key={preset} value={preset} />)}
                          </datalist>
                          <em className="kb-preview-review-hint">可使用建议文案，也可按授权情况继续修改</em>
                        </label>
                      );
                    })}
                  </div>
                )}
              </div>
            ) : null}
            <div className="kb-modal-footer kb-preview-footer">
              <div className="kb-preview-footer-actions">
                {!previewDocument.is_readonly
                  && !previewDocument.is_imported
                  && ['parsed', 'indexed'].includes(previewDocument.parse_status)
                  && previewDocument.review_status !== 'approved' ? (
                  <button
                    type="button"
                    className="kb-primary-button"
                    disabled={!!busyId}
                    title="审核通过后才能入库"
                    onClick={() => void approveFromPreview()}
                  >
                    <CheckCircle size={15} /> 审核通过
                  </button>
                ) : null}
              </div>
              <p className="kb-preview-reparse-hint">
                {(previewDocument.is_readonly || previewDocument.is_imported)
                  ? 'ⓘ 常用知识库引用为只读内容；删除时仅移除当前知识库引用与索引，不会删除源文件'
                  : 'ⓘ 重新进行解析或者入库会删除知识库中原有数据；重新解析后文档需重新人工审核'}
              </p>
            </div>
          </div>
        </div>
      ) : null}
      {data && data.documents.length === 0 ? <EmptyState title="暂无文献" /> : null}
      {data && data.total > data.page_size ? (
        <div className="kb-pagination">
          {Array.from({ length: totalPages }, (_, index) => index + 1).map((pageNumber) => (
            <button
              key={pageNumber}
              type="button"
              className={page === pageNumber ? 'active' : undefined}
              disabled={page === pageNumber}
              onClick={() => {
                stopPolling();
                setPage(pageNumber);
              }}
            >
              {pageNumber}
            </button>
          ))}
        </div>
      ) : null}

      <FileUploadModal
        key={uploadSession}
        token={token}
        kbId={kbId}
        parentId={currentFolder?.file_id}
        parentName={currentFolder?.filename}
        open={uploadModalOpen}
        onClose={() => setUploadModalOpen(false)}
        onUploaded={(created) => void handleUploaded(created)}
      />

      {folderDialog ? (
        <div
          className="kb-modal-backdrop"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget) closeFolderDialog();
          }}
        >
          <form
            className="kb-modal kb-folder-modal"
            role="dialog"
            aria-modal="true"
            aria-label={folderDialog.mode === 'create' ? '新建文件夹' : '编辑文件夹'}
            onSubmit={(event) => void submitFolderDialog(event)}
          >
            <div className="kb-modal-header">
              <div>
                <span className="kb-modal-eyebrow">文档管理</span>
                <h3>{folderDialog.mode === 'create' ? '新建文件夹' : '编辑文件夹'}</h3>
              </div>
              <button className="kb-modal-close" type="button" aria-label="关闭" disabled={folderSubmitting} onClick={closeFolderDialog}>
                <X size={18} />
              </button>
            </div>
            <div className="kb-modal-body">
              {folderDialogError ? <div className="kb-field-error">{folderDialogError}</div> : null}
              <label className="kb-field">
                <span>文件夹名称</span>
                <input
                  className="kb-folder-name-input"
                  type="text"
                  value={folderDialog.name}
                  maxLength={255}
                  autoFocus
                  disabled={folderSubmitting}
                  placeholder="请输入文件夹名称"
                  onChange={(event) => setFolderDialog((current) => (
                    current ? { ...current, name: event.target.value } : current
                  ))}
                />
                <span className="kb-field-hint">
                  {folderDialog.mode === 'create'
                    ? `将创建在「${currentFolder?.filename || '全部文献'}」下`
                    : '重命名仅影响当前文件夹，不影响其中文献内容。'}
                </span>
              </label>
            </div>
            <div className="kb-modal-footer">
              <button type="button" disabled={folderSubmitting} onClick={closeFolderDialog}>
                取消
              </button>
              <button className="kb-primary-button" type="submit" disabled={folderSubmitting}>
                {folderSubmitting ? <Loader2 className="kb-spin" size={15} /> : <FolderPlus size={15} />}
                {folderSubmitting ? '提交中...' : folderDialog.mode === 'create' ? '创建' : '保存'}
              </button>
            </div>
          </form>
        </div>
      ) : null}

      <IndexParamsConfig
        key={`${indexSession}-${kbId}-${JSON.stringify(kbChunkStrategyParams || {})}`}
        token={token}
        open={indexModalOpen}
        title={indexModalMode === 'batch'
          ? '全部重新入库参数配置'
          : (['indexed', 'failed'].includes(indexTarget?.parse_status || '') || indexTarget?.status === 'error_indexing'
            ? '重新入库参数配置'
            : '入库参数配置')}
        initialParams={indexModalMode === 'single' && indexTarget
          ? indexParamsFromProcessing(indexTarget.processing_params)
          : null}
        chunkStrategy={kbChunkStrategy}
        chunkStrategyParams={kbChunkStrategyParams}
        submitting={indexSubmitting}
        hint={indexModalMode === 'batch'
          ? '将按本次配置重建当前范围内全部已审核且已解析文献。提交任务前会先清空已有分块、上下文、向量、BM25 与图谱数据，不会重新解析原文。'
          : (['indexed', 'failed'].includes(indexTarget?.parse_status || '') || indexTarget?.status === 'error_indexing'
            ? '重新入库会删除知识库中原有分块与索引数据，并基于当前解析结果重新分块入库，不会重新解析。'
            : '入库会基于当前解析结果生成分块与索引数据。')}
        error={indexError}
        onCancel={() => {
          if (!indexSubmitting) {
            setIndexModalOpen(false);
            setIndexError('');
          }
        }}
        onConfirm={(params) => void confirmIndex(params)}
      />
      {importModalOpen ? (
        <div
          className="kb-modal-backdrop"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget) closeImportModal();
          }}
        >
          <div className="kb-modal kb-import-modal" role="dialog" aria-modal="true" aria-label="从常用知识库导入">
            <div className="kb-modal-header">
              <div>
                <span className="kb-modal-eyebrow">文档管理</span>
                <h3>从常用知识库导入</h3>
                <p className="kb-upload-target">从“常用知识库”选择文件导入到当前知识库，导入后为只读引用，无法修改/解析/入库。</p>
              </div>
              <button
                className="kb-modal-close"
                type="button"
                aria-label="关闭"
                disabled={importSubmitting}
                onClick={closeImportModal}
              >
                <X size={18} />
              </button>
            </div>
            <div className="kb-modal-body">
              {importError ? <div className="kb-modal-error">{importError}</div> : null}
              {importLoading ? (
                <p className="ocr-selector-empty">正在加载常用知识库文件...</p>
              ) : importableFiles.length === 0 ? (
                <p className="ocr-selector-empty">常用知识库暂无可用文件</p>
              ) : (
                <>
                  <div className="kb-import-crumbs" aria-label="常用知识库目录">
                    {importPath.map((part, index) => (
                      <button
                        key={`${part.file_id ?? 'root'}-${index}`}
                        type="button"
                        disabled={index === importPath.length - 1 || importSubmitting}
                        onClick={() => goImportPath(index)}
                      >
                        {part.name}
                      </button>
                    ))}
                  </div>
                  <div className="kb-import-file-list">
                    {currentImportEntries.length === 0 ? (
                      <p className="ocr-selector-empty">当前目录没有可导入的文件</p>
                    ) : currentImportEntries.map((entry) => {
                      const isFolder = Boolean(entry.is_folder);
                      const displayName = entry.name || entry.filename || entry.file_id;
                      const checked = importSelected.has(entry.file_id);
                      const alreadyImported = entry.is_imported === true;
                      const meta = isFolder
                        ? `文件夹 · ${countImportFolderFiles(entry.file_id)} 个文件`
                        : (entry.parse_status || entry.status || '');
                      return (
                        <div
                          key={entry.file_id}
                          role="button"
                          tabIndex={0}
                          className={`kb-import-file-item${isFolder ? ' kb-import-folder-item' : ''}${alreadyImported ? ' kb-import-file-item-imported' : ''}`}
                          title={
                            alreadyImported
                              ? `「${displayName}」已导入到当前知识库`
                              : isFolder
                                ? `点击进入目录「${displayName}」`
                                : `点击选择「${displayName}」`
                          }
                          onClick={() => {
                            if (alreadyImported) return;
                            if (isFolder) enterImportFolder(entry);
                            else toggleImportFile(entry.file_id, !checked);
                          }}
                          onKeyDown={(event) => {
                            if (event.key === 'Enter' || event.key === ' ') {
                              event.preventDefault();
                              if (alreadyImported) return;
                              if (isFolder) enterImportFolder(entry);
                              else toggleImportFile(entry.file_id, !checked);
                            }
                          }}
                        >
                          <input
                            type="checkbox"
                            checked={checked}
                            disabled={importSubmitting || alreadyImported}
                            aria-label={`选择${isFolder ? '文件夹' : '文件'} ${displayName}`}
                            onClick={(event) => event.stopPropagation()}
                            onChange={(event) => toggleImportFile(entry.file_id, event.target.checked)}
                          />
                          <span className="kb-import-file-name">
                            {isFolder ? <Folder size={15} /> : <FileText size={14} />}
                            {displayName}
                          </span>
                          <span className="kb-import-file-meta">{meta}</span>
                          {alreadyImported && (
                            <span className="kb-import-file-badge">已导入</span>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </>
              )}
            </div>
            <div className="kb-modal-footer">
              <button type="button" disabled={importSubmitting} onClick={closeImportModal}>
                取消
              </button>
              <button
                className="kb-primary-button"
                type="button"
                disabled={resolvedImportFileIds.size === 0 || importSubmitting}
                onClick={() => void submitCommonKbImport()}
              >
                {importSubmitting ? <Loader2 className="kb-spin" size={15} /> : <Import size={15} />}
                {importSubmitting ? '导入中...' : `导入所选（${resolvedImportFileIds.size} 个文件）`}
              </button>
            </div>
          </div>
        </div>
      ) : null}

    </section>
  );
}

export function RetrievalTester({ token, kbId }: ModuleProps) {
  const [query, setQuery] = useState('');
  const [mode, setMode] = useState<SearchMode>('hybrid');
  const [topK, setTopK] = useState(10);
  const [useGraph, setUseGraph] = useState(false);
  const [useReranker, setUseReranker] = useState(true);
  const [fusionStrategy, setFusionStrategy] = useState<SearchFusionStrategy>('cross_encoder');
  const [rerankTopK, setRerankTopK] = useState(50);
  const [samples, setSamples] = useState<string[]>([]);
  const [result, setResult] = useState<SearchResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [generating, setGenerating] = useState(false);
  const [error, setError] = useState('');
  const importRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    void fetchSampleQuestions(token, kbId).then(setSamples).catch(() => setSamples([]));
  }, [kbId, token]);

  const submit = async () => {
    if (!query.trim()) return;
    setLoading(true);
    setError('');
    try {
      setResult(await testKnowledgeSearch(token, kbId, {
        query: query.trim(),
        mode,
        final_top_k: topK,
        recall_top_k: Math.max(topK * 5, 20),
        bm25_top_k: Math.max(topK * 5, 20),
        use_reranker: useReranker,
        use_graph_retrieval: useGraph,
        graph_top_k: Math.max(topK * 2, 10),
        fusion_strategy: fusionStrategy,
        rerank_top_k: rerankTopK,
      }));
    } catch (err) {
      setError(errorMessage(err, '检索失败'));
    } finally {
      setLoading(false);
    }
  };

  const generate = async () => {
    setGenerating(true);
    setError('');
    try {
      setSamples(await generateSampleQuestions(token, kbId, 5));
    } catch (err) {
      setError(errorMessage(err, '生成示例问题失败'));
    } finally {
      setGenerating(false);
    }
  };

  return (
    <section className="kb-workspace" aria-label="检索测试">
      <div className="kb-search-test-form">
        <div className="kb-search-input-row">
          <Search size={17} />
          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter') void submit();
            }}
            placeholder="输入检索问题"
            aria-label="输入检索问题"
          />
          <button className="kb-primary-button" type="button" disabled={loading || !query.trim()} onClick={() => void submit()}>
            <Search size={15} /> {loading ? '检索中...' : '检索'}
          </button>
        </div>
        <div className="kb-filter-grid">
          <label>
            <span>检索模式</span>
            <select value={mode} onChange={(event) => setMode(event.target.value as SearchMode)}>
              <option value="hybrid">混合</option>
              <option value="vector">向量</option>
              <option value="keyword">关键词</option>
            </select>
          </label>
          <label>
            <span>候选条数（Top K）</span>
            <input type="number" min={1} max={50} value={topK} onChange={(event) => setTopK(Number(event.target.value) || 10)} />
          </label>
          <label>
            <span>融合策略</span>
            <select
              value={fusionStrategy}
              onChange={(event) => setFusionStrategy(event.target.value as SearchFusionStrategy)}
            >
              <option value="cross_encoder">交叉编码器（Cross Encoder）</option>
              <option value="rrf">倒数排名融合（RRF）</option>
            </select>
          </label>
          <label>
            <span>重排候选数</span>
            <input
              type="number"
              min={5}
              max={100}
              value={rerankTopK}
              onChange={(event) => setRerankTopK(Number(event.target.value) || 50)}
            />
          </label>
          <label className="kb-switch-row">
            <input type="checkbox" checked={useGraph} onChange={(event) => setUseGraph(event.target.checked)} />
            <span>图谱扩展</span>
          </label>
          <label className="kb-switch-row">
            <input type="checkbox" checked={useReranker} onChange={(event) => setUseReranker(event.target.checked)} />
            <span>重排（Rerank）</span>
          </label>
        </div>
      </div>

      <div className="kb-sample-row">
        {samples.map((sample) => (
          <button key={sample} type="button" onClick={() => setQuery(sample)}>{sample}</button>
        ))}
        <button type="button" disabled={generating} onClick={() => importRef.current?.click()}>
          <RefreshCw size={13} /> {generating ? '生成中...' : '生成示例'}
        </button>
        <input ref={importRef} type="file" accept=".json,.jsonl" hidden onChange={(event) => {
          const file = event.target.files?.[0];
          if (file) void file.text().then((content) => {
            const parsed = JSON.parse(content);
            const questions = Array.isArray(parsed) ? parsed : parsed.questions || [];
            setSamples(questions.map(String).slice(0, 20));
          }).catch(() => setError('示例问题文件格式错误'));
          event.target.value = '';
        }} />
      </div>

      <Notice error={error} />
      {result ? (
        <>
          <div className="kb-metric-grid">
            <div><span>召回数量</span><strong>{result.total}</strong></div>
            <div>
              <span>权限范围</span>
              <strong>
                {Array.isArray(result.debug.permission_levels)
                  ? result.debug.permission_levels.join(', ') || 'admin'
                  : 'admin'}
              </strong>
            </div>
            <div><span>图谱命中</span><strong>{String(result.debug.graph_hits ?? 0)}</strong></div>
            <div><span>三元组候选</span><strong>{String(result.debug.graph_triple_hits ?? 0)}</strong></div>
            <div><span>交叉验证</span><strong>{String(result.debug.cross_validated_graph_hits ?? 0)}</strong></div>
            <div><span>图谱单路</span><strong>{String(result.debug.graph_only_hits ?? 0)}</strong></div>
            <div><span>图谱冲突</span><strong>{String(result.debug.conflicting_graph_hits ?? 0)}</strong></div>
            <div><span>融合策略</span><strong>{String(result.debug.fusion_strategy ?? fusionStrategy)}</strong></div>
            <div><span>模式</span><strong>{result.mode}</strong></div>
          </div>
          <div className="kb-result-list">
            {result.results.map((hit, index) => (
              <article key={hit.triple_id || hit.chunk_id} className="kb-result-card">
                <header>
                  <span>#{index + 1}</span>
                  <strong>
                    {hit.candidate_type === 'graph_triple'
                      ? '图谱三元组'
                      : String(hit.metadata.title || hit.metadata.source_file || hit.document_id)}
                  </strong>
                  <b>{hit.score.toFixed(4)}</b>
                </header>
                <p>{hit.content}</p>
                <footer>
                  {hit.sources.map((source) => <StatusPill key={source} value="running" label={source} />)}
                  {hit.vector_score ? <span>向量 {hit.vector_score.toFixed(3)}</span> : null}
                  {hit.keyword_score ? <span>关键词 {hit.keyword_score.toFixed(3)}</span> : null}
                  {hit.graph_score ? <span>图谱 {hit.graph_score.toFixed(3)}</span> : null}
                  {hit.rerank_score ? <span>Rerank {hit.rerank_score.toFixed(3)}</span> : null}
                  {hit.candidate_type === 'graph_triple' ? <span>三元组 {hit.triple_id}</span> : null}
                  {hit.graph_confidence != null ? <span>置信度 {hit.graph_confidence.toFixed(3)}</span> : null}
                  {hit.corroboration_score != null ? <span>交叉验证 {hit.corroboration_score.toFixed(2)}</span> : null}
                  {hit.corroboration_basis ? <span>{hit.corroboration_basis === 'exact_chunk' ? '同chunk证据' : hit.corroboration_basis === 'same_document' ? '同文档证据' : '单路证据'}</span> : null}
                  {hit.graph_has_conflict ? <span>图谱冲突</span> : null}
                </footer>
              </article>
            ))}
          </div>
        </>
      ) : !loading ? <EmptyState title="暂无检索结果" /> : null}
    </section>
  );
}

/** 全量分页载荷（轻量：无 attributes/content）→ cosmos 画布输入 */
function fullToGraphData(nodes: GraphFullNode[], edges: GraphFullEdge[]): GraphDataInput {
  return {
    nodes: nodes.map((node) => ({
      id: node.entity_id,
      name: node.name,
      type: node.label ? zhEntityType(node.label) : '实体',
      properties: { aliases: node.aliases },
      original: node,
    })),
    edges: edges.map((edge) => ({
      id: edge.triple_id,
      source_id: edge.source_entity_id,
      target_id: edge.target_entity_id,
      type: edge.relation_type ?? '相关',
      properties: { claim_type: edge.claim_type, review_status: edge.review_status },
      original: edge,
    })),
  };
}

export function KnowledgeGraphView({ token, kbId }: ModuleProps) {
  const [stats, setStats] = useState<GraphStats | null>(null);
  const [subgraph, setSubgraph] = useState<GraphSubgraph | null>(null);


  const [overview, setOverview] = useState<GraphOverview | null>(null);
  const [viewMode, setViewMode] = useState<'graph' | 'overview' | 'component' | 'full' | 'neighbors'>('graph');
  const [componentEntry, setComponentEntry] = useState('');
  const [keyword, setKeyword] = useState('');
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [success, setSuccess] = useState('');
  const [buildStatus, setBuildStatus] = useState<Record<string, unknown>>({});
  const [showBuildPanel, setShowBuildPanel] = useState(false);
  const [showFailedChunks, setShowFailedChunks] = useState(false);
  const [failedChunks, setFailedChunks] = useState<Array<Record<string, unknown>>>([]);
  const [showDocPicker, setShowDocPicker] = useState(false);
  const [buildableDocs, setBuildableDocs] = useState<BuildableDocument[]>([]);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [buildingDocIds, setBuildingDocIds] = useState<string[]>([]);
  const [detailItem, setDetailItem] = useState<GraphDetailItem | null>(null);
  const [detailType, setDetailType] = useState<'node' | 'edge' | null>(null);
  const [detailOpen, setDetailOpen] = useState(false);

  const [fullData, setFullData] = useState<GraphDataInput | null>(null);
  const [fullLoading, setFullLoading] = useState(false);
  const [fullProgress, setFullProgress] = useState({ nodes: 0, edges: 0 });

  const [focusTargetId, setFocusTargetId] = useState('');
  const graphRef = useRef<CosmosGraphCanvasHandle>(null);
  const loadSeq = useRef(0);

  const fullSeqRef = useRef(0);
  const aliveRef = useRef(true);

  const fullCacheRef = useRef<{ kbId: string; nodes: GraphFullNode[]; edges: GraphFullEdge[] } | null>(null);

  const neighborsOriginRef = useRef<{ mode: 'graph' | 'overview' | 'component' | 'full' | 'neighbors'; componentEntry: string }>({ mode: 'graph', componentEntry: '' });

  const viewModeRef = useRef<'graph' | 'overview' | 'component' | 'full' | 'neighbors'>('graph');

  useEffect(() => {
    viewModeRef.current = viewMode;
  }, [viewMode]);

  useEffect(() => {
    aliveRef.current = true;
    return () => {
      aliveRef.current = false;
      fullSeqRef.current += 1;
    };
  }, []);

  const enterComponent = useCallback(async (entityId: string) => {
    const seq = ++loadSeq.current;
    setLoading(true);
    setError('');
    setFocusTargetId('');
    try {
      const graph = await fetchGraphComponent(token, kbId, entityId);
      if (seq !== loadSeq.current) return;
      setSubgraph(graph);
      setViewMode('component');
      setComponentEntry(entityId);
    } catch (err) {
      if (seq === loadSeq.current) setError(errorMessage(err, '加载连通块失败'));
    } finally {
      if (seq === loadSeq.current) setLoading(false);
    }
  }, [kbId, token]);


  const loadFullGraph = useCallback(async (auto = false) => {
    if (!kbId || !token) return;
    const seq = ++fullSeqRef.current;
    setFullLoading(true);
    setFullProgress({ nodes: 0, edges: 0 });
    setError('');
    try {
      const { nodes, edges } = await fetchGraphFull(token, kbId, {
        admin: true,
        onProgress: (loaded) => {
          if (seq === fullSeqRef.current) setFullProgress(loaded);
        },
        isCancelled: () => !aliveRef.current || seq !== fullSeqRef.current,
      });
      if (!aliveRef.current || seq !== fullSeqRef.current) return;
      if (nodes.length === 0) {
        if (!auto) setError('该知识库暂无可见图谱数据');
        return;
      }

      fullCacheRef.current = { kbId, nodes, edges };
      if (auto && viewModeRef.current !== 'overview') return;
      setFullData(fullToGraphData(nodes, edges));
      setSubgraph(null);
      setViewMode('full');
      setComponentEntry('');
      setFocusTargetId('');
    } catch (err) {
      if (aliveRef.current && seq === fullSeqRef.current) {
        setError(errorMessage(err, '加载全量图谱失败'));
      }
    } finally {
      if (aliveRef.current && seq === fullSeqRef.current) setFullLoading(false);
    }
  }, [kbId, token]);

  const restoreFullMode = useCallback(() => {
    const cache = fullCacheRef.current;
    if (!cache || cache.kbId !== kbId) return false;
    setFullData(fullToGraphData(cache.nodes, cache.edges));
    setSubgraph(null);
    setViewMode('full');
    setComponentEntry('');
    setFocusTargetId('');
    return true;
  }, [kbId]);


  const focusEntityNeighborhood = useCallback(async (entityId: string, name?: string) => {
    if (!token) return;
    const seq = ++loadSeq.current;
    setBusy('search');
    setError('');
    try {
      const graph = await fetchGraphSubgraph(token, kbId, undefined, 2, entityId);
      if (seq !== loadSeq.current) return;
      setSubgraph(graph);
      setOverview(null);
      setFullData(null);
      setViewMode('graph');
      setComponentEntry('');
      setFocusTargetId(entityId);
      setSuccess(name ? `已定位实体：${name}` : '已定位实体');
    } catch (err) {
      if (seq === loadSeq.current) setError(errorMessage(err, '定位实体失败'));
    } finally {
      if (seq === loadSeq.current) {
        setBusy('');

        setLoading(false);
      }
    }
  }, [kbId, token]);


  const expandNeighbors = useCallback(
    async (entityId: string) => {
      if (!token) return;

      if (viewModeRef.current !== 'neighbors') {
        neighborsOriginRef.current = { mode: viewModeRef.current, componentEntry };
      }
      const seq = ++loadSeq.current;
      setBusy(`neighbors:${entityId}`);
      setError('');
      setSuccess('');
      try {
        const graph = await fetchGraphSubgraph(token, kbId, undefined, 1, entityId);
        if (seq !== loadSeq.current) return;
        setSubgraph(graph);
        setFullData(null);
        setViewMode('neighbors');
        setComponentEntry('');
        setFocusTargetId(entityId);

        setDetailOpen(false);
        setDetailItem(null);
        setDetailType(null);
      } catch (err) {
        if (seq === loadSeq.current) setError(errorMessage(err, '展开相邻节点失败'));
      } finally {
        if (seq === loadSeq.current) {
          setBusy('');
          setLoading(false);
        }
      }
    },
    [kbId, token, componentEntry],
  );


  const load = useCallback(async (options?: { keyword?: string }) => {
    const searchKeyword = (options?.keyword ?? '').trim();
    const seq = ++loadSeq.current;


    fullSeqRef.current += 1;
    if (fullCacheRef.current && fullCacheRef.current.kbId !== kbId) fullCacheRef.current = null;
    setFullLoading(false);
    setLoading(true);
    setError('');
    try {




      const [nextStats, graph, prefetchedOverview] = await Promise.all([
        fetchGraphStats(token, kbId),
        fetchGraphSubgraph(token, kbId, searchKeyword || undefined),
        searchKeyword ? Promise.resolve(null) : fetchGraphOverview(token, kbId).catch(() => null),
      ]);
      if (seq !== loadSeq.current) return;
      setStats(nextStats);


      const oversized = graph.truncated || graph.nodes.length > getMaxRenderNodes();
      if (!oversized) {
        setSubgraph(graph);
        setOverview(null);
        setFullData(null);
        setViewMode('graph');
        setComponentEntry('');

        setFocusTargetId(searchKeyword && graph.nodes.length > 0 ? graph.nodes[0].entity_id : '');
        return;
      }

      if (searchKeyword) {
        if (graph.nodes.length === 0) {
          setError('未找到匹配的实体');
          return;
        }
        await focusEntityNeighborhood(graph.nodes[0].entity_id, graph.nodes[0].name);
        return;
      }
      const overviewData = prefetchedOverview ?? (await fetchGraphOverview(token, kbId));
      if (seq !== loadSeq.current) return;
      setSubgraph(null);
      setOverview(overviewData);
      setViewMode('overview');
      setComponentEntry('');
      if (isDesktopGraphDevice()) void loadFullGraph(true);
    } catch (err) {
      if (seq === loadSeq.current) setError(errorMessage(err, '加载图谱失败'));
    } finally {
      if (seq === loadSeq.current) setLoading(false);
    }
  }, [focusEntityNeighborhood, kbId, token, loadFullGraph]);

  useEffect(() => {
    const timer = window.setTimeout(() => void load(), 0);
    return () => window.clearTimeout(timer);
  }, [load]);

  const buildStartedRef = useRef(false);

  const loadBuildStatus = useCallback(async () => {
    try {
      const status = await fetchGraphBuildStatus(token, kbId);
      setBuildStatus(status);


      if (buildStartedRef.current) {
        const statusVec = (status?.vector_status as Record<string, Record<string, number>> | undefined) ?? {};

        const statusOutstanding = ['pending', 'processing'].reduce(
          (sum, key) => sum + Number(statusVec.entities?.[key] ?? 0) + Number(statusVec.triples?.[key] ?? 0),
          0,
        );
        const statusDocs = (status?.documents as Array<{ has_build_task?: boolean }> | undefined) ?? [];
        const statusHasActiveTask = (
          statusDocs.some((doc) => doc.has_build_task === true)
          || Boolean(status?.active_vector_task)
        );
        if (
          Number(status?.pending_chunks ?? 0) === 0
          && statusOutstanding === 0
          && !statusHasActiveTask
        ) {
          buildStartedRef.current = false;
          setBuildingDocIds([]);
          setSuccess('图谱任务已结束，请手动刷新图谱查看最新数据');
        }
      }
    } catch {

    }
  }, [kbId, token]);

  useEffect(() => {
    const initial = window.setTimeout(() => void loadBuildStatus(), 0);
    const timer = window.setInterval(() => void loadBuildStatus(), 5000);
    return () => {
      window.clearTimeout(initial);
      window.clearInterval(timer);
    };
  }, [loadBuildStatus]);

  const action = async (name: string, task: () => Promise<unknown>, message: string) => {
    setBusy(name);
    setError('');
    setSuccess('');
    try {
      await task();

      fullCacheRef.current = null;
      setSuccess(message);
      await loadBuildStatus();
    } catch (err) {
      setError(errorMessage(err, '图谱操作失败'));
    } finally {
      setBusy('');
    }
  };

  const graphData = useMemo<GraphDataInput>(() => {

    if (viewMode === 'full') return fullData ?? { nodes: [], edges: [] };


    if (viewMode === 'overview') {
      const nodes = (overview?.nodes ?? []).map((node) => ({
        id: node.entity_id,
        name: node.name,
        type: node.label ? zhEntityType(node.label) : '实体',
        degree: node.degree ?? 0,
        weight: node.component_size,
        properties: {
          aliases: node.aliases,
          attributes: node.attributes,
          review_status: node.review_status,
          component_size: node.component_size,
          component_edges: node.component_edges,
        },
        original: node,
      }));
      return { nodes, edges: [] };
    }
    const nodes = (subgraph?.nodes ?? []).map((node) => ({
      id: node.entity_id,
      name: node.name,
      type: node.label ? zhEntityType(node.label) : '实体',

      degree: node.degree,
      properties: { aliases: node.aliases, attributes: node.attributes, review_status: node.review_status },
      original: node,
    }));
    const edges = (subgraph?.edges ?? []).map((edge) => ({
      id: edge.triple_id,
      source_id: edge.source_entity_id,
      target_id: edge.target_entity_id,
      type: edge.relation_type ?? '相关',
      properties: { content: edge.content, claim_type: edge.claim_type, review_status: edge.review_status },
      original: edge,
    }));
    return { nodes, edges };
  }, [overview, subgraph, viewMode, fullData]);

  const highlightKeywords = useMemo(() => (keyword.trim() ? [keyword.trim()] : []), [keyword]);

  const vectorCounts = (buildStatus?.vector_status as Record<string, Record<string, number>> | undefined) ?? {};
  const vectorPending = ['pending', 'processing', 'failed'].reduce(
    (sum, key) => sum + Number(vectorCounts.entities?.[key] ?? 0) + Number(vectorCounts.triples?.[key] ?? 0),
    0,
  );
  const vectorProg = (buildStatus?.vector_progress as { total: number; indexed: number; pending: number; failed: number; progress: number } | undefined) ?? undefined;
  const vectorProgressPct = Number(vectorProg?.progress ?? 0);
  const vectorFailed = Number(vectorProg?.failed ?? 0);
  const vectorFailedPct = vectorProg && Number(vectorProg.total) > 0 ? Math.round((Number(vectorProg.failed) / Number(vectorProg.total)) * 100) : 0;
  const vectorProcessing = Number(vectorCounts.entities?.processing ?? 0) + Number(vectorCounts.triples?.processing ?? 0);
  const vectorTaskActive = Boolean(buildStatus?.active_vector_task) || vectorProcessing > 0;
  const eligibleChunks = Number(buildStatus?.eligible_chunks ?? 0);
  const pendingChunks = Number(buildStatus?.pending_chunks ?? 0);
  const extractionFailed = Number(buildStatus?.extraction_failed ?? 0);
  const progress = Number(buildStatus?.progress ?? 0);
  const isBuildActive = busy === 'build' || busy === 'vector' || busy === 'reconcile';
  const indexDotStatus = isBuildActive
    ? 'active'
    : pendingChunks > 0 || vectorPending > 0
      ? 'pending'
      : 'complete';


  const handleNodeClick = (nodeData: unknown) => {
    const g6Node = nodeData as { id?: string; data?: { label?: string; original?: unknown } };
    setDetailItem({ id: g6Node?.id ?? '', data: { label: g6Node?.data?.label, original: g6Node?.data?.original } });
    setDetailType('node');
    setDetailOpen(true);
  };


  const handleNodeDblClick = (nodeData: unknown) => {
    const g6Node = nodeData as { id?: string };
    if ((viewMode === 'overview' || (viewMode === 'graph' && subgraph?.truncated)) && g6Node?.id) {
      void enterComponent(g6Node.id);
      return;
    }
    if (viewMode === 'neighbors' && g6Node?.id) {
      void expandNeighbors(g6Node.id);
      return;
    }
    if (g6Node?.id) graphRef.current?.focusNode(g6Node.id);
  };


  const backFromNeighbors = () => {
    setDetailOpen(false);
    setDetailItem(null);
    setDetailType(null);
    graphRef.current?.clearFocus();
    setFocusTargetId('');
    const origin = neighborsOriginRef.current;
    if (origin.mode === 'full' && restoreFullMode()) return;
    if (origin.mode === 'component' && origin.componentEntry) {
      void enterComponent(origin.componentEntry);
      return;
    }
    if (overview) {
      setSubgraph(null);
      setViewMode('overview');
      return;
    }
    void load();
  };

  const backFromComponent = () => {
    setDetailOpen(false);
    setDetailItem(null);
    setDetailType(null);
    graphRef.current?.clearFocus();
    setComponentEntry('');
    setFocusTargetId('');
    if (overview) {
      setSubgraph(null);
      setViewMode('overview');
      return;
    }
    void load();
  };

  const exitFullMode = () => {
    fullSeqRef.current += 1;
    setFullLoading(false);
    setFocusTargetId('');
    setDetailOpen(false);
    setDetailItem(null);
    setDetailType(null);
    graphRef.current?.clearFocus();
    setFullData(null);
    if (overview) {
      setSubgraph(null);
      setViewMode('overview');
      return;
    }
    void load();
  };


  const handleSuggestSelect = useCallback(
    (item: GraphSuggestItem) => {
      setError('');
      setSuccess('');
      if (viewMode === 'neighbors') {
        void expandNeighbors(item.entity_id);
        return;
      }

      if (graphData.nodes.some((node) => node.id === item.entity_id)) {
        setFocusTargetId(item.entity_id);
        graphRef.current?.focusNode(item.entity_id);
        setSuccess(`已定位实体：${item.name}`);
        return;
      }

      void focusEntityNeighborhood(item.entity_id, item.name);
    },
    [viewMode, graphData, expandNeighbors, focusEntityNeighborhood],
  );

  const runFullSearch = useCallback(async () => {
    const q = keyword.trim();
    if (!q || !token) return;
    setBusy('search');
    setError('');
    try {
      const suggest = await fetchAdminGraphSuggest(token, q, kbId, 5).catch(() => [] as GraphSuggestItem[]);
      const hit = suggest.find((item) => item.entity_id);
      const node = hit ? (fullData?.nodes ?? []).find((n) => n.id === hit.entity_id) : undefined;
      if (node) {
        setFocusTargetId(node.id);
        graphRef.current?.focusNode(node.id);
        setSuccess(`已定位实体：${node.name}`);
        return;
      }
      setSuccess('未找到匹配的实体');
    } finally {
      setBusy('');
    }
  }, [keyword, token, kbId, fullData]);

  const cleanupIsolated = async () => {
    const deletable = Number(overview?.totals?.isolated_deletable ?? 0);
    if (deletable <= 0) return;
    if (!window.confirm(`将物理删除 ${deletable} 个孤立实体（无任何关系的实体）。该操作不可恢复，导入的只读实体与待审核关系引用的实体会自动跳过。确认删除？`)) return;
    setBusy('isolated');
    setError('');
    setSuccess('');
    try {
      const result = await deleteGraphIsolatedEntities(token, kbId);
      const deleted = Number(result?.deleted_entities ?? 0);
      const skipped = Number(result?.skipped ?? 0);
      setSuccess(deleted > 0
        ? `已删除 ${deleted} 个孤立实体${skipped > 0 ? `，跳过 ${skipped} 个（导入或被待审核关系引用）` : ''}`
        : '没有可删除的孤立实体');
      await load();
    } catch (err) {
      setError(errorMessage(err, '清理孤立实体失败'));
    } finally {
      setBusy('');
    }
  };

  const handleEdgeClick = (edgeData: unknown) => {
    const g6Edge = edgeData as { id?: string; data?: { label?: string; original?: unknown } };
    setDetailItem({ id: g6Edge?.id ?? '', data: { label: g6Edge?.data?.label, original: g6Edge?.data?.original } });
    setDetailType('edge');
    setDetailOpen(true);
  };

  const handleCanvasClick = () => {
    setDetailOpen(false);
    setDetailItem(null);
    setDetailType(null);
    graphRef.current?.clearFocus();
  };

  const loadEdgeDetail = useCallback(
    async (tripleId: string) => {
      try {
        const detail = await fetchGraphTripleDetail(token, kbId, tripleId);
        return detail as unknown as Record<string, unknown>;
      } catch {
        return null;
      }
    },
    [kbId, token],
  );

  const startGraphBuild = async () => {
    setBusy('pick');
    setError('');
    setSuccess('');
    try {
      const docs = await fetchBuildableDocuments(token, kbId);
      if (docs.length === 0) {
        setError('没有可构建的文档：请先上传、解析并审核文档，且分块开启图谱（kg_enabled）。');
        return;
      }
      setBuildableDocs(docs);
      setSelectedDocIds(docs.map((doc) => doc.document_id));
      setShowDocPicker(true);
    } catch (err) {
      setError(errorMessage(err, '加载可构建文档失败'));
    } finally {
      setBusy('');
    }
  };

  const doBuild = async (documentIds: string[]) => {
    if (documentIds.length === 0) {
      setError('请至少选择一个文档');
      return;
    }
    setShowDocPicker(false);
    setBusy('build');
    setError('');
    setSuccess('');
    try {
      const result = (await extractKnowledgeGraph(token, kbId, documentIds)) as {
        queued_count?: number;
        status?: string;
        message?: string;
      };
      if ((result?.queued_count ?? 0) === 0) {
        setError(result?.message || '没有可构建的文档：请先上传、解析并审核文档，且分块开启图谱（kg_enabled）。');
        return;
      }
      buildStartedRef.current = true;
      setBuildingDocIds(documentIds);
      setSuccess(`已提交 ${result.queued_count} 个文档的图谱构建`);
      await loadBuildStatus();
    } catch (err) {
      setError(errorMessage(err, '提交图谱构建任务失败'));
    } finally {
      setBusy('');
    }
  };
  const startVectorIndex = async () => {
    setBusy('vector');
    setError('');
    setSuccess('');
    try {
      const result = (await queueGraphVectorIndex(token, kbId)) as {
        status?: string;
        message?: string;
      };
      if (result?.status === 'empty') {
        setError(result?.message || '知识库没有自有图谱数据，无法构建向量索引。导入的文件图谱数据随源库同步。');
      } else {
        setSuccess('向量索引任务已提交');
        await loadBuildStatus();
      }
    } catch (err) {
      setError(errorMessage(err, '向量索引失败'));
    } finally {
      setBusy('');
    }
  };
  const reconcileGraph = () => action('reconcile', () => reconcileKnowledgeGraph(token, kbId), '图谱对账完成');

  const resetGraph = async () => {
    if (!window.confirm('清空并重建图谱？将删除该知识库已构建的图谱与向量，重置抽取状态，需重新构建。导入的文件图谱数据不受影响。')) return;
    setBusy('reset');
    setError('');
    setSuccess('');
    try {
      const result = (await resetKnowledgeGraph(token, kbId)) as {
        preserved_imported_entities?: number;
        preserved_imported_triples?: number;
      };
      const preservedEnt = Number(result?.preserved_imported_entities ?? 0);
      const preservedTri = Number(result?.preserved_imported_triples ?? 0);
      if (preservedEnt > 0 || preservedTri > 0) {
        setSuccess(`图谱已重置（保留导入实体 ${preservedEnt}、关系 ${preservedTri}）`);
      } else {
        setSuccess('图谱已重置');
      }
      buildStartedRef.current = false;
      setBuildingDocIds([]);
      setSubgraph(null);
      setOverview(null);
      setFullData(null);

      fullCacheRef.current = null;
      setFullLoading(false);
      fullSeqRef.current += 1;
      setViewMode('graph');
      setComponentEntry('');
      setFocusTargetId('');
      graphRef.current?.clearFocus();
      await loadBuildStatus();
    } catch (err) {
      setError(errorMessage(err, '图谱重置失败'));
    } finally {
      setBusy('');
    }
  };

  const openFailedChunks = async () => {
    setShowFailedChunks(true);
    setError('');
    try {
      const payload = await fetchGraphFailedChunks(token, kbId, 1, 20);
      setFailedChunks(payload.chunks || []);
    } catch (err) {
      setError(errorMessage(err, '加载失败 chunk 失败'));
    }
  };

  return (
    <section className="kb-workspace" aria-label="知识图谱">
      <div className="kb-workspace-toolbar">
        {viewMode === 'component' ? (
          <button
            type="button"
            className="kb-icon-btn"
            title={overview ? '返回连通块总览' : '返回完整图谱'}
            aria-label={overview ? '返回连通块总览' : '返回完整图谱'}
            disabled={!!busy}
            onClick={backFromComponent}
          >
            <ChevronLeft size={15} />
            {overview ? '总览' : '返回全图'}
          </button>
        ) : null}
        {viewMode === 'full' ? (
          <button
            type="button"
            className="kb-icon-btn"
            title="退出全量模式"
            aria-label="退出全量模式"
            disabled={fullLoading}
            onClick={exitFullMode}
          >
            <ChevronLeft size={15} />
            退出全量
          </button>
        ) : null}
        <GraphSearchBox
          value={keyword}
          onChange={setKeyword}
          fetchSuggest={(q) => (token ? fetchAdminGraphSuggest(token, q, kbId) : Promise.resolve([]))}
          onSelect={handleSuggestSelect}
          onSearch={() => {
            if (viewMode === 'full') void runFullSearch();
            else void load({ keyword });
          }}
          placeholder={viewMode === 'full' ? '搜索实体，选中或回车定位' : viewMode === 'graph' ? '搜索实体，回车执行' : '搜索实体，选中或回车定位'}
          searching={busy === 'search'}
        />
        {/* 桌面端全量入口：GPU 渲染整库图谱（万级实体）；移动端保持连通块总览导航 */}
        {isDesktopGraphDevice() && viewMode !== 'full' ? (
          <button
            type="button"
            className="kb-icon-btn"
            title="GPU 全量渲染整库图谱"
            aria-label="全量图谱"
            disabled={!!busy || fullLoading}
            onClick={() => {

              if (restoreFullMode()) return;
              void loadFullGraph();
            }}
          >
            <Layers size={15} />
            全量图谱
          </button>
        ) : null}
        <button
          type="button"
          className="kb-icon-btn"
          title="刷新图谱"
          disabled={!!busy || fullLoading}
          onClick={() => {

            setKeyword('');
            setFocusTargetId('');
            if (viewMode === 'component' && componentEntry) void enterComponent(componentEntry);
            else if (viewMode === 'full') void loadFullGraph();
            else void load();
          }}
        >
          <RefreshCw size={15} className={loading || fullLoading ? 'spin' : ''} />
        </button>
        <button
          type="button"
          className="kb-graph-index-btn"
          title="索引管理"
          aria-label="索引管理"
          onClick={() => setShowBuildPanel((value) => !value)}
        >
          <Database size={16} />
          {pendingChunks > 0 || vectorPending > 0 ? (
            <span className="kb-graph-index-label">{pendingChunks + vectorPending} 待处理</span>
          ) : null}
          {indexDotStatus ? <span className={`kb-graph-status-dot ${indexDotStatus}`} /> : null}
        </button>
      </div>

      <Notice error={error} success={success} />

      {showBuildPanel ? (
        <div className="kb-graph-build-panel" role="region" aria-label="索引管理">
          <div className="kb-graph-build-panel-head">
            <strong><Database size={15} /> 索引管理</strong>
            <span>待抽取 {pendingChunks} · 抽取失败 {extractionFailed} · 待索引 {vectorPending}</span>
          </div>
          {progress > 0 ? (
            <div className="kb-graph-progress">
              <div className="kb-graph-progress-bar"><span style={{ width: `${progress}%` }} /></div>
              <span>{progress}%</span>
            </div>
          ) : null}
          {vectorProg && Number(vectorProg.total) > 0 && (Number(vectorProg.pending) > 0 || vectorFailed > 0) ? (
            <div className="kb-graph-progress-card">
              <div className="kb-graph-progress-head">
                <strong><Database size={15} /> 向量索引进度</strong>
                <span>{Number(vectorProg.pending) > 0 ? (vectorTaskActive ? '索引中' : '待索引') : '部分失败'}{vectorFailed > 0 ? ` · 失败 ${vectorFailed}` : ''}</span>
              </div>
              <div className="kb-graph-progress">
                <div className="kb-graph-progress-bar">
                  <span className="kb-graph-progress-bar-done" style={{ width: `${vectorProgressPct}%` }} />
                  {vectorFailed > 0 ? (
                    <span className="kb-graph-progress-bar-failed" style={{ width: `${vectorFailedPct}%` }} />
                  ) : null}
                </div>
                <span className="kb-graph-progress-pct">{vectorProgressPct}%</span>
              </div>
            </div>
          ) : null}
          {(() => {
            const allDocs = (buildStatus?.documents as Array<{ document_id: string; title: string; total_chunks: number; structured_chunks: number; pending_chunks: number; failed_chunks: number; progress: number; has_build_task?: boolean }> | undefined) ?? [];

            const isDocBuilding = (doc: { pending_chunks: number; has_build_task?: boolean }) =>
              doc.has_build_task === true;
            const buildingDocs = buildingDocIds.length > 0
              ? allDocs.filter((doc) => buildingDocIds.includes(doc.document_id) && isDocBuilding(doc))
              : allDocs.filter(isDocBuilding);
            const buildingIds = new Set(buildingDocs.map((doc) => doc.document_id));


            const failedDocs = allDocs.filter((doc) => !buildingIds.has(doc.document_id) && doc.failed_chunks > 0);
            const progressDocs = [...buildingDocs, ...failedDocs];
            const show = progressDocs.length > 0;
            if (!show) return null;
            const hasActiveTask = progressDocs.some((doc) => doc.has_build_task === true);
            const hasPending = progressDocs.some((doc) => doc.pending_chunks > 0);
            const hasFailed = progressDocs.some((doc) => doc.failed_chunks > 0);
            return (
              <div className="kb-graph-progress-card">
                <div className="kb-graph-progress-head">
                  <strong><Database size={15} /> 图谱构建进度</strong>
                  <span>{hasActiveTask ? (hasPending ? '构建中' : '向量投影中') : hasFailed ? '部分失败' : '构建完成'}{extractionFailed > 0 ? ` · 失败 ${extractionFailed}` : ''}</span>
                </div>
                {progressDocs.map((doc) => {
                  const failedPct = doc.total_chunks > 0 ? Math.round((doc.failed_chunks / doc.total_chunks) * 100) : 0;
                  return (
                    <div key={doc.document_id} className="kb-graph-progress-doc">
                      <div className="kb-graph-progress-doc-head">
                        <span className="kb-graph-progress-doc-title">{doc.title || doc.document_id}</span>
                        <span className="kb-graph-progress-doc-meta">
                          {doc.structured_chunks}/{doc.total_chunks} 分块
                          {doc.failed_chunks > 0 ? ` · 失败 ${doc.failed_chunks}` : ''}
                          {doc.pending_chunks > 0 ? ` · 剩余 ${doc.pending_chunks}` : ''}
                        </span>
                      </div>
                      <div className="kb-graph-progress">
                        <div className="kb-graph-progress-bar">
                          <span className="kb-graph-progress-bar-done" style={{ width: `${doc.progress}%` }} />
                          {doc.failed_chunks > 0 ? (
                            <span className="kb-graph-progress-bar-failed" style={{ width: `${failedPct}%` }} />
                          ) : null}
                        </div>
                        <span className="kb-graph-progress-pct">{doc.progress}%</span>
                      </div>
                    </div>
                  );
                })}
              </div>
            );
          })()}
<div className="kb-graph-build-actions">
            <button type="button" disabled={!!busy} onClick={startGraphBuild}>
              <Play size={14} /> 开始构建
            </button>
            <button type="button" disabled={!!busy} onClick={startVectorIndex}>
              <Database size={14} /> 向量索引
            </button>
            <button type="button" disabled={!!busy} onClick={reconcileGraph}>
              <RefreshCw size={14} /> 对账
            </button>
            <button type="button" disabled={!!busy || extractionFailed === 0} onClick={openFailedChunks}>
              <GitBranch size={14} /> 失败样例
            </button>
            <button type="button" className="danger" disabled={!!busy} onClick={resetGraph}>
              <Trash2 size={14} /> 重置
            </button>
          </div>
        </div>
      ) : null}



      <div className="kb-metric-grid">
        <div>
          <span>实体</span>
          <strong>{stats?.entities ?? 0}</strong>
          {Number(stats?.imported_entities ?? 0) > 0 ? (
            <small className="kb-metric-imported">含导入 {stats?.imported_entities}</small>
          ) : null}
        </div>
        <div>
          <span>关系</span>
          <strong>{stats?.triples ?? 0}</strong>
          {Number(stats?.imported_triples ?? 0) > 0 ? (
            <small className="kb-metric-imported">含导入 {stats?.imported_triples}</small>
          ) : null}
        </div>
        <div><span>待抽取</span><strong>{pendingChunks}</strong></div>
        <div><span>待索引</span><strong>{vectorPending}</strong></div>
      </div>

      

      {eligibleChunks === 0 ? (
        <div className="kb-graph-hint">
          该知识库暂无可用内容：请先上传并解析文献、审核通过文档，且分块开启「图谱」后，再点击「开始构建」。
        </div>
      ) : null}

      {Number(stats?.imported_entities ?? 0) > 0 || Number(stats?.imported_triples ?? 0) > 0 ? (
        <div className="kb-graph-hint">
          当前知识库包含从系统知识库导入的图谱数据（实体 {stats?.imported_entities ?? 0}、关系 {stats?.imported_triples ?? 0}）。导入的图谱为只读引用，仅随源库同步或移除引用更新，不能在目标库单独构建或重置。
        </div>
      ) : null}

      {viewMode === 'overview' && overview ? (
        <div className="kb-graph-hint">
          图谱规模较大（{overview.totals.entities} 个实体 / {overview.totals.triples} 条关系 / {overview.totals.components} 个连通块），已按连通块总览展示：
          单击入口节点查看详情，双击进入其所在连通块（超大块展示以该实体为中心的重要局部）。
          {isDesktopGraphDevice() && fullLoading ? ' 桌面端正在后台加载全量图谱，完成后自动切换为整库 GPU 渲染。' : ''}
          {overview.totals.isolated > 0 ? (
            <>
              {' '}检测到 {overview.totals.isolated} 个孤立实体（无任何关系）
              {Number(overview.totals.isolated_deletable ?? 0) > 0 ? (
                <button
                  type="button"
                  className="kb-graph-isolated-clean"
                  disabled={!!busy}
                  onClick={() => void cleanupIsolated()}
                >
                  <Trash2 size={13} /> 清理孤立实体（{overview.totals.isolated_deletable}）
                </button>
              ) : (
                '，均不可删除（导入只读或被待审核关系引用）'
              )}
            </>
          ) : null}
          {overview.truncated ? ` 入口数量较多，所有连通块的代表节点均已展示，超大块的补充入口仅保留部分。` : ''}
        </div>
      ) : null}

      {viewMode === 'full' && !fullLoading ? (
        <div className="kb-graph-hint">
          全量模式（GPU 渲染）：整库 {graphData.nodes.length} 实体 / {graphData.edges.length} 关系。
          悬停查看名称，点击节点查看详情并显示其直接相连的关系线与节点名称，双击居中放大；可在上方搜索框选中实体直接定位。
        </div>
      ) : null}

      {viewMode === 'component' && subgraph ? (
        <div className="kb-graph-hint">
          {subgraph.truncated ? (
            <>
              该连通块共 {subgraph.component_size ?? graphData.nodes.length} 个实体，规模超出单次渲染上限，
              当前展示其中连接最多的 {Math.min(graphData.nodes.length, getMaxRenderNodes())} 个实体 / {graphData.edges.length} 条关系。
              可点击实体后选择「展开邻居」继续探索，或使用上方搜索定位其他实体。
            </>
          ) : (
            <>
              该连通块共 {graphData.nodes.length} 个实体 / {graphData.edges.length} 条关系，点击节点后显示其直接相连的关系线与节点名称。
            </>
          )}
          {overview ? '点击「总览」返回入口节点视图。' : '点击「返回全图」回到完整图谱。'}
        </div>
      ) : null}

      {viewMode === 'graph' && subgraph?.truncated ? (
        <div className="kb-graph-hint">
          图谱规模较大，当前仅展示前 {Math.min(graphData.nodes.length, getMaxRenderNodes())} 个节点。可使用上方搜索定位实体，或双击节点进入其所在连通块。
        </div>
      ) : null}

      {viewMode === 'neighbors' ? (
        <div className="kb-graph-hint">
          已展开当前实体及其相邻实体（共 {graphData.nodes.length} 个实体 / {graphData.edges.length} 条关系）；
          点击节点查看详情，双击相邻节点可跳转展开其邻域。
          <button type="button" className="graph-notice-back" onClick={backFromNeighbors}>
            返回上一级
          </button>
        </div>
      ) : null}

      <div className="kb-graph-layout">
        <div className="kb-graph-canvas">
          {!subgraph && !fullData && viewMode !== 'overview' ? <EmptyState title="正在加载图谱..." /> : null}
          <Suspense fallback={null}>
            <CosmosGraphCanvas
              ref={graphRef}
              graphData={graphData}
              highlightKeywords={highlightKeywords}
              focusNodeId={viewMode === 'component' ? componentEntry : focusTargetId || undefined}
              focusFitToView={viewMode === 'component'}
              showAllNodeLabels={viewMode === 'neighbors'}
              showEdgeLabels={viewMode === 'neighbors'}
              layoutMode={viewMode === 'overview' ? 'radial' : 'auto'}
              totalNodes={
                viewMode === 'overview' && overview
                  ? overview.totals.entities
                  : viewMode === 'component' && subgraph?.truncated
                    ? subgraph.component_size
                    : undefined
              }
              totalEdges={viewMode === 'overview' && overview ? overview.totals.triples : undefined}
              onNodeClick={handleNodeClick}
              onNodeDblClick={handleNodeDblClick}
              onEdgeClick={handleEdgeClick}
              onCanvasClick={handleCanvasClick}
            />
          </Suspense>
          {/* 全量分页加载进度：覆盖在当前视图上方，完成后自动切换 */}
          {fullLoading ? (
            <div className="graph-fullprogress" role="status">
              <Loader2 className="spin" size={16} />
              <span>正在加载全量图谱：{fullProgress.nodes} 实体 / {fullProgress.edges} 关系</span>
            </div>
          ) : null}
        </div>
      </div>

      <GraphDetailPanel
        visible={detailOpen}
        type={detailType}
        item={detailItem}
        onClose={handleCanvasClick}
        onExpandNeighbors={(entityId) => void expandNeighbors(entityId)}
        loadEdgeDetail={loadEdgeDetail}
      />

      {showDocPicker ? (
        <div className="kb-modal-overlay" role="dialog" aria-modal="true" aria-label="选择要构建的文档">
          <div className="kb-modal">
            <div className="kb-modal-head">
              <h3>选择要构建的文档（{buildableDocs.length} 个可构建）</h3>
              <button type="button" className="kb-icon-btn" onClick={() => setShowDocPicker(false)} aria-label="关闭"><X size={16} /></button>
            </div>
            <div className="kb-modal-body">
              <div className="kb-doc-picker-actions">
                <button type="button" className="kb-text-btn" onClick={() => setSelectedDocIds(buildableDocs.map((doc) => doc.document_id))}>全选</button>
                <button type="button" className="kb-text-btn" onClick={() => setSelectedDocIds([])}>清空</button>
              </div>
              <div className="kb-doc-picker-list">
                {buildableDocs.map((doc) => {
                  const checked = selectedDocIds.includes(doc.document_id);
                  return (
                    <label key={doc.document_id} className={`kb-doc-picker-item${checked ? ' checked' : ''}`}>
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() =>
                          setSelectedDocIds((current) =>
                            checked
                              ? current.filter((id) => id !== doc.document_id)
                              : [...current, doc.document_id],
                          )
                        }
                      />
                      <span className="kb-doc-picker-title">{doc.title || doc.document_id}</span>
                      <span className="kb-doc-picker-count">{doc.pending_chunks} 分块</span>
                    </label>
                  );
                })}
              </div>
            </div>
            <div className="kb-modal-foot">
              <span className="kb-doc-picker-selected">已选 {selectedDocIds.length} 个文档</span>
              <button type="button" className="kb-primary-button" disabled={!!busy || selectedDocIds.length === 0} onClick={() => void doBuild(selectedDocIds)}>
                <Database size={14} /> 开始构建
              </button>
            </div>
          </div>
        </div>
      ) : null}

      {showFailedChunks ? (
        <div className="kb-modal-overlay" role="dialog" aria-modal="true" aria-label="抽取失败样例">
          <div className="kb-modal">
            <div className="kb-modal-head">
              <h3>抽取失败样例（{failedChunks.length}）</h3>
              <button type="button" className="kb-icon-btn" onClick={() => setShowFailedChunks(false)} aria-label="关闭"><X size={16} /></button>
            </div>
            <div className="kb-modal-body">
              {failedChunks.length === 0 ? <EmptyState title="暂无抽取失败的 chunk" /> : null}
              {failedChunks.map((chunk, index) => (
                <div key={String(chunk.chunk_id ?? index)} className="kb-failed-chunk">
                  <div className="kb-failed-chunk-meta">
                    <span>Chunk {Number(chunk.chunk_index ?? 0) + 1}</span>
                    <span>{String(chunk.document_id ?? '')}</span>
                    <span>尝试 {String(chunk.attempt_count ?? '-')} 次</span>
                  </div>
                  <pre>{String(chunk.last_error ?? '未知错误')}</pre>
                </div>
              ))}
            </div>
            <div className="kb-modal-foot">
              <button type="button" className="kb-primary-button" onClick={() => setShowFailedChunks(false)}>关闭</button>
            </div>
          </div>
        </div>
      ) : null}
    </section>
  );
}

const EVALUATION_METRIC_LABELS: Record<string, string> = {
  failed_items: '失败题目数',
  faithfulness: '忠实度',
  answer_relevancy: '回答相关性',
  context_precision: '上下文精确度',
  context_recall: '上下文召回率',
  answer_correctness: '答案正确性',
};

const EVALUATION_METRIC_HINTS: Record<string, string> = {
  failed_items: '评估过程中失败（未生成答案）的题目数',
  faithfulness: '生成答案与检索到证据的一致程度，越高越不编造',
  answer_relevancy: '生成答案与问题的相关程度',
  context_precision: '检索到的参考资料中，与问题相关内容的占比',
  context_recall: '标准答案的信息被检索结果覆盖的程度',
  answer_correctness: '生成答案与标准答案的一致程度',
};



const EVALUATION_METRIC_GROUPS: { title: string; keys: string[] }[] = [
  {
    title: 'ragas 质量评估',
    keys: [
      'answer_correctness',
      'faithfulness',
      'answer_relevancy',
      'context_precision',
      'context_recall',
    ],
  },
];


const LEGACY_METRIC_PATTERN = /^(recall@|f1@|graph_|material_type_|page_accuracy|citation_source_|review_workload)/;

const EVALUATION_STATUS_LABELS: Record<string, string> = {

  queued: '排队中',
  running: '评估中',
  completed: '已完成',
  failed: '评估失败',
  pending: '排队中',
  success: '成功',
  error: '错误',
  ready: '就绪',
  empty: '空数据集',
};

function evaluationStatusLabel(value: string): string {
  return EVALUATION_STATUS_LABELS[value] ?? value;
}

const EVALUATION_ITEM_STATUS_LABELS: Record<string, string> = {
  pending: '待处理',
  success: '成功',
  failed: '失败',
};

function evaluationItemStatusLabel(value: string): string {
  return EVALUATION_ITEM_STATUS_LABELS[value] ?? value;
}

const EVALUATION_ITEM_METRIC_KEYS = [
  'answer_correctness',
  'faithfulness',
  'answer_relevancy',
  'context_precision',
  'context_recall',
] as const;

function formatEvaluationMetricValue(value: unknown): string {
  if (value === null || value === undefined || value === '') return '未产生';
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(3) : '未产生';
}

function evaluationItemMetrics(item: Record<string, unknown>): [string, unknown][] {
  const metrics = item.metrics;
  if (!metrics || typeof metrics !== 'object' || Array.isArray(metrics)) return [];
  const values = metrics as Record<string, unknown>;
  const ragas = values.ragas && typeof values.ragas === 'object' && !Array.isArray(values.ragas)
    ? values.ragas as Record<string, unknown>
    : {};
  return EVALUATION_ITEM_METRIC_KEYS.map((key) => [
    key,
    key in ragas ? ragas[key] : values[key],
  ]);
}

function ragasOf(run: EvaluationRun): Record<string, number> | undefined {
  const metrics = run.metrics as Record<string, unknown> | null | undefined;
  const ragas = metrics?.ragas;
  return ragas && typeof ragas === 'object' ? (ragas as Record<string, number>) : undefined;
}

function ragasAverage(run: EvaluationRun): string {
  const ragas = ragasOf(run);
  if (!ragas) return '-';
  const values = Object.values(ragas).filter((value) => typeof value === 'number' && Number.isFinite(value));
  return values.length ? (values.reduce((a, b) => a + b, 0) / values.length).toFixed(3) : '-';
}

function ragasMetric(run: EvaluationRun, key: string): number | undefined {
  const value = ragasOf(run)?.[key];
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
}

export function EvaluationView({ token, kbId }: ModuleProps) {
  const [datasets, setDatasets] = useState<EvaluationDataset[]>([]);
  const [runs, setRuns] = useState<EvaluationRun[]>([]);
  const [selectedRun, setSelectedRun] = useState<EvaluationRun | null>(null);
  const [resultItems, setResultItems] = useState<Record<string, unknown>[]>([]);
  const [resultTotal, setResultTotal] = useState(0);
  const [name, setName] = useState('');
  const [count, setCount] = useState(10);
  const [maxChunks] = useState(60);
  const [selectedDataset, setSelectedDataset] = useState('');
  const [fileFor, setFileFor] = useState('');
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [success, setSuccess] = useState('');
  const fileRef = useRef<HTMLInputElement>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const [nextDatasets, nextRuns] = await Promise.all([
        fetchEvaluationDatasets(token, kbId),
        fetchEvaluationRuns(token, kbId),
      ]);
      setDatasets(nextDatasets);
      setRuns(nextRuns);
      setSelectedDataset((current) => (
        nextDatasets.some((dataset) => dataset.dataset_id === current) ? current : ''
      ));
    } catch (err) {
      setError(errorMessage(err, '加载评估数据失败'));
    } finally {
      setLoading(false);
    }
  }, [kbId, token]);

  useEffect(() => {
    void load();
  }, [load]);

  useEffect(() => {
    const timer = window.setInterval(() => {
      void load();
    }, 5000);
    return () => window.clearInterval(timer);
  }, [load]);


  const action = async (key: string, task: () => Promise<unknown>, message: string) => {
    setBusy(key);
    setError('');
    setSuccess('');
    try {
      await task();
      setSuccess(message);
      await load();
    } catch (err) {
      setError(errorMessage(err, '评估操作失败'));
    } finally {
      setBusy('');
    }
  };

  const openRun = async (run: EvaluationRun) => {
    setSelectedRun(run);
    setResultItems([]);
    setResultTotal(0);
    try {
      const payload = await fetchEvaluationRunResult(token, run.run_id);
      setResultItems(payload.items);
      setResultTotal(payload.total);
    } catch (err) {
      setError(errorMessage(err, '加载评估结果失败'));
    }
  };

  const metricEntries: [string, number][] = Object.entries(selectedRun?.metrics || {})
    .filter(([key]) => !LEGACY_METRIC_PATTERN.test(key))
    .flatMap(([key, value]) =>
    typeof value === 'number' && Number.isFinite(value)
      ? [[key, value] as [string, number]]
      : typeof value === 'object' && value !== null
        ? Object.entries(value as Record<string, unknown>).flatMap(([subKey, subValue]) =>
          typeof subValue === 'number' && Number.isFinite(subValue)
            ? [[subKey, subValue] as [string, number]]
            : [],
        )
        : [],
  );

  return (
    <section className="kb-workspace" aria-label="RAG 评估">
      <div className="kb-workspace-toolbar">
        <div className="kb-inline-search">
          <BarChart3 size={15} />
          <input value={name} onChange={(event) => setName(event.target.value)} placeholder="数据集名称" aria-label="数据集名称" />
        </div>
        <label className="kb-number-field">
          <span>题数</span>
          <input type="number" min={10} max={50} value={count} onChange={(event) => setCount(Number(event.target.value) || 10)} />
        </label>
        <button
          className="kb-primary-button"
          type="button"
          title="先输入数据集名称"
          disabled={!name.trim() || !!busy}
          onClick={() => void action('create', async () => {
            const dataset = await createEvaluationDataset(token, kbId, name.trim());
            setName('');
            setSelectedDataset(dataset.dataset_id);
          }, '评估数据集已创建')}
        >
          <Plus size={14} /> 创建数据集
        </button>
        <button
          type="button"
          title="请先创建并选择数据集"
          disabled={!selectedDataset || !!busy}
          onClick={() => void action('generate', () => generateEvaluationDataset(token, selectedDataset, { testset_size: count, max_chunks: maxChunks }), '评估题自动生成任务已提交')}
        >
          <RefreshCw size={14} /> 自动生成
        </button>
        <button
          type="button"
          title="请先创建并选择数据集"
          disabled={!selectedDataset || !!busy}
          onClick={() => void action('run', () => createEvaluationRun(token, selectedDataset, `RAG评估 ${new Date().toLocaleString()}`), '评估运行任务已提交')}
        >
          <Play size={14} /> 运行评估
        </button>
        <button type="button" title="请先创建并选择数据集" disabled={!selectedDataset || !!busy} onClick={() => {
          setFileFor(selectedDataset);
          fileRef.current?.click();
        }}>
          <Upload size={14} /> 导入 JSONL
        </button>
        <select value={selectedDataset} onChange={(event) => setSelectedDataset(event.target.value)} aria-label="评估数据集">
          <option value="">选择数据集</option>
          {datasets.map((dataset) => <option key={dataset.dataset_id} value={dataset.dataset_id}>{dataset.name}</option>)}
        </select>
        <input ref={fileRef} type="file" accept=".jsonl" hidden onChange={(event) => {
          const file = event.target.files?.[0];
          if (file && fileFor) void action('import', () => importEvaluationDataset(token, fileFor, file), '评估数据已导入');
          event.target.value = '';
        }} />
      </div>

      <Notice error={error} success={success} />
      {loading && datasets.length === 0 ? <div className="kb-loading">正在加载评估数据...</div> : null}
      <div className="admin-table-wrap">
        <table className="admin-table">
          <thead><tr><th>数据集</th><th>题目</th><th>构建状态</th></tr></thead>
          <tbody>
            {datasets.map((dataset) => (
              <tr
                key={dataset.dataset_id}
                className={`kb-dataset-row${selectedDataset === dataset.dataset_id ? ' selected' : ''}`}
                tabIndex={0}
                aria-label={`选择评估数据集：${dataset.name}`}
                onClick={() => setSelectedDataset(dataset.dataset_id)}
                onKeyDown={(event) => {
                  if (event.key === 'Enter' || event.key === ' ') {
                    event.preventDefault();
                    setSelectedDataset(dataset.dataset_id);
                  }
                }}
              >
                <td><div className="kb-table-title"><BarChart3 size={15} /><span>{dataset.name}</span></div><div className="kb-table-caption">{dataset.dataset_id}</div></td>
                <td>{dataset.item_count}</td>
                <td>
                  <StatusPill value={String(dataset.build_metadata.status || 'ready')} label={evaluationStatusLabel(String(dataset.build_metadata.status || 'ready'))} />
                  {dataset.build_metadata.status === 'failed' && dataset.build_metadata.error_message ? (
                    <div className="kb-status-error" title={String(dataset.build_metadata.error_message)}>
                      {String(dataset.build_metadata.error_message)}
                    </div>
                  ) : null}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {datasets.length === 0 && !loading ? <EmptyState title="暂无评估数据集" hint="先在上方「数据集名称」输入名称并点击「创建数据集」，再自动生成或导入题目。" /> : null}

      <div className="admin-table-wrap">
        <table className="admin-table">
          <thead><tr><th>运行</th><th>状态</th><th>进度</th><th>答案正确性</th><th>RAGAS 均分</th><th>操作</th></tr></thead>
          <tbody>
            {runs.map((run) => (
              <tr key={run.run_id}>
                <td><div className="kb-table-title"><Play size={15} /><span>{run.name}</span></div><div className="kb-table-caption">{run.run_id}</div></td>
                <td><StatusPill value={run.status} label={evaluationStatusLabel(run.status)} /></td>
                <td>{run.completed_items}/{run.total_items}</td>
                <td title="ragas answer_correctness，评估完成后自动计算">{ragasMetric(run, 'answer_correctness')?.toFixed(3) ?? '-'}</td>
                <td>{ragasAverage(run)}</td>
                <td className="admin-row-actions">
                  <button type="button" onClick={() => void openRun(run)}>详情</button>
                  <button type="button" onClick={() => void downloadEvaluationRun(token, run.run_id)}><Download size={14} /></button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {runs.length === 0 && !loading ? <EmptyState title="暂无评估运行" /> : null}

      {selectedRun ? (
        <div className="kb-evaluation-detail">
          <header>
            <h3>{selectedRun.name}</h3>
            <StatusPill value={selectedRun.status} label={evaluationStatusLabel(selectedRun.status)} />
          </header>
          <div className="kb-metric-groups">
            {(() => {
              const metricMap: Record<string, number> = Object.fromEntries(metricEntries);
              const groupedKeys = new Set(EVALUATION_METRIC_GROUPS.flatMap((group) => group.keys));
              const otherEntries = metricEntries.filter(([key]) => !groupedKeys.has(key));
              const renderMetric = (key: string) => {
                const value = metricMap[key];

                return (
                  <div key={key} title={EVALUATION_METRIC_HINTS[key] || key}>
                    <span>{EVALUATION_METRIC_LABELS[key] ?? key}</span>
                    <strong>{value === undefined ? '-' : value.toFixed(3)}</strong>
                  </div>
                );
              };
              return (
                <>
                  {EVALUATION_METRIC_GROUPS.map((group) => {
                    const cells = group.keys.map(renderMetric).filter(Boolean);
                    if (!cells.length) return null;
                    return (
                      <div key={group.title} className="kb-metric-group">
                        <h4 className="kb-metric-group-title">{group.title}</h4>
                        <div className="kb-metric-grid">{cells}</div>
                      </div>
                    );
                  })}
                  {otherEntries.length ? (
                    <div className="kb-metric-group">
                      <h4 className="kb-metric-group-title">其他</h4>
                      <div className="kb-metric-grid">
                        {otherEntries.map(([key, value]) => (
                          <div key={key} title={EVALUATION_METRIC_HINTS[key] || key}>
                            <span>{EVALUATION_METRIC_LABELS[key] ?? key}</span>
                            <strong>{value.toFixed(3)}</strong>
                          </div>
                        ))}
                      </div>
                    </div>
                  ) : null}
                </>
              );
            })()}
          </div>
          <div className="kb-result-section">
            <header>
              <h4>逐题结果</h4>
              <span>已加载 {resultItems.length} / {resultTotal} 题</span>
            </header>
            <div className="kb-result-list">
              {resultItems.map((item, index) => {
                const itemMetrics = evaluationItemMetrics(item);
                return (
                  <article key={String(item.item_id || index)} className="kb-result-card">
                    <header>
                      <span>#{Number(item.item_index ?? index) + 1}</span>
                      <strong>{String(item.query)}</strong>
                      <StatusPill value={String(item.status)} label={evaluationItemStatusLabel(String(item.status))} />
                    </header>
                    {item.error_message ? <p>{String(item.error_message)}</p> : null}
                    <p><b>标准答案：</b>{String(item.gold_answer || '未提供')}</p>
                    <p><b>生成答案：</b>{String(item.generated_answer || '未生成')}</p>
                    <footer className="kb-item-metrics">
                      {itemMetrics.length ? itemMetrics.map(([key, value]) => (
                        <span key={key} title={EVALUATION_METRIC_HINTS[key] || key}>
                          {EVALUATION_METRIC_LABELS[key] ?? key}：{formatEvaluationMetricValue(value)}
                        </span>
                      )) : <span>暂无逐题指标</span>}
                    </footer>
                  </article>
                );
              })}
            </div>
          </div>
        </div>
      ) : null}
    </section>
  );
}
