import { useEffect, useMemo, useRef, useState } from 'react';
import { Loader2, Search } from 'lucide-react';
import { zhEntityType } from '../graphType';
import type { GraphSuggestItem } from '../api';

/**
 * 图谱实体 typeahead 搜索框：防抖召回按名/别名匹配的可见实体，
 * 键盘（↑↓ 选择 / Enter 确认 / Esc 关闭）与鼠标点选定位实体。
 * 由调用方提供 fetchSuggest（公共端/管理端角色口径不同）与选中后的定位行为。
 */

type GraphSearchBoxProps = {
  value: string;
  onChange: (value: string) => void;
  /** 输入变化后的防抖召回（调用方绑定 suggest API 与当前知识库） */
  fetchSuggest: (query: string) => Promise<GraphSuggestItem[]>;
  /** 选中候选实体：调用方定位/高亮/下钻 */
  onSelect: (item: GraphSuggestItem) => void;
  /** 回车且未高亮候选时的兜底搜索（保留原有整图搜索语义） */
  onSearch: (query: string) => void;
  placeholder?: string;
  /** 外部搜索进行中（回车兜底搜索的 loading 展示） */
  searching?: boolean;
  disabled?: boolean;
  ariaLabel?: string;
};

const SUGGEST_DEBOUNCE_MS = 220;

const SUGGEST_LIMIT = 10;

export default function GraphSearchBox({
  value,
  onChange,
  fetchSuggest,
  onSelect,
  onSearch,
  placeholder,
  searching = false,
  disabled = false,
  ariaLabel = '搜索实体',
}: GraphSearchBoxProps) {


  const [suggest, setSuggest] = useState<{ query: string; items: GraphSuggestItem[]; loading: boolean }>({
    query: '',
    items: [],
    loading: false,
  });
  const [open, setOpen] = useState(false);
  const [activeIndex, setActiveIndex] = useState(-1);
  const rootRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const seqRef = useRef(0);
  const fetchRef = useRef(fetchSuggest);

  useEffect(() => {
    fetchRef.current = fetchSuggest;
  }, [fetchSuggest]);

  const query = value.trim();
  const matched = suggest.query === query;
  const items = matched ? suggest.items : [];
  const loading = matched ? suggest.loading : false;

  useEffect(() => {
    const nextQuery = value.trim();
    if (!nextQuery) {
      seqRef.current += 1;
      return;
    }
    const timer = window.setTimeout(async () => {
      const seq = ++seqRef.current;
      setSuggest((prev) => ({
        query: nextQuery,
        items: prev.query === nextQuery ? prev.items : [],
        loading: true,
      }));
      try {
        const results = await fetchRef.current(nextQuery);
        if (seq !== seqRef.current) return;
        setSuggest({ query: nextQuery, items: results.slice(0, SUGGEST_LIMIT), loading: false });
        setOpen(true);
        setActiveIndex(results.length > 0 ? 0 : -1);
      } catch {
        if (seq !== seqRef.current) return;
        setSuggest({ query: nextQuery, items: [], loading: false });
        setOpen(false);
        setActiveIndex(-1);
      }
    }, SUGGEST_DEBOUNCE_MS);
    return () => {
      window.clearTimeout(timer);
    };
  }, [value]);

  useEffect(() => {
    if (!open) return;
    const handlePointerDown = (event: PointerEvent) => {
      if (rootRef.current && !rootRef.current.contains(event.target as Node)) {
        setOpen(false);
        setActiveIndex(-1);
      }
    };
    document.addEventListener('pointerdown', handlePointerDown);
    return () => document.removeEventListener('pointerdown', handlePointerDown);
  }, [open]);

  const selectItem = (item: GraphSuggestItem) => {
    setOpen(false);
    setActiveIndex(-1);
    inputRef.current?.blur();
    onSelect(item);
  };

  const handleKeyDown = (event: React.KeyboardEvent<HTMLInputElement>) => {
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      if (!open || items.length === 0) return;
      event.preventDefault();
      setActiveIndex((current) => {
        const delta = event.key === 'ArrowDown' ? 1 : -1;
        const next = current + delta;
        if (next < 0) return items.length - 1;
        if (next >= items.length) return 0;
        return next;
      });
      return;
    }
    if (event.key === 'Enter') {
      event.preventDefault();
      const active = activeIndex >= 0 && activeIndex < items.length ? items[activeIndex] : null;
      if (active) {
        selectItem(active);
        return;
      }
      setOpen(false);
      onSearch(value);
      return;
    }
    if (event.key === 'Escape') {
      setOpen(false);
      setActiveIndex(-1);
    }
  };

  const aliasText = useMemo(
    () => (item: GraphSuggestItem) => {
      const aliases = (item.aliases ?? []).filter(Boolean).slice(0, 2);
      return aliases.length ? `别名：${aliases.join('、')}` : '';
    },
    [],
  );

  return (
    <div className="graph-search-box" ref={rootRef}>
      <Search size={15} />
      <input
        ref={inputRef}
        value={value}
        disabled={disabled}
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={handleKeyDown}
        onFocus={() => {
          if (items.length > 0 && value.trim()) setOpen(true);
        }}
        placeholder={placeholder}
        aria-label={ariaLabel}
        role="combobox"
        aria-expanded={open}
        aria-autocomplete="list"
      />
      {loading || searching ? <Loader2 size={15} className="spin" /> : null}
      {open && items.length > 0 ? (
        <ul className="graph-search-dropdown" role="listbox">
          {items.map((item, index) => (
            <li
              key={item.entity_id}
              role="option"
              aria-selected={index === activeIndex}
              className={index === activeIndex ? 'active' : ''}
              onMouseEnter={() => setActiveIndex(index)}
              onMouseDown={(event) => {

                event.preventDefault();
              }}
              onClick={() => selectItem(item)}
            >
              <span className="graph-search-item-name">{item.name}</span>
              {typeof item.degree === 'number' && item.degree > 0 ? (
                <span className="graph-search-item-degree" title={`连接数：${item.degree}`}>
                  {item.degree}
                </span>
              ) : null}
              {item.label ? (
                <span className="graph-search-item-type">{zhEntityType(item.label)}</span>
              ) : null}
              {aliasText(item) ? (
                <span className="graph-search-item-alias">{aliasText(item)}</span>
              ) : null}
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}
