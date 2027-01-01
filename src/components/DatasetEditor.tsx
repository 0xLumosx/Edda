import { useLayoutEffect, useRef, useState, type FormEvent } from 'react';
import { Plus, X } from '@phosphor-icons/react';
import { api } from '../lib/api';
import { editTags, splitTags } from '../lib/datasetTags';
import type { DatasetItem } from '../types';

type Metadata = Pick<DatasetItem, 'id' | 'name' | 'tags'>;

export function DatasetEditor({ dataset, teamTags, close, saved }: {
  dataset: DatasetItem;
  teamTags: string[];
  close: () => void;
  saved: (next: Metadata) => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const tagInput = useRef<HTMLInputElement>(null);
  const [name, setName] = useState(dataset.name);
  const [tags, setTags] = useState(dataset.tags);
  const [input, setInput] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const present = new Set(tags.map(t => t.toLowerCase()));
  const suggestions = teamTags.filter(t => !present.has(t.toLowerCase()) &&
    t.toLowerCase().includes(input.trim().toLowerCase())).slice(0, 6);

  useLayoutEffect(() => {
    const el = dialog.current!;
    el.showModal();
    el.querySelector('input')?.select();
    return () => el.close();
  }, []);

  function add(values: string[]) {
    try {
      setTags(editTags(tags, values, 'append'));
      setInput('');
      setError('');
    } catch (err) {
      setError((err as Error).message);
    }
    tagInput.current?.focus();
  }

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (busy || !name.trim()) return;
    try {
      // Include the unfinished input even when Save is clicked before Enter.
      const next = editTags(tags, splitTags(input), 'append');
      const rename = name.trim() !== dataset.name;
      const retag = JSON.stringify(next) !== JSON.stringify(dataset.tags);
      if (!rename && !retag) return close();
      setBusy(true);
      setError('');
      const {dataset: updated} = await api.updateDataset(dataset.id, {
        ...(rename ? {name: name.trim()} : {}),
        ...(retag ? {tags: next} : {}),
        original: {name: dataset.name, tags: dataset.tags},
      });
      saved(updated);
    } catch (err) {
      setError((err as Error).message);
      setBusy(false);
    }
  }

  return <dialog className="ds-editor" ref={dialog} aria-labelledby="ds-editor-title"
    onCancel={event => { event.preventDefault(); if (!busy) close(); }}>
    <form onSubmit={submit}>
      <header>
        <h2 className="panel-title" id="ds-editor-title">编辑数据集</h2>
        <button type="button" className="icon-btn" aria-label="关闭编辑窗口" disabled={busy} onClick={close}>
          <X size={17}/>
        </button>
      </header>
      <div className="ds-editor-field">
        <label className="field-label" htmlFor="ds-edit-name">数据集名称</label>
        <input className="minimal-input" id="ds-edit-name" value={name} disabled={busy} required
          onChange={e => {setName(e.target.value); setError('');}} aria-invalid={!name.trim()} />
        {!name.trim() && <span role="alert">请填写数据集名称。</span>}
        <span className="field-hint">原文件名保持不变　{dataset.filename}</span>
      </div>
      <div className="ds-editor-field">
        <div className="field-label-row">
          <label className="field-label" htmlFor="ds-edit-tag">标签</label>
          <span className="field-hint tabular">{tags.length} / 12</span>
        </div>
        {tags.length > 0 && <div className="ds-editor-tags" role="group" aria-label="已选标签">
          {tags.map(t => <button key={t} type="button" className="ds-tag" aria-label={'移除标签 '+t}
            disabled={busy} onClick={() => {setTags(tags.filter(tag => tag !== t)); setError('');}}>
            <span>{t}</span><X size={13}/>
          </button>)}
        </div>}
        <div className="ds-editor-add">
          <input className="minimal-input" id="ds-edit-tag" value={input} placeholder="输入标签，多个用逗号分隔"
            disabled={busy} onChange={e => {setInput(e.target.value); setError('');}}
            onKeyDown={e => {
              if (e.key !== 'Enter' || e.nativeEvent.isComposing || e.keyCode === 229) return;
              e.preventDefault();
              add(splitTags(input));
            }}/>
          <button type="button" className="btn" disabled={busy || !splitTags(input).length}
            onClick={() => add(splitTags(input))}><Plus size={14}/>添加</button>
        </div>
        {tags.length < 12 && suggestions.length > 0 && <>
          <span className="field-hint">团队已有标签</span>
          <div className="ds-editor-tags">
            {suggestions.map(t => <button type="button" key={t} className="ds-tag" disabled={busy}
              aria-label={'添加标签 '+t} onClick={() => add([t])}><Plus size={12}/><span>{t}</span></button>)}
          </div>
        </>}
        {error && <span role="alert">{error}</span>}
      </div>
      <footer>
        <button className="btn" type="button" disabled={busy} onClick={close}>取消</button>
        <button className="btn btn--primary" disabled={busy || !name.trim()}>{busy ? '保存中…' : '保存修改'}</button>
      </footer>
    </form>
  </dialog>;
}
