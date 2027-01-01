export type TagMode = 'append' | 'replace' | 'remove';

export function splitTags(text: string) {
  return text.split(/[,，、;；\n]+/).map(t => t.trim().replace(/^#+/, '').trim()).filter(Boolean);
}

// Editing must not silently clip an old label or drop the last one when full.
export function editTags(current: string[], values: string[], mode: TagMode): string[] {
  const input = values.map(t => t.trim().replace(/^#+/, '').trim()).filter(Boolean);
  const key = (tag: string) => tag.toLowerCase();
  if (mode === 'remove') {
    const removed = new Set(input.map(key));
    return current.filter(t => !removed.has(key(t)));
  }
  const next = mode === 'append' ? [...current] : [];
  const seen = new Set(next.map(key));
  for (const tag of input) {
    if (seen.has(key(tag))) continue;
    if (!current.includes(tag) && (/[\r\n]/.test(tag) || tag.length > 32)) {
      throw Error('每个标签最多 32 个字符，请用逗号分隔。');
    }
    next.push(tag);
    seen.add(key(tag));
  }
  if (next.length > 12 && next.some(t => !current.includes(t))) {
    throw Error('每份数据集最多 12 个标签，请先移除一些标签。');
  }
  return next;
}
