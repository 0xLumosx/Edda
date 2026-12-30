import {createHash} from 'node:crypto';
import {db} from './db.mjs';

export const hash = value => createHash('sha256').update(value).digest('hex');
export const norm = text => text.normalize('NFKC').replace(/\s+/gu,'');
export const plotVersion = 1;
export function rememberPlot(source, kind, fields, origin) {
  const payload = JSON.stringify({source,fields,origin});
  const id = hash(JSON.stringify([plotVersion,kind,payload]));
  db.prepare('INSERT OR IGNORE INTO plot_artifacts VALUES (?,?,?,?,?,?,?,?)')
    .run(id,source.id,source.index,hash(norm(source.prose)),kind,plotVersion,payload,Date.now());
  return id;
}

export function getPlot(id) {
  const row = id && db.prepare('SELECT id,kind,payload FROM plot_artifacts WHERE id=?').get(id);
  return row ? {id:row.id,kind:row.kind,...JSON.parse(row.payload)} : null;
}

export function findPlot(sourceId, prose, kind='rewrite') {
  const row = db.prepare('SELECT id FROM plot_artifacts WHERE source_id=? AND prose_hash=? AND kind=? ORDER BY created_at DESC LIMIT 1')
    .get(sourceId,hash(norm(prose)),kind);
  return getPlot(row?.id);
}

export function getImport(datasetId) {
  const row = db.prepare('SELECT * FROM plot_imports WHERE dataset_id=?').get(datasetId);
  return row && {revision:row.revision,summary:JSON.parse(row.summary_json),entries:JSON.parse(row.entries_json)};
}

export function saveImport(id, revision, summary, entries) {
  db.prepare('INSERT OR REPLACE INTO plot_imports VALUES (?,?,?,?,?)')
    .run(id,revision,JSON.stringify(summary),JSON.stringify(entries),Date.now());
}
