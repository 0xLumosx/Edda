import type {Chapter, NovelWorkspace} from '../types.ts';

export function usableLedger(ch: Chapter, number: number) {
  return ch.number<number && (!ch.archiveState || ch.archiveState==='ready') &&
    (!ch.archivedVersion || ch.archivedVersion===ch.contentVersion) &&
    !!(ch.summary?.trim() || ch.foreshadowing?.trim());
}

// When the server cannot compile a historical view, fall back to author
// settings and dated summaries. The newest cast states and resolved secrets
// in the workspace may belong to a later draft, or even to a future chapter.
export function basicChapterMemory(novel: NovelWorkspace, chapters: Chapter[], number: number, budget: number) {
  if (!novel.injectIntoPrompt) return '';
  const road = (novel.roadmap || []).find(r=>r.chapterNumber===number);
  const cards = (novel.characterCards || []).filter(c=>c.name?.trim() &&
    (!c.createdByArchive || c.coreTraits?.trim() || c.speechStyle?.trim()));
  const ledger = chapters.filter(ch=>usableLedger(ch,number)).sort((a,b)=>b.number-a.number);
  const blocks = [
    road?.goal?.trim() && '本章目标　'+road.goal.trim(),
    road?.forbidden?.trim() && '本章禁区　'+road.forbidden.trim(),
    novel.theme?.trim() && '创作主旨　'+novel.theme.trim(),
    novel.worldSetting?.trim() && '背景设定　'+novel.worldSetting.trim(),
    cards.length && '角色设定\n'+cards.map(c=>[c.name,c.coreTraits,c.speechStyle].filter(Boolean).join('｜')).join('\n'),
    ...ledger.map(ch=>'第'+ch.number+'章已知事实　'+[ch.summary,ch.foreshadowing].filter(Boolean).join('。')),
  ].filter(Boolean);
  return blocks.join('\n\n').slice(0,Math.max(0,budget));
}
