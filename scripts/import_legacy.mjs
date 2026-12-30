// Offline migration only. No editor or GPU calls and no mutation of old JSONL datasets.
import {scanLegacy} from '../server/plotMigration.mjs';
const dry = !process.argv.includes('--apply');
console.log(dry?'只检查':'已保存独立剧情资料');
for (const {id,summary} of scanLegacy({dry})) console.log(id,JSON.stringify(summary));
