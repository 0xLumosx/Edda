import {compareGpuNodes,gpuDisplayName} from '../lib/gpuLabels';
import type { GpuWorker } from '../types';

export type KnownGpu = Pick<GpuWorker, 'id' | 'name' | 'gpuName'> & { role?: GpuWorker['role'] };

const roles = { train: '训练', infer: '推理', both: '训练和推理' };

export function gpuRows(online: GpuWorker[], offline: KnownGpu[]): (GpuWorker | KnownGpu)[] {
  return [...online, ...offline].sort(compareGpuNodes);
}

// The hub sends only connected workers. Keep display labels separate from live workers.
export function trackGpuNodes(userId: string) {
  const key = 'edda_gpu_labels_v1:' + userId;
  const known = new Map<string, KnownGpu>();
  try {
    const saved = JSON.parse(localStorage.getItem(key) || '[]');
    if (Array.isArray(saved)) {
      for (const node of saved) {
        if (typeof node?.id === 'string' && typeof node.name === 'string' && typeof node.gpuName === 'string') {
          const name = node.id.startsWith('wk_colab_l4_') ? 'Colab L4' : gpuDisplayName(node.id,node.name,node.gpuName);
          const role = Object.hasOwn(roles, node.role) ? node.role : undefined;
          known.set(node.id, { id: node.id, name, gpuName: node.gpuName, role });
        }
      }
    }
  } catch { /* Storage may be unavailable. Keep tracking in this tab. */ }

  return (workers: KnownGpu[]) => {
    const online = new Set(workers.map(w => w.id));
    for (const { id, name, gpuName, role } of workers) known.set(id, { id, name, gpuName, role });
    const labels = [...known.values()];
    if (workers.length) {
      try { localStorage.setItem(key, JSON.stringify(labels)); } catch { /* Session only. */ }
    }
    return labels.filter(node => !online.has(node.id));
  };
}

export function OfflineGpuNodes({ nodes }: { nodes: KnownGpu[] }) {
  return nodes.map(node => (
    <div className="worker-name-line worker-name-line--offline" key={node.id}
      role="group" aria-label={node.name + '，离线'}>
      <span className="status-dot" aria-hidden="true" />
      <strong className="worker-name">{node.name}</strong>
      {node.role && <span className="model-tag">{roles[node.role]}</span>}
      <span className="panel-meta">{node.gpuName}</span>
    </div>
  ));
}
