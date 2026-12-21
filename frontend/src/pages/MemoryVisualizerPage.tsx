import React, { useEffect, useState } from 'react';
import { Layers, Play, RefreshCw } from 'lucide-react';
import { fetchLiveBlocks, runLiveBlockProbe } from '../services/api';
import { StatCard } from '../components/StatCard';

interface SegmentItem {
  segment_id: number;
  base_address: number;
  size: number;
  device_id: number;
}

interface BlockItem {
  address: number;
  size: number;
  requested_size: number;
  segment_id: number;
  device_id: number;
  stream_id: number;
  state: 'allocated' | 'free' | 'pending_free';
}

interface LiveBlocksPayload {
  available: boolean;
  pattern?: string;
  reserved_bytes?: number;
  allocated_bytes?: number;
  requested_bytes?: number;
  free_bytes?: number;
  largest_free_block_bytes?: number;
  internal_fragmentation_ratio?: number;
  external_fragmentation_ratio?: number;
  split_count?: number;
  coalesce_count?: number;
  predictor?: {
    enabled: boolean;
    predictions_made: number;
    preemptive_reclaims: number;
    bytes_reclaimed: number;
    last_predicted_mb: number;
  } | null;
  segments: SegmentItem[];
  blocks: BlockItem[];
}

function fmtBytes(b: number): string {
  if (b >= 1024 * 1024) return `${(b / (1024 * 1024)).toFixed(2)} MiB`;
  if (b >= 1024) return `${(b / 1024).toFixed(1)} KiB`;
  return `${b} B`;
}

function fmtHex(addr: number): string {
  return `0x${addr.toString(16).padStart(12, '0')}`;
}

export const MemoryVisualizerPage: React.FC = () => {
  const [live, setLive] = useState<LiveBlocksPayload | null>(null);
  const [selectedPattern, setSelectedPattern] = useState('random_sizes');
  const [usePredictive, setUsePredictive] = useState(true);
  const [selectedBlock, setSelectedBlock] = useState<BlockItem | null>(null);
  const [running, setRunning] = useState(false);

  const loadSnapshot = async () => {
    const data: LiveBlocksPayload = await fetchLiveBlocks();
    setLive(data);
    if (data.blocks?.length > 0 && !selectedBlock) {
      setSelectedBlock(data.blocks[0]);
    }
  };

  useEffect(() => {
    loadSnapshot();
  }, []);

  const handleRunProbe = async () => {
    setRunning(true);
    try {
      const data: LiveBlocksPayload = await runLiveBlockProbe(selectedPattern, usePredictive);
      setLive(data);
      setSelectedBlock(data.blocks?.[0] ?? null);
    } finally {
      setRunning(false);
    }
  };

  const segments = live?.segments ?? [];
  const blocks = live?.blocks ?? [];
  const reservedMb = (live?.reserved_bytes ?? 0) / (1024 * 1024);
  const allocatedMb = (live?.allocated_bytes ?? 0) / (1024 * 1024);
  const freeMb = (live?.free_bytes ?? 0) / (1024 * 1024);
  const largestFreeMb = (live?.largest_free_block_bytes ?? 0) / (1024 * 1024);
  const intFragPct = (live?.internal_fragmentation_ratio ?? 0) * 100;
  const extFragPct = (live?.external_fragmentation_ratio ?? 0) * 100;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-slate-900 flex items-center gap-2">
            <Layers className="w-5 h-5 text-blue-600" />
            Real-Time Memory Allocator Visualizer
          </h1>
          <p className="text-sm text-slate-500">
            Live C++ <span className="font-mono">gpu_aware</span> CUDA segments, physical block addresses, splits, coalescing, and predictive reclamation.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={selectedPattern}
            onChange={(e) => setSelectedPattern(e.target.value)}
            className="px-2.5 py-1.5 text-xs font-mono border border-slate-200 rounded bg-white"
          >
            <option value="random_sizes">random_sizes</option>
            <option value="mixed_small_large">mixed_small_large</option>
            <option value="repeated_small">repeated_small</option>
            <option value="alternating_alloc_free">alternating_alloc_free</option>
            <option value="bursty_predictive">bursty_predictive</option>
          </select>
          <label className="inline-flex items-center gap-1.5 text-xs px-2.5 py-1.5 border border-slate-200 rounded bg-white cursor-pointer">
            <input
              type="checkbox"
              checked={usePredictive}
              onChange={(e) => setUsePredictive(e.target.checked)}
            />
            Trained Predictor
          </label>
          <button
            disabled={running}
            onClick={handleRunProbe}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-blue-600 text-white text-xs font-medium hover:bg-blue-700 disabled:opacity-50"
          >
            <Play className="w-3.5 h-3.5" />
            {running ? 'Running GPU Probe...' : 'Run Live GPU Probe'}
          </button>
          <button
            onClick={loadSnapshot}
            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded border border-slate-200 bg-white text-xs text-slate-700 hover:bg-slate-50"
          >
            <RefreshCw className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Measured Metrics */}
      <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
        <StatCard label="Reserved Pool" value={reservedMb.toFixed(2)} unit="MiB" badge={`${segments.length} segs`} />
        <StatCard label="Allocated Memory" value={allocatedMb.toFixed(2)} unit="MiB" sublabel={`${blocks.filter((b) => b.state === 'allocated').length} active blocks`} />
        <StatCard label="Free Memory" value={freeMb.toFixed(2)} unit="MiB" sublabel={`Largest: ${largestFreeMb.toFixed(2)} MiB`} />
        <StatCard
          label="Int / Ext Frag"
          value={`${intFragPct.toFixed(2)}% / ${extFragPct.toFixed(1)}%`}
          sublabel={`Splits: ${live?.split_count ?? 0} | Coalesces: ${live?.coalesce_count ?? 0}`}
        />
        <StatCard
          label="Predictive Reclaims"
          value={live?.predictor ? `${live.predictor.preemptive_reclaims}` : '0'}
          sublabel={
            live?.predictor?.enabled
              ? `${(live.predictor.bytes_reclaimed / (1024 * 1024)).toFixed(1)} MiB freed (${live.predictor.predictions_made} preds)`
              : 'Predictor disabled'
          }
        />
      </div>

      {segments.length === 0 ? (
        <div className="border border-slate-200 rounded-md p-6 bg-slate-50 text-xs text-slate-600">
          No live C++ block snapshot captured yet. Click <span className="font-semibold text-blue-700">Run Live GPU Probe</span> to execute a real GPU workload and inspect actual CUDA segments and physical blocks.
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          {/* Real Segments & Clickable Blocks */}
          <div className="lg:col-span-2 border border-slate-200 rounded-md p-4 bg-white space-y-4">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold text-slate-800">
                Actual CUDA Segments ({segments.length}) &amp; Physical Blocks ({blocks.length})
              </span>
              <div className="flex items-center gap-3 text-[11px] text-slate-600">
                <span className="inline-flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-sm bg-blue-600" /> Allocated</span>
                <span className="inline-flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-sm bg-slate-200 border border-slate-300" /> Free</span>
                <span className="inline-flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-sm bg-amber-500" /> Pending Free</span>
              </div>
            </div>

            {segments.map((seg) => {
              const segBlocks = blocks.filter((b) => b.segment_id === seg.segment_id);
              return (
                <div key={seg.segment_id} className="border border-slate-200 rounded p-3 bg-slate-50/70 space-y-2">
                  <div className="flex items-center justify-between text-[11px] font-mono text-slate-600">
                    <span>Segment #{seg.segment_id} • Base {fmtHex(seg.base_address)}</span>
                    <span>{fmtBytes(seg.size)} ({segBlocks.length} blocks)</span>
                  </div>
                  <div className="w-full h-9 flex gap-0.5 rounded overflow-hidden bg-slate-100 p-0.5 border border-slate-200">
                    {segBlocks.map((blk) => {
                      const pct = Math.max(1.2, (blk.size / seg.size) * 100);
                      const isSel = selectedBlock?.address === blk.address;
                      const color =
                        blk.state === 'allocated'
                          ? 'bg-blue-600 hover:bg-blue-500'
                          : blk.state === 'pending_free'
                          ? 'bg-amber-500 hover:bg-amber-400'
                          : 'bg-slate-300 hover:bg-slate-400';
                      return (
                        <button
                          key={blk.address}
                          type="button"
                          onClick={() => setSelectedBlock(blk)}
                          style={{ width: `${pct}%` }}
                          title={`${fmtHex(blk.address)} | ${fmtBytes(blk.size)} (${blk.state})`}
                          className={`h-full rounded-[2px] ${color} ${isSel ? 'ring-2 ring-slate-900' : ''}`}
                        />
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>

          {/* Real Block Inspector */}
          <div className="border border-slate-200 rounded-md p-4 bg-white space-y-3 h-fit">
            <h2 className="text-sm font-semibold text-slate-800 border-b border-slate-200 pb-2">
              Physical Block Inspector
            </h2>
            {selectedBlock ? (
              <dl className="grid grid-cols-2 gap-y-2 text-xs font-mono">
                <dt className="text-slate-500">Device Address</dt>
                <dd className="text-right text-blue-700 font-semibold">{fmtHex(selectedBlock.address)}</dd>
                <dt className="text-slate-500">State</dt>
                <dd className="text-right text-slate-900">{selectedBlock.state}</dd>
                <dt className="text-slate-500">Allocated Size</dt>
                <dd className="text-right text-slate-900">{fmtBytes(selectedBlock.size)}</dd>
                <dt className="text-slate-500">Requested Size</dt>
                <dd className="text-right text-slate-900">{fmtBytes(selectedBlock.requested_size)}</dd>
                <dt className="text-slate-500">Internal Waste</dt>
                <dd className="text-right text-slate-900">
                  {selectedBlock.state === 'allocated'
                    ? fmtBytes(Math.max(0, selectedBlock.size - selectedBlock.requested_size))
                    : '0 B'}
                </dd>
                <dt className="text-slate-500">Segment / GPU</dt>
                <dd className="text-right text-slate-900">#{selectedBlock.segment_id} / GPU {selectedBlock.device_id}</dd>
                <dt className="text-slate-500">CUDA Stream</dt>
                <dd className="text-right text-slate-900">
                  {selectedBlock.stream_id ? `0x${selectedBlock.stream_id.toString(16)}` : 'default'}
                </dd>
              </dl>
            ) : (
              <div className="text-xs text-slate-500">Click any block in a segment to inspect its real CUDA address and size.</div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
