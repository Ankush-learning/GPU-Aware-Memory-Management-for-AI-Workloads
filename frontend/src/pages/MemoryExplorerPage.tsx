import React, { useEffect, useState } from 'react';
import { Layers, Play, RefreshCw, SearchCheck } from 'lucide-react';
import {
  fetchAllocatorBlocks,
  fetchDecisionLogs,
  updateAdaptivePolicy,
} from '../services/api';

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
  alloc_timestamp_ns: number;
  lifetime_class: number;
  split_generations: number;
  coalesce_generations: number;
}

interface TimelineItem {
  timestamp_ns: number;
  event_type: string;
  address: number;
  size: number;
  segment_id: number;
  stream_id: number;
}

interface DecisionItem {
  timestamp_ns: number;
  requested_size: number;
  aligned_size: number;
  candidates_scanned: number;
  selected_address: number;
  selected_size: number;
  strategy: string;
  reason: string;
  was_split: boolean;
  cuda_malloc_required: boolean;
}

function fmtBytes(b: number): string {
  if (b >= 1024 * 1024) return `${(b / (1024 * 1024)).toFixed(2)} MiB`;
  if (b >= 1024) return `${(b / 1024).toFixed(1)} KiB`;
  return `${b} B`;
}

function fmtHex(addr: number): string {
  return `0x${addr.toString(16).padStart(12, '0')}`;
}

export const MemoryExplorerPage: React.FC = () => {
  const [segments, setSegments] = useState<SegmentItem[]>([]);
  const [blocks, setBlocks] = useState<BlockItem[]>([]);
  const [timeline, setTimeline] = useState<TimelineItem[]>([]);
  const [decisions, setDecisions] = useState<DecisionItem[]>([]);
  const [selectedBlock, setSelectedBlock] = useState<BlockItem | null>(null);
  const [source, setSource] = useState<string | null>(null);
  const [probe, setProbe] = useState<string>('variable_size');
  const [running, setRunning] = useState(false);

  const loadData = async () => {
    const [bData, dData] = await Promise.all([fetchAllocatorBlocks(), fetchDecisionLogs(40)]);
    setSegments(bData.segments ?? []);
    setBlocks(bData.blocks ?? []);
    setTimeline(bData.timeline ?? []);
    setDecisions(dData.decisions ?? []);
    setSource(bData.source ?? null);
    if ((bData.blocks ?? []).length > 0 && !selectedBlock) {
      setSelectedBlock(bData.blocks[0]);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  const runLiveProbe = async () => {
    setRunning(true);
    try {
      await updateAdaptivePolicy({
        enable_adaptive: true,
        enable_predictive_reclamation: true,
        enable_lifetime_awareness: true,
        enable_telemetry_logs: true,
        pressure_threshold: 0.75,
        retention_threshold: 0.65,
        workload_probe: probe,
      });
      setSelectedBlock(null);
      await loadData();
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-slate-100 flex items-center gap-2">
            <Layers className="w-5 h-5 text-sky-400" />
            Memory Explorer
          </h1>
          <p className="text-xs text-slate-400 mt-0.5">
            Live C++ allocator segments, physical block states, timeline events, and decision explainability
            {source ? ` (${source})` : ''}.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <select
            value={probe}
            onChange={(e) => setProbe(e.target.value)}
            className="px-2.5 py-1.5 text-xs font-mono bg-slate-900 border border-slate-700 rounded text-slate-200"
          >
            <option value="stable">probe: stable</option>
            <option value="bursty">probe: bursty</option>
            <option value="variable_size">probe: variable_size</option>
            <option value="high_churn">probe: high_churn</option>
            <option value="multi_stream">probe: multi_stream</option>
          </select>
          <button
            disabled={running}
            onClick={runLiveProbe}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-sky-600 text-white text-xs font-medium hover:bg-sky-500 disabled:opacity-50"
          >
            <Play className="w-3.5 h-3.5" />
            {running ? 'Capturing...' : 'Capture Live GPU Snapshot'}
          </button>
          <button
            onClick={loadData}
            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded border border-slate-700 bg-slate-900 text-xs text-slate-300 hover:bg-slate-800"
          >
            <RefreshCw className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {segments.length === 0 ? (
        <div className="border border-slate-800 rounded-md bg-slate-900 p-6 text-xs text-slate-400">
          No allocator block metadata captured yet. Click <span className="text-sky-400 font-medium">Capture Live GPU Snapshot</span> to run a real GPU workload and inspect actual C++ segments and blocks.
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          {/* Segment & Block Map */}
          <div className="lg:col-span-2 space-y-4">
            <div className="border border-slate-800 rounded-md bg-slate-900 p-4 space-y-4">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-slate-200">
                  CUDA Segments ({segments.length}) &amp; Blocks ({blocks.length})
                </span>
                <div className="flex items-center gap-3 text-[11px] text-slate-400">
                  <span className="inline-flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-sm bg-sky-500" /> Allocated</span>
                  <span className="inline-flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-sm bg-slate-700" /> Free</span>
                  <span className="inline-flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-sm bg-amber-500" /> Pending Free</span>
                </div>
              </div>

              {segments.map((seg) => {
                const segBlocks = blocks.filter((b) => b.segment_id === seg.segment_id);
                return (
                  <div key={seg.segment_id} className="border border-slate-800 rounded p-3 bg-slate-950/70 space-y-2">
                    <div className="flex items-center justify-between text-[11px] font-mono text-slate-400">
                      <span>Segment #{seg.segment_id} • Base {fmtHex(seg.base_address)}</span>
                      <span>{fmtBytes(seg.size)} ({segBlocks.length} blocks)</span>
                    </div>
                    <div className="w-full h-9 flex gap-0.5 rounded overflow-hidden bg-slate-900 p-0.5 border border-slate-800">
                      {segBlocks.map((blk) => {
                        const pct = Math.max(1.5, (blk.size / seg.size) * 100);
                        const isSelected = selectedBlock?.address === blk.address;
                        const color =
                          blk.state === 'allocated'
                            ? 'bg-sky-500 hover:bg-sky-400'
                            : blk.state === 'pending_free'
                            ? 'bg-amber-500 hover:bg-amber-400'
                            : 'bg-slate-700 hover:bg-slate-600';
                        return (
                          <button
                            key={blk.address}
                            type="button"
                            onClick={() => setSelectedBlock(blk)}
                            style={{ width: `${pct}%` }}
                            title={`${fmtHex(blk.address)} | ${fmtBytes(blk.size)} (${blk.state})`}
                            className={`h-full rounded-[2px] transition-all ${color} ${
                              isSelected ? 'ring-2 ring-white' : ''
                            }`}
                          />
                        );
                      })}
                    </div>
                  </div>
                );
              })}
            </div>

            {/* Memory Timeline */}
            <div className="border border-slate-800 rounded-md bg-slate-900 p-4 space-y-2">
              <div className="text-xs font-semibold text-slate-200">Memory Timeline ({timeline.length} recent events)</div>
              <div className="max-h-56 overflow-y-auto border border-slate-800 rounded">
                <table className="min-w-full text-[11px] font-mono">
                  <thead className="bg-slate-950 text-slate-400 border-b border-slate-800">
                    <tr>
                      <th className="px-2.5 py-1.5 text-left">Event</th>
                      <th className="px-2.5 py-1.5 text-left">Address</th>
                      <th className="px-2.5 py-1.5 text-right">Size</th>
                      <th className="px-2.5 py-1.5 text-right">Seg</th>
                      <th className="px-2.5 py-1.5 text-right">Stream</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {timeline.slice(-30).reverse().map((ev, i) => (
                      <tr key={i} className="hover:bg-slate-800/50">
                        <td className="px-2.5 py-1 text-sky-400">{ev.event_type}</td>
                        <td className="px-2.5 py-1 text-slate-300">{ev.address ? fmtHex(ev.address) : '—'}</td>
                        <td className="px-2.5 py-1 text-right text-slate-200">{fmtBytes(ev.size)}</td>
                        <td className="px-2.5 py-1 text-right text-slate-400">{ev.segment_id || '—'}</td>
                        <td className="px-2.5 py-1 text-right text-slate-400">{ev.stream_id ? `0x${ev.stream_id.toString(16)}` : 'default'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          {/* Right Column: Block Inspector + Decision Explainer */}
          <div className="space-y-4">
            <div className="border border-slate-800 rounded-md bg-slate-900 p-4 space-y-3">
              <div className="text-xs font-semibold text-slate-200">Block Inspector</div>
              {selectedBlock ? (
                <dl className="grid grid-cols-2 gap-y-2 text-xs font-mono">
                  <dt className="text-slate-400">Address</dt>
                  <dd className="text-sky-400 text-right">{fmtHex(selectedBlock.address)}</dd>
                  <dt className="text-slate-400">State</dt>
                  <dd className="text-right text-slate-100">{selectedBlock.state}</dd>
                  <dt className="text-slate-400">Allocated Size</dt>
                  <dd className="text-right text-slate-100">{fmtBytes(selectedBlock.size)}</dd>
                  <dt className="text-slate-400">Requested Size</dt>
                  <dd className="text-right text-slate-100">{fmtBytes(selectedBlock.requested_size)}</dd>
                  <dt className="text-slate-400">Segment / Device</dt>
                  <dd className="text-right text-slate-200">#{selectedBlock.segment_id} / GPU {selectedBlock.device_id}</dd>
                  <dt className="text-slate-400">Stream ID</dt>
                  <dd className="text-right text-slate-200">{selectedBlock.stream_id ? `0x${selectedBlock.stream_id.toString(16)}` : 'default'}</dd>
                  <dt className="text-slate-400">Lifetime Class</dt>
                  <dd className="text-right text-slate-200">
                    {selectedBlock.lifetime_class === 1 ? 'Short-Lived' : selectedBlock.lifetime_class === 2 ? 'Long-Lived' : 'Neutral'}
                  </dd>
                  <dt className="text-slate-400">Splits / Coalesces</dt>
                  <dd className="text-right text-slate-200">{selectedBlock.split_generations} / {selectedBlock.coalesce_generations}</dd>
                </dl>
              ) : (
                <div className="text-xs text-slate-500">Click any block in a segment to inspect its metadata.</div>
              )}
            </div>

            <div className="border border-slate-800 rounded-md bg-slate-900 p-4 space-y-2.5">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
                <SearchCheck className="w-4 h-4 text-sky-400" />
                Allocator Decision Explainer
              </div>
              <div className="max-h-72 overflow-y-auto space-y-2">
                {decisions.slice(0, 15).map((d, idx) => (
                  <div key={idx} className="border border-slate-800 rounded p-2.5 bg-slate-950/70 text-[11px] space-y-1">
                    <div className="flex items-center justify-between font-mono">
                      <span className="text-sky-400">{d.strategy}</span>
                      <span className="text-slate-400">Req {fmtBytes(d.requested_size)} → Aligned {fmtBytes(d.aligned_size)}</span>
                    </div>
                    <div className="text-slate-200">{d.reason}</div>
                    <div className="font-mono text-slate-400 flex justify-between">
                      <span>Scanned: {d.candidates_scanned}</span>
                      <span>
                        {d.cuda_malloc_required
                          ? 'cudaMalloc'
                          : `${fmtHex(d.selected_address)} (${d.was_split ? 'split' : 'exact'})`}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
