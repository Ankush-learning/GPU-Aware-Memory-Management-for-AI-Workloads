import React, { useEffect, useState } from 'react';
import { Info } from 'lucide-react';
import { fetchAnalyticsCategory } from '../services/api';
import type { AnalyticsCategory } from '../types/api';
import { StatCard } from '../components/StatCard';

const SIZE_CLASSES = [
  '512 B', '1 KiB', '2 KiB', '4 KiB', '8 KiB', '16 KiB', '32 KiB',
  '64 KiB', '128 KiB', '256 KiB', '512 KiB', '1 MiB', '2 MiB', '4 MiB',
  '8 MiB', '16 MiB', '32 MiB', '64 MiB', '128 MiB', '256 MiB', '512 MiB+',
];

export const MemoryVisualizerPage: React.FC = () => {
  const [data, setData] = useState<AnalyticsCategory | null>(null);
  const [selectedPattern, setSelectedPattern] = useState('long_running_sequence');
  const [selectedAllocator, setSelectedAllocator] = useState('gpu_aware');

  useEffect(() => {
    fetchAnalyticsCategory('fragmentation').then(setData);
  }, []);

  const rows = data?.rows ?? [];
  const patterns = Array.from(new Set(rows.map((r) => String(r.pattern))));
  const activeRow = rows.find(
    (r) => String(r.pattern) === selectedPattern && String(r.allocator) === selectedAllocator,
  );

  const reservedMb = Number(activeRow?.reserved_mb ?? 0);
  const allocatedMb = Number(activeRow?.allocated_mb ?? 0);
  const freeMb = Number(activeRow?.free_mb ?? 0);
  const largestFreeMb = Number(activeRow?.largest_free_mb ?? 0);
  const allocBlocks = Number(activeRow?.allocated_blocks ?? 0);
  const freeBlocks = Number(activeRow?.free_blocks ?? 0);
  const intFragPct = Number(activeRow?.internal_frag_pct ?? 0);
  const extFragPct = Number(activeRow?.external_frag_pct ?? 0);

  // Build conceptual block segments strictly proportional to aggregate allocated_blocks / free_blocks
  const totalBlocksToRender = Math.min(48, Math.max(1, allocBlocks + freeBlocks));
  const allocRatio = allocBlocks + freeBlocks > 0 ? allocBlocks / (allocBlocks + freeBlocks) : 0;
  const conceptualBlocks = Array.from({ length: totalBlocksToRender }, (_, idx) => {
    // Interleave allocated and free blocks to illustrate fragmentation when free_blocks > 1
    const isAlloc =
      freeBlocks === 0
        ? true
        : allocBlocks === 0
        ? false
        : (idx % Math.max(2, Math.round(1 / Math.min(0.5, Math.max(0.05, 1 - allocRatio))))) !== 0 &&
          idx < Math.round(totalBlocksToRender * allocRatio) + Math.floor(idx / 3);
    return { id: idx, allocated: isAlloc };
  });

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-slate-900">Memory Allocator Visualizer</h1>
          <p className="text-sm text-slate-500">
            Inspect measured fragmentation, pool footprint, and conceptual block layout across workload patterns.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <select
            value={selectedPattern}
            onChange={(e) => setSelectedPattern(e.target.value)}
            className="px-2.5 py-1.5 text-xs font-mono border border-slate-200 rounded bg-white"
          >
            {patterns.map((p) => (
              <option key={p} value={p}>{p}</option>
            ))}
          </select>
          <select
            value={selectedAllocator}
            onChange={(e) => setSelectedAllocator(e.target.value)}
            className="px-2.5 py-1.5 text-xs font-mono border border-slate-200 rounded bg-white"
          >
            <option value="gpu_aware">gpu_aware</option>
            <option value="pytorch_native">pytorch_native</option>
            <option value="naive_cuda">naive_cuda</option>
          </select>
        </div>
      </div>

      {/* Explicit Disclosure Banner */}
      <div className="border border-blue-200 bg-blue-50/60 rounded-md px-3.5 py-2.5 flex items-center gap-2 text-xs text-slate-700">
        <Info className="w-4 h-4 text-blue-600 shrink-0" />
        <span>
          Conceptual block layout derived from aggregate statistics (<span className="font-mono">{data?.source_file}</span>), not physical GPU addresses.
        </span>
      </div>

      {/* Measured Metrics Cards */}
      <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
        <StatCard label="Reserved Pool" value={reservedMb.toFixed(2)} unit="MiB" badge={selectedAllocator} />
        <StatCard label="Allocated Memory" value={allocatedMb.toFixed(2)} unit="MiB" />
        <StatCard label="Free Memory" value={freeMb.toFixed(2)} unit="MiB" sublabel={`${freeBlocks} free blocks`} />
        <StatCard label="Largest Free Block" value={largestFreeMb.toFixed(2)} unit="MiB" />
        <StatCard
          label="Internal / External Frag"
          value={`${intFragPct.toFixed(2)}% / ${extFragPct.toFixed(1)}%`}
          sublabel={`${allocBlocks} allocated blocks`}
        />
      </div>

      {/* Pool Footprint Bar */}
      <div className="border border-slate-200 rounded-md p-4 bg-white space-y-3">
        <div className="flex items-center justify-between text-xs">
          <span className="font-semibold text-slate-800">Reserved Pool Composition</span>
          <span className="font-mono text-slate-500">
            Allocated: {allocatedMb.toFixed(2)} MiB | Free: {freeMb.toFixed(2)} MiB | Total Reserved: {reservedMb.toFixed(2)} MiB
          </span>
        </div>
        <div className="w-full h-6 bg-slate-100 rounded overflow-hidden flex border border-slate-200">
          {reservedMb > 0 && (
            <>
              <div
                style={{ width: `${(allocatedMb / reservedMb) * 100}%` }}
                className="bg-blue-600 h-full transition-all"
                title={`Allocated: ${allocatedMb.toFixed(2)} MiB`}
              />
              <div
                style={{ width: `${(freeMb / reservedMb) * 100}%` }}
                className="bg-slate-300 h-full transition-all"
                title={`Free: ${freeMb.toFixed(2)} MiB`}
              />
            </>
          )}
        </div>
        <div className="flex items-center gap-4 text-xs text-slate-600">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-3 h-3 rounded-sm bg-blue-600 inline-block" /> Allocated Blocks ({allocBlocks})
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-3 h-3 rounded-sm bg-slate-300 inline-block" /> Free / Coalesced Blocks ({freeBlocks})
          </span>
        </div>
      </div>

      {/* Conceptual Block Map */}
      <div className="border border-slate-200 rounded-md p-4 bg-slate-50/50 space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-semibold text-slate-800">
            Conceptual Segment Block Layout ({selectedPattern})
          </h2>
          <span className="text-xs font-mono text-slate-500">
            Showing {totalBlocksToRender} representative blocks
          </span>
        </div>
        <div className="grid grid-cols-8 sm:grid-cols-12 md:grid-cols-16 gap-1.5">
          {conceptualBlocks.map((b) => (
            <div
              key={b.id}
              className={`h-8 rounded border text-[10px] font-mono flex items-center justify-center ${
                b.allocated
                  ? 'bg-blue-600 border-blue-700 text-white'
                  : 'bg-white border-slate-300 text-slate-500'
              }`}
              title={b.allocated ? 'Allocated Block' : 'Free Block'}
            >
              {b.allocated ? 'A' : 'F'}
            </div>
          ))}
        </div>
      </div>

      {/* 21 Size Buckets Reference */}
      <div className="border border-slate-200 rounded-md p-4 bg-white space-y-2">
        <h2 className="text-sm font-semibold text-slate-800">gpu_aware Size Classes (21 Buckets, 512 B Alignment)</h2>
        <div className="flex flex-wrap gap-1.5">
          {SIZE_CLASSES.map((sz) => (
            <span key={sz} className="px-2 py-1 rounded border border-slate-200 bg-slate-50 text-[11px] font-mono text-slate-700">
              {sz}
            </span>
          ))}
        </div>
      </div>
    </div>
  );
};
