import React, { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { fetchComparison, fetchExperiments } from '../services/api';
import type { ComparisonData, ExperimentSummary } from '../types/api';

const COLORS = {
  naive_cuda: '#94a3b8',
  pytorch_native: '#334155',
  gpu_aware: '#2563eb',
};

function pivotByKey(
  rows: Record<string, unknown>[],
  groupKey: string,
  valueKey: string,
): Record<string, unknown>[] {
  const map = new Map<string, Record<string, unknown>>();
  rows.forEach((r) => {
    const g = String(r[groupKey]);
    if (!map.has(g)) map.set(g, { [groupKey]: g });
    const entry = map.get(g)!;
    entry[String(r.allocator)] = Number(r[valueKey] ?? 0);
  });
  return Array.from(map.values());
}

export const AllocatorComparisonPage: React.FC = () => {
  const [data, setData] = useState<ComparisonData | null>(null);
  const [experiments, setExperiments] = useState<ExperimentSummary[]>([]);
  const [selectedSources, setSelectedSources] = useState<Record<string, string>>({});

  const loadComparison = async (overrides?: Record<string, string>) => {
    const [comp, exps] = await Promise.all([fetchComparison(overrides), fetchExperiments()]);
    setData(comp);
    setExperiments(exps.filter((e) => e.status === 'Completed' && e.has_results));
  };

  useEffect(() => {
    loadComparison();
  }, []);

  if (!data) {
    return <div className="text-sm text-slate-500">Loading cross-allocator comparison...</div>;
  }

  const allocLatData = pivotByKey(data.allocation, 'size_label', 'mean_alloc_us');
  const freeLatData = pivotByKey(data.allocation, 'size_label', 'mean_free_us');
  const intFragData = pivotByKey(data.fragmentation, 'pattern', 'internal_frag_pct');
  const extFragData = pivotByKey(data.fragmentation, 'pattern', 'external_frag_pct');
  const resVramData = pivotByKey(data.fragmentation, 'pattern', 'reserved_mb');
  const hitRateData = pivotByKey(data.reuse, 'workload', 'cache_hit_rate_pct');
  const mallocReuseData = pivotByKey(data.reuse, 'workload', 'cuda_malloc_calls_mean');
  const concThroughputData = pivotByKey(data.concurrent, 'num_streams', 'throughput_ops_s');
  const trainStepData = pivotByKey(data.training, 'model', 'mean_step_ms');
  const trainPeakData = pivotByKey(data.training, 'model', 'peak_reserved_mb');

  const handleSourceChange = (category: string, val: string) => {
    const next = { ...selectedSources, [`${category}_id`]: val };
    setSelectedSources(next);
    loadComparison(next);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-slate-900">Allocator Comparison</h1>
          <p className="text-sm text-slate-500">
            Three-way comparison of <span className="font-mono">naive_cuda</span>,{' '}
            <span className="font-mono">pytorch_native</span>, and{' '}
            <span className="font-mono">gpu_aware</span> across all 5 benchmark suites.
          </p>
        </div>

        {/* Run Selector */}
        <div className="flex flex-wrap gap-2 text-xs">
          {(['allocation', 'fragmentation', 'reuse', 'concurrent', 'training'] as const).map((cat) => {
            const compatible = experiments.filter((e) => e.experiment_type === cat);
            return (
              <select
                key={cat}
                value={selectedSources[`${cat}_id`] ?? data.sources[cat] ?? 'baseline'}
                onChange={(e) => handleSourceChange(cat, e.target.value)}
                className="px-2 py-1 border border-slate-200 rounded bg-white font-mono text-[11px]"
                title={`Select ${cat} source`}
              >
                <option value="baseline">{cat}: baseline</option>
                {compatible.map((e) => (
                  <option key={e.experiment_id} value={e.experiment_id}>
                    {cat}: {e.experiment_id}
                  </option>
                ))}
              </select>
            );
          })}
        </div>
      </div>

      {/* 3-Column Allocator Summary */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {[
          {
            name: 'naive_cuda',
            role: 'Baseline A — Direct cudaMalloc/cudaFree',
            points: data.findings.naive_cuda_bottlenecks.slice(0, 3),
          },
          {
            name: 'pytorch_native',
            role: 'Baseline B — PyTorch CUDACachingAllocator',
            points: data.findings.pytorch_native_advantages.slice(0, 3),
          },
          {
            name: 'gpu_aware',
            role: 'Proposed C — Custom 512 B Pool Allocator',
            points: data.findings.gpu_aware_advantages.slice(0, 3),
          },
        ].map((col) => (
          <div key={col.name} className="border border-slate-200 rounded-md p-4 bg-slate-50/60">
            <div className="font-mono text-sm font-semibold text-slate-900">{col.name}</div>
            <div className="text-xs text-slate-500 mb-2">{col.role}</div>
            <ul className="space-y-1 text-xs text-slate-700 list-disc pl-4">
              {col.points.map((pt, i) => (
                <li key={i}>{pt}</li>
              ))}
            </ul>
          </div>
        ))}
      </div>

      {/* 10 Required Research Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {[
          { title: '1. Allocation Latency Mean (µs)', data: allocLatData, xKey: 'size_label' },
          { title: '2. Deallocation Latency Mean (µs)', data: freeLatData, xKey: 'size_label' },
          { title: '3. Internal Fragmentation (%)', data: intFragData, xKey: 'pattern' },
          { title: '4. External Fragmentation (%)', data: extFragData, xKey: 'pattern' },
          { title: '5. VRAM Reservation Footprint (MiB)', data: resVramData, xKey: 'pattern' },
          { title: '6. CUDA Allocation Frequency (Reuse)', data: mallocReuseData, xKey: 'workload' },
          { title: '7. Cache Hit Rate (%)', data: hitRateData, xKey: 'workload' },
          { title: '8. Concurrent Throughput (ops/s)', data: concThroughputData, xKey: 'num_streams' },
          { title: '9. Training Step Time (ms)', data: trainStepData, xKey: 'model' },
          { title: '10. Peak Reserved VRAM in Training (MiB)', data: trainPeakData, xKey: 'model' },
        ].map((chart) => (
          <div key={chart.title} className="border border-slate-200 rounded-md p-4 bg-white">
            <h3 className="text-xs font-semibold text-slate-800 mb-3">{chart.title}</h3>
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chart.data}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey={chart.xKey} tick={{ fontSize: 10 }} stroke="#64748b" />
                  <YAxis tick={{ fontSize: 10 }} stroke="#64748b" />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="naive_cuda" name="naive_cuda" fill={COLORS.naive_cuda} isAnimationActive={false} />
                  <Bar dataKey="pytorch_native" name="pytorch_native" fill={COLORS.pytorch_native} isAnimationActive={false} />
                  <Bar dataKey="gpu_aware" name="gpu_aware" fill={COLORS.gpu_aware} isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};
