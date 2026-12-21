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
import { fetchAblationAnalytics, fetchComparison, fetchExperiments } from '../services/api';
import type { ComparisonData, ExperimentSummary } from '../types/api';

const COLORS = {
  naive_cuda: '#64748b',
  pytorch_native: '#94a3b8',
  cuda_malloc_async: '#f59e0b',
  gpu_aware: '#0ea5e9',
  gpu_aware_adaptive: '#10b981',
  gpu_aware_full: '#a855f7',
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
  const [ablationRows, setAblationRows] = useState<Record<string, unknown>[]>([]);
  const [experiments, setExperiments] = useState<ExperimentSummary[]>([]);
  const [selectedSources, setSelectedSources] = useState<Record<string, string>>({});

  const loadComparison = async (overrides?: Record<string, string>) => {
    const [comp, exps, abl] = await Promise.all([
      fetchComparison(overrides),
      fetchExperiments(),
      fetchAblationAnalytics(),
    ]);
    setData(comp);
    setExperiments(exps.filter((e) => e.status === 'Completed' && e.has_results));
    setAblationRows(abl.rows ?? []);
  };

  useEffect(() => {
    loadComparison();
  }, []);

  if (!data) {
    return <div className="text-sm text-slate-400">Loading cross-allocator comparison...</div>;
  }

  const ablP99 = pivotByKey(ablationRows, 'workload', 'p99_us');
  const ablPeak = pivotByKey(ablationRows, 'workload', 'peak_reserved_mb');
  const allocLatData = pivotByKey(data.allocation, 'size_label', 'mean_alloc_us');
  const freeLatData = pivotByKey(data.allocation, 'size_label', 'mean_free_us');
  const intFragData = pivotByKey(data.fragmentation, 'pattern', 'internal_frag_pct');
  const extFragData = pivotByKey(data.fragmentation, 'pattern', 'external_frag_pct');
  const hitRateData = pivotByKey(data.reuse, 'workload', 'cache_hit_rate_pct');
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
          <h1 className="text-xl font-semibold text-slate-100">Allocator Comparison &amp; Ablation</h1>
          <p className="text-xs text-slate-400 mt-0.5">
            Side-by-side comparison across PyTorch Native, CUDA Async, Static GPU-Aware, and Adaptive/Full GPU-Aware.
          </p>
        </div>

        <div className="flex flex-wrap gap-2 text-xs">
          {(['allocation', 'fragmentation', 'reuse', 'concurrent', 'training'] as const).map((cat) => {
            const compatible = experiments.filter((e) => e.experiment_type === cat);
            return (
              <select
                key={cat}
                value={selectedSources[`${cat}_id`] ?? data.sources[cat] ?? 'baseline'}
                onChange={(e) => handleSourceChange(cat, e.target.value)}
                className="px-2 py-1 border border-slate-700 rounded bg-slate-900 text-slate-200 font-mono text-[11px]"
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

      {/* Ablation Charts */}
      {ablationRows.length > 0 && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="border border-slate-800 rounded-md p-4 bg-slate-900">
            <h3 className="text-xs font-semibold text-slate-200 mb-3">Ablation: P99 Latency (µs)</h3>
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={ablP99}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="workload" tick={{ fontSize: 10, fill: '#94a3b8' }} stroke="#475569" />
                  <YAxis tick={{ fontSize: 10, fill: '#94a3b8' }} stroke="#475569" />
                  <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f1f5f9' }} />
                  <Legend wrapperStyle={{ fontSize: 10 }} />
                  <Bar dataKey="pytorch_native" fill={COLORS.pytorch_native} isAnimationActive={false} />
                  <Bar dataKey="cuda_malloc_async" fill={COLORS.cuda_malloc_async} isAnimationActive={false} />
                  <Bar dataKey="gpu_aware" fill={COLORS.gpu_aware} isAnimationActive={false} />
                  <Bar dataKey="gpu_aware_adaptive" fill={COLORS.gpu_aware_adaptive} isAnimationActive={false} />
                  <Bar dataKey="gpu_aware_full" fill={COLORS.gpu_aware_full} isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="border border-slate-800 rounded-md p-4 bg-slate-900">
            <h3 className="text-xs font-semibold text-slate-200 mb-3">Ablation: Peak Reserved VRAM (MiB)</h3>
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={ablPeak}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="workload" tick={{ fontSize: 10, fill: '#94a3b8' }} stroke="#475569" />
                  <YAxis tick={{ fontSize: 10, fill: '#94a3b8' }} stroke="#475569" />
                  <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f1f5f9' }} />
                  <Legend wrapperStyle={{ fontSize: 10 }} />
                  <Bar dataKey="pytorch_native" fill={COLORS.pytorch_native} isAnimationActive={false} />
                  <Bar dataKey="cuda_malloc_async" fill={COLORS.cuda_malloc_async} isAnimationActive={false} />
                  <Bar dataKey="gpu_aware" fill={COLORS.gpu_aware} isAnimationActive={false} />
                  <Bar dataKey="gpu_aware_adaptive" fill={COLORS.gpu_aware_adaptive} isAnimationActive={false} />
                  <Bar dataKey="gpu_aware_full" fill={COLORS.gpu_aware_full} isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {/* Baseline Comparison Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {[
          { title: 'Allocation Latency Mean (µs)', data: allocLatData, xKey: 'size_label' },
          { title: 'Deallocation Latency Mean (µs)', data: freeLatData, xKey: 'size_label' },
          { title: 'Internal Fragmentation (%)', data: intFragData, xKey: 'pattern' },
          { title: 'External Fragmentation (%)', data: extFragData, xKey: 'pattern' },
          { title: 'Cache Hit Rate (%)', data: hitRateData, xKey: 'workload' },
          { title: 'Concurrent Throughput (ops/s)', data: concThroughputData, xKey: 'num_streams' },
          { title: 'Training Step Time (ms)', data: trainStepData, xKey: 'model' },
          { title: 'Peak Reserved VRAM in Training (MiB)', data: trainPeakData, xKey: 'model' },
        ].map((chart) => (
          <div key={chart.title} className="border border-slate-800 rounded-md p-4 bg-slate-900">
            <h3 className="text-xs font-semibold text-slate-200 mb-3">{chart.title}</h3>
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chart.data}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey={chart.xKey} tick={{ fontSize: 10, fill: '#94a3b8' }} stroke="#475569" />
                  <YAxis tick={{ fontSize: 10, fill: '#94a3b8' }} stroke="#475569" />
                  <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f1f5f9' }} />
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
