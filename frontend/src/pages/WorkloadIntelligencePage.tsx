import React, { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { BrainCircuit } from 'lucide-react';
import { fetchWorkloadIntelligence } from '../services/api';
import { StatCard } from '../components/StatCard';

export const WorkloadIntelligencePage: React.FC = () => {
  const [data, setData] = useState<Record<string, unknown> | null>(null);

  useEffect(() => {
    fetchWorkloadIntelligence().then(setData);
  }, []);

  const wk = (data?.workload as Record<string, unknown> | null) ?? null;

  if (!wk) {
    return (
      <div className="space-y-4">
        <h1 className="text-xl font-semibold text-slate-100">Workload Intelligence</h1>
        <div className="border border-slate-800 rounded-md bg-slate-900 p-6 text-xs text-slate-400">
          No workload profile available yet. Capture a live GPU snapshot in Memory Explorer or Adaptive Policy Lab.
        </div>
      </div>
    );
  }

  const sizeDist = [
    { bucket: 'Small (<=64 KiB)', count: Number(wk.small_allocs ?? 0) },
    { bucket: 'Medium (<=1 MiB)', count: Number(wk.medium_allocs ?? 0) },
    { bucket: 'Large (>1 MiB)', count: Number(wk.large_allocs ?? 0) },
  ];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold text-slate-100 flex items-center gap-2">
          <BrainCircuit className="w-5 h-5 text-sky-400" />
          Workload Intelligence
        </h1>
        <p className="text-xs text-slate-400 mt-0.5">
          Online C++ WorkloadProfiler telemetry and deterministic classification ({String(data?.source ?? '')}).
        </p>
      </div>

      {/* Classification Banner */}
      <div className="border border-sky-500/30 bg-sky-500/10 rounded-md p-4 flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="text-xs uppercase tracking-wide text-sky-400 font-semibold">Detected Workload Class</div>
          <div className="text-lg font-semibold font-mono text-slate-100 mt-0.5">{String(wk.classification)}</div>
          <div className="text-xs text-slate-300 mt-1">Reason: {String(wk.classification_reason)}</div>
        </div>
        <div className="text-xs font-mono text-slate-300 text-right">
          <div>Observed Ops: {String(wk.total_ops_observed)}</div>
          <div>Active Streams: {String(wk.active_streams)}</div>
        </div>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <StatCard label="Alloc Frequency" value={Number(wk.alloc_freq_ops_per_sec ?? 0).toFixed(0)} unit="ops/s" />
        <StatCard label="Avg Lifetime" value={Number(wk.avg_lifetime_us ?? 0).toFixed(1)} unit="µs" />
        <StatCard label="Window Hit Rate" value={(Number(wk.cache_hit_rate ?? 0) * 100).toFixed(1)} unit="%" />
        <StatCard
          label="Predicted / Actual Pressure"
          value={`${(Number(wk.predicted_pressure ?? 0) * 100).toFixed(0)}% / ${(Number(wk.actual_pressure ?? 0) * 100).toFixed(0)}%`}
          sublabel={`Accuracy: ${(Number(wk.prediction_accuracy ?? 0) * 100).toFixed(1)}%`}
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="border border-slate-800 rounded-md bg-slate-900 p-4">
          <div className="text-xs font-semibold text-slate-200 mb-3">Allocation Size Distribution</div>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={sizeDist}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="bucket" tick={{ fontSize: 11, fill: '#94a3b8' }} stroke="#475569" />
                <YAxis tick={{ fontSize: 11, fill: '#94a3b8' }} stroke="#475569" />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f1f5f9' }} />
                <Bar dataKey="count" name="Allocations" fill="#0ea5e9" isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="border border-slate-800 rounded-md bg-slate-900 p-4 space-y-3">
          <div className="text-xs font-semibold text-slate-200">Fragmentation &amp; Size Variance</div>
          <dl className="grid grid-cols-2 gap-y-2.5 text-xs font-mono">
            <dt className="text-slate-400">Mean Tensor Size</dt>
            <dd className="text-right text-slate-100">{(Number(wk.avg_alloc_bytes ?? 0) / 1024).toFixed(1)} KiB</dd>
            <dt className="text-slate-400">Size StdDev Ratio (CV)</dt>
            <dd className="text-right text-slate-100">{Number(wk.size_stddev_ratio ?? 0).toFixed(3)}</dd>
            <dt className="text-slate-400">EMA Internal Frag</dt>
            <dd className="text-right text-slate-100">{(Number(wk.internal_fragmentation ?? 0) * 100).toFixed(2)}%</dd>
            <dt className="text-slate-400">EMA External Frag</dt>
            <dd className="text-right text-slate-100">{(Number(wk.external_fragmentation ?? 0) * 100).toFixed(2)}%</dd>
            <dt className="text-slate-400">Predictive Reclamations</dt>
            <dd className="text-right text-slate-100">{String(wk.reclamation_count)} ({(Number(wk.reclaimed_bytes_total ?? 0) / (1024 * 1024)).toFixed(2)} MiB)</dd>
          </dl>
        </div>
      </div>
    </div>
  );
};
