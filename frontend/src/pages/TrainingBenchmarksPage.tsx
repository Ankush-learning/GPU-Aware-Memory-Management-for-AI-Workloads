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
import { AlertCircle } from 'lucide-react';
import { fetchAnalyticsCategory } from '../services/api';
import type { AnalyticsCategory } from '../types/api';

export const TrainingBenchmarksPage: React.FC = () => {
  const [data, setData] = useState<AnalyticsCategory | null>(null);

  useEffect(() => {
    fetchAnalyticsCategory('training').then(setData);
  }, []);

  if (!data) {
    return <div className="text-sm text-slate-500">Loading training benchmark results...</div>;
  }

  const rows = data.rows;
  const models = Array.from(new Set(rows.map((r) => String(r.model))));

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-semibold text-slate-900">AI Model Training Benchmarks</h1>
          <p className="text-sm text-slate-500">
            End-to-end FP32 AdamW training performance on ResNet-18 and SmallTransformerLM (source:{' '}
            <span className="font-mono">{data.source_experiment_id}</span>).
          </p>
        </div>
      </div>

      <div className="border border-slate-200 bg-slate-50 rounded-md px-3.5 py-2.5 flex items-center gap-2 text-xs text-slate-700">
        <AlertCircle className="w-4 h-4 text-blue-600 shrink-0" />
        <span>
          Fewer <span className="font-mono">cudaMalloc</span> calls reduce driver overhead and reserved VRAM, though warmed step times remain compute-bound.
        </span>
      </div>

      {/* Per-Model Cards */}
      {models.map((model) => {
        const modelRows = rows.filter((r) => String(r.model) === model);
        return (
          <div key={model} className="border border-slate-200 rounded-md p-4 bg-white space-y-4">
            <div className="flex items-center justify-between border-b border-slate-200 pb-2">
              <h2 className="text-sm font-semibold text-slate-900 uppercase tracking-wide">
                Workload: {model}
              </h2>
              <span className="text-xs font-mono text-slate-500">
                BS={String(modelRows[0]?.batch_size)} | {String(modelRows[0]?.input_spec)} |{' '}
                {String(modelRows[0]?.precision)} | {String(modelRows[0]?.optimizer)}
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="min-w-full text-xs font-mono">
                <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                  <tr>
                    <th className="px-3 py-2 text-left">Allocator</th>
                    <th className="px-3 py-2 text-right">Step Time (ms)</th>
                    <th className="px-3 py-2 text-right">Throughput (samples/s)</th>
                    <th className="px-3 py-2 text-right">Peak Alloc (MiB)</th>
                    <th className="px-3 py-2 text-right">Peak Reserved (MiB)</th>
                    <th className="px-3 py-2 text-right">Phys VRAM Peak (MiB)</th>
                    <th className="px-3 py-2 text-right">cudaMalloc Calls</th>
                    <th className="px-3 py-2 text-right">Cache Hit Rate</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {modelRows.map((r) => (
                    <tr key={String(r.allocator)} className="hover:bg-slate-50">
                      <td className="px-3 py-2 font-semibold text-slate-900">{String(r.allocator)}</td>
                      <td className="px-3 py-2 text-right">
                        {String(r.mean_step_ms)} ± {String(r.std_step_ms)}
                      </td>
                      <td className="px-3 py-2 text-right">{String(r.samples_per_sec_mean)}</td>
                      <td className="px-3 py-2 text-right">{String(r.peak_allocated_mb)}</td>
                      <td className="px-3 py-2 text-right">{String(r.peak_reserved_mb)}</td>
                      <td className="px-3 py-2 text-right">{String(r.physical_vram_peak_used_mb)}</td>
                      <td className="px-3 py-2 text-right">{String(r.cuda_malloc_calls_mean)}</td>
                      <td className="px-3 py-2 text-right">{String(r.cache_hit_rate_pct)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        );
      })}

      {/* Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="border border-slate-200 rounded-md p-4 bg-white">
          <h3 className="text-xs font-semibold text-slate-800 mb-3">Throughput Comparison (samples/s)</h3>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={models.map((m) => {
                  const sub = rows.filter((r) => String(r.model) === m);
                  return {
                    model: m,
                    naive_cuda: Number(sub.find((x) => x.allocator === 'naive_cuda')?.samples_per_sec_mean ?? 0),
                    pytorch_native: Number(sub.find((x) => x.allocator === 'pytorch_native')?.samples_per_sec_mean ?? 0),
                    gpu_aware: Number(sub.find((x) => x.allocator === 'gpu_aware')?.samples_per_sec_mean ?? 0),
                    gpu_aware_predictive: Number(sub.find((x) => x.allocator === 'gpu_aware_predictive')?.samples_per_sec_mean ?? 0),
                  };
                })}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="model" tick={{ fontSize: 11 }} stroke="#64748b" />
                <YAxis tick={{ fontSize: 11 }} stroke="#64748b" />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="naive_cuda" fill="#94a3b8" isAnimationActive={false} />
                <Bar dataKey="pytorch_native" fill="#334155" isAnimationActive={false} />
                <Bar dataKey="gpu_aware" fill="#2563eb" isAnimationActive={false} />
                <Bar dataKey="gpu_aware_predictive" fill="#10b981" isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="border border-slate-200 rounded-md p-4 bg-white">
          <h3 className="text-xs font-semibold text-slate-800 mb-3">Driver cudaMalloc Calls (Training)</h3>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={models.map((m) => {
                  const sub = rows.filter((r) => String(r.model) === m);
                  return {
                    model: m,
                    naive_cuda: Number(sub.find((x) => x.allocator === 'naive_cuda')?.cuda_malloc_calls_mean ?? 0),
                    pytorch_native: Number(sub.find((x) => x.allocator === 'pytorch_native')?.cuda_malloc_calls_mean ?? 0),
                    gpu_aware: Number(sub.find((x) => x.allocator === 'gpu_aware')?.cuda_malloc_calls_mean ?? 0),
                    gpu_aware_predictive: Number(sub.find((x) => x.allocator === 'gpu_aware_predictive')?.cuda_malloc_calls_mean ?? 0),
                  };
                })}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="model" tick={{ fontSize: 11 }} stroke="#64748b" />
                <YAxis tick={{ fontSize: 11 }} stroke="#64748b" />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="naive_cuda" fill="#94a3b8" isAnimationActive={false} />
                <Bar dataKey="pytorch_native" fill="#334155" isAnimationActive={false} />
                <Bar dataKey="gpu_aware" fill="#2563eb" isAnimationActive={false} />
                <Bar dataKey="gpu_aware_predictive" fill="#10b981" isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
};
