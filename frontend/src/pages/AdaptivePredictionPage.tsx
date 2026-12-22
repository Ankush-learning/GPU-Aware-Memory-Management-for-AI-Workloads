import React, { useEffect, useState } from 'react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Play, RefreshCw } from 'lucide-react';
import {
  fetchAdaptiveHistory,
  fetchAdaptiveStatus,
  fetchAdaptiveUpdates,
  runAdaptiveBenchmark,
} from '../services/api';

interface PredictionPoint {
  op_index: number;
  model_version: number;
  alloc_mb: number;
  predicted_mb: number;
  actual_mb: number;
  abs_error_mb: number;
  confidence: number;
  reclaimed_mb: number;
}

interface UpdateEvent {
  update_index: number;
  timestamp_utc: string;
  status: string;
  reason: string;
  model_version: number;
  mae_before_mb?: number;
  mae_after_mb?: number;
  reclaim_threshold_mb?: number;
  samples_used: number;
  update_latency_ms: number;
  op_index?: number;
}

export const AdaptivePredictionPage: React.FC = () => {
  const [status, setStatus] = useState<any>(null);
  const [history, setHistory] = useState<PredictionPoint[]>([]);
  const [updates, setUpdates] = useState<UpdateEvent[]>([]);
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadAll = async () => {
    try {
      setError(null);
      const [st, hist, upd] = await Promise.all([
        fetchAdaptiveStatus(),
        fetchAdaptiveHistory(),
        fetchAdaptiveUpdates(),
      ]);
      setStatus(st);
      setHistory(hist.prediction_history ?? []);
      setUpdates(upd.update_history ?? []);
    } catch (err: any) {
      setError(err?.message ?? 'Failed to load adaptive predictor telemetry.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadAll();
  }, []);

  const handleRun = async () => {
    setRunning(true);
    setError(null);
    try {
      await runAdaptiveBenchmark();
      setTimeout(loadAll, 2500);
    } catch (err: any) {
      setError(err?.response?.data?.detail ?? err?.message ?? 'Failed to start adaptive benchmark.');
    } finally {
      setRunning(false);
    }
  };

  const latest = status?.latest_prediction;
  const benchRows: any[] = status?.benchmark_rows ?? [];
  const adaptiveRow = benchRows.find((r) => r.allocator === 'gpu_aware_adaptive');
  const staticRow = benchRows.find((r) => r.allocator === 'gpu_aware_static');
  const updateMarkers = updates.filter((u) => u.status === 'updated' && u.op_index);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-slate-900">
            Adaptive Prediction (Online Ridge Regression)
          </h1>
          <p className="text-sm text-slate-600 mt-0.5">
            Periodic batched online learning from C++ allocation traces with horizon-delayed outcome pairing and automatic rollback safeguards.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <span className="px-2.5 py-1 rounded text-xs font-medium bg-amber-50 text-amber-800 border border-amber-200">
            Source: Benchmark Trace Checkpoint (not live hardware telemetry)
          </span>
          <button
            onClick={loadAll}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded border border-slate-300 bg-white hover:bg-slate-50"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            Refresh
          </button>
          <button
            onClick={handleRun}
            disabled={running}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded bg-emerald-600 text-white hover:bg-emerald-700 disabled:opacity-50"
          >
            <Play className="w-3.5 h-3.5" />
            {running ? 'Starting...' : 'Run Adaptive Benchmark'}
          </button>
        </div>
      </div>

      {error && (
        <div className="p-3 rounded border border-red-200 bg-red-50 text-xs text-red-700">
          {error}
        </div>
      )}

      {/* KPI Cards */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <div className="bg-white border border-slate-200 rounded-lg p-3.5">
          <div className="text-xs text-slate-500">Current Prediction / Actual</div>
          <div className="text-lg font-semibold text-slate-900 mt-1">
            {latest ? `${latest.predicted_mb} / ${latest.actual_mb} MiB` : '—'}
          </div>
          <div className="text-[11px] text-slate-500 mt-0.5">
            Horizon: {status?.horizon_ops ?? 12} ops | Error: {latest ? `${latest.abs_error_mb} MiB` : '—'}
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-3.5">
          <div className="text-xs text-slate-500">Rolling Prediction MAE</div>
          <div className="text-lg font-semibold text-blue-700 mt-1">
            {status ? `${status.rolling_mae_mb} MiB` : '—'}
          </div>
          <div className="text-[11px] text-slate-500 mt-0.5">
            Observations: {status?.completed_observations ?? 0}
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-3.5">
          <div className="text-xs text-slate-500">Model Version & Updates</div>
          <div className="text-lg font-semibold text-emerald-700 mt-1">
            v{status?.model_version ?? 1} ({status?.update_count ?? 0} updates)
          </div>
          <div className="text-[11px] text-slate-500 mt-0.5">
            Rollbacks: {status?.rollback_count ?? 0} | Update: {status?.last_update_latency_ms ?? 0} ms
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-3.5">
          <div className="text-xs text-slate-500">Memory Reclaimed & Frag</div>
          <div className="text-lg font-semibold text-slate-900 mt-1">
            {adaptiveRow ? `${adaptiveRow.reclaimed_mb} MiB` : '—'}
          </div>
          <div className="text-[11px] text-slate-500 mt-0.5">
            Int Frag: {adaptiveRow ? `${adaptiveRow.internal_frag_pct}%` : '—'} | Reclaims: {adaptiveRow?.preemptive_reclaims ?? 0}
          </div>
        </div>
      </div>

      {/* Predicted vs Actual Chart */}
      <div className="bg-white border border-slate-200 rounded-lg p-4">
        <div className="flex items-center justify-between mb-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Predicted vs. Actual Future Peak Memory Demand (MiB)
            </h2>
            <p className="text-xs text-slate-500">
              Dashed vertical lines indicate online Ridge Regression weight updates (v1 → v{status?.model_version ?? 1}).
            </p>
          </div>
        </div>
        {loading ? (
          <div className="h-64 flex items-center justify-center text-xs text-slate-500">Loading prediction trace...</div>
        ) : history.length === 0 ? (
          <div className="h-64 flex items-center justify-center text-xs text-slate-500">
            No adaptive prediction trace recorded yet. Click "Run Adaptive Benchmark" to collect real measurements.
          </div>
        ) : (
          <ResponsiveContainer width="100%" height={290}>
            <LineChart data={history} margin={{ top: 10, right: 20, left: 4, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="op_index" tick={{ fontSize: 11 }} label={{ value: 'Operation Index', position: 'insideBottom', offset: -2, fontSize: 11 }} />
              <YAxis tick={{ fontSize: 11 }} label={{ value: 'Memory (MiB)', angle: -90, position: 'insideLeft', fontSize: 11 }} />
              <Tooltip />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              <Line type="monotone" dataKey="actual_mb" name="Actual Peak Demand (MiB)" stroke="#2563eb" strokeWidth={2} dot={false} isAnimationActive={false} />
              <Line type="monotone" dataKey="predicted_mb" name="Predicted Demand (MiB)" stroke="#10b981" strokeWidth={2} dot={false} isAnimationActive={false} />
              {updateMarkers.map((u) => (
                <ReferenceLine
                  key={u.update_index}
                  x={u.op_index}
                  stroke="#f59e0b"
                  strokeDasharray="4 4"
                  label={{ value: `v${u.model_version}`, position: 'top', fontSize: 10, fill: '#b45309' }}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        )}
      </div>

      {/* Three-Mode Comparison Table */}
      <div className="bg-white border border-slate-200 rounded-lg p-4">
        <h2 className="text-sm font-semibold text-slate-900 mb-3">
          Three-Mode Benchmark Comparison (PyTorch Native vs. Static Predictor vs. Adaptive Predictor)
        </h2>
        {benchRows.length === 0 ? (
          <div className="text-xs text-slate-500">No benchmark rows yet.</div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                  <th className="px-3 py-2">Allocator Mode</th>
                  <th className="px-3 py-2">Wall Time (ms)</th>
                  <th className="px-3 py-2">Peak Reserved (MiB)</th>
                  <th className="px-3 py-2">Phys VRAM Used (MiB)</th>
                  <th className="px-3 py-2">Preemptive Reclaims</th>
                  <th className="px-3 py-2">Reclaimed (MiB)</th>
                  <th className="px-3 py-2">Int Frag (%)</th>
                  <th className="px-3 py-2">Updates / Version</th>
                  <th className="px-3 py-2">MAE (MiB)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {benchRows.map((r) => (
                  <tr key={r.allocator} className={r.allocator === 'gpu_aware_adaptive' ? 'bg-emerald-50/50 font-semibold' : ''}>
                    <td className="px-3 py-2 font-mono">{r.allocator}</td>
                    <td className="px-3 py-2">{r.wall_ms_mean} ± {r.wall_ms_std}</td>
                    <td className="px-3 py-2">{r.peak_reserved_mb}</td>
                    <td className="px-3 py-2">{r.phys_vram_used_mb}</td>
                    <td className="px-3 py-2">{r.preemptive_reclaims}</td>
                    <td className="px-3 py-2">{r.reclaimed_mb}</td>
                    <td className="px-3 py-2">{r.internal_frag_pct}%</td>
                    <td className="px-3 py-2">{r.update_count} (v{r.model_version})</td>
                    <td className="px-3 py-2">{r.prediction_mae_mb}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Model Adaptation History & Static vs Adaptive Weights */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <h2 className="text-sm font-semibold text-slate-900 mb-2">Model Adaptation History</h2>
          {updates.length === 0 ? (
            <div className="text-xs text-slate-500">No online updates logged yet.</div>
          ) : (
            <div className="max-h-60 overflow-y-auto">
              <table className="w-full text-xs text-left">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-1.5 pr-2">Ver</th>
                    <th className="py-1.5 pr-2">Status</th>
                    <th className="py-1.5 pr-2">MAE Before → After</th>
                    <th className="py-1.5 pr-2">Thresh (MiB)</th>
                    <th className="py-1.5">Latency</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {updates.map((u) => (
                    <tr key={u.update_index}>
                      <td className="py-1.5 pr-2 font-mono">v{u.model_version}</td>
                      <td className={`py-1.5 pr-2 font-medium ${u.status === 'updated' ? 'text-emerald-700' : 'text-amber-700'}`}>
                        {u.status}
                      </td>
                      <td className="py-1.5 pr-2">
                        {u.mae_before_mb ?? '—'} → {u.mae_after_mb ?? '—'} MiB
                      </td>
                      <td className="py-1.5 pr-2">{u.reclaim_threshold_mb ?? '—'}</td>
                      <td className="py-1.5">{u.update_latency_ms} ms</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <h2 className="text-sm font-semibold text-slate-900 mb-2">Static vs. Adaptive Model Weights</h2>
          <div className="grid grid-cols-2 gap-3 text-xs">
            <div className="p-2.5 rounded bg-slate-50 border border-slate-200">
              <div className="font-semibold text-slate-700 mb-1">Static (Offline v1)</div>
              <pre className="text-[11px] text-slate-600 overflow-x-auto">
                {JSON.stringify(status?.static_weights ?? {}, null, 2)}
              </pre>
            </div>
            <div className="p-2.5 rounded bg-emerald-50/50 border border-emerald-200">
              <div className="font-semibold text-emerald-800 mb-1">
                Adaptive (Online v{status?.model_version ?? 1})
              </div>
              <pre className="text-[11px] text-slate-700 overflow-x-auto">
                {JSON.stringify(status?.adaptive_weights ?? {}, null, 2)}
              </pre>
            </div>
          </div>
          {staticRow && adaptiveRow && (
            <div className="mt-3 text-xs text-slate-600">
              Delta vs Static: Wall {adaptiveRow.wall_ms_mean} ms vs {staticRow.wall_ms_mean} ms | Peak Reserved {adaptiveRow.peak_reserved_mb} MiB vs {staticRow.peak_reserved_mb} MiB.
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
