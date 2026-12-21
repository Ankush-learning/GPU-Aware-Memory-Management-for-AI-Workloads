import React, { useEffect, useState } from 'react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { CheckCircle2, AlertTriangle, RefreshCw } from 'lucide-react';
import {
  fetchAllocators,
  fetchEnvironment,
  fetchGpuInfo,
  fetchGpuMemory,
  fetchGpuMetrics,
  fetchWorkloadIntelligence,
  wsUrl,
} from '../services/api';
import type { AllocatorStatus, EnvironmentDetection, GpuInfo, GpuMetrics } from '../types/api';
import { StatCard } from '../components/StatCard';

interface TelemetryPoint {
  time: string;
  gpuUtil: number | null;
  vramUsed: number | null;
}

export const GpuOverviewPage: React.FC = () => {
  const [env, setEnv] = useState<EnvironmentDetection | null>(null);
  const [gpuInfo, setGpuInfo] = useState<GpuInfo | null>(null);
  const [metrics, setMetrics] = useState<GpuMetrics | null>(null);
  const [allocators, setAllocators] = useState<AllocatorStatus[]>([]);
  const [torchMem, setTorchMem] = useState<Record<string, number | null> | null>(null);
  const [workload, setWorkload] = useState<Record<string, unknown> | null>(null);
  const [history, setHistory] = useState<TelemetryPoint[]>([]);
  const [loading, setLoading] = useState(true);

  const loadInitial = async () => {
    setLoading(true);
    try {
      const [e, g, m, a, gm, wk] = await Promise.all([
        fetchEnvironment(),
        fetchGpuInfo(),
        fetchGpuMetrics(),
        fetchAllocators(),
        fetchGpuMemory(),
        fetchWorkloadIntelligence(),
      ]);
      setEnv(e);
      setGpuInfo(g);
      setMetrics(m);
      setAllocators(a);
      setTorchMem(gm.torch_cuda_memory);
      setWorkload(wk.workload ?? null);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadInitial();
    const ws = new WebSocket(wsUrl('/ws/gpu'));
    ws.onmessage = (evt) => {
      try {
        const data: GpuMetrics = JSON.parse(evt.data);
        setMetrics(data);
        const label = new Date(data.timestamp_utc).toLocaleTimeString([], {
          hour12: false,
          minute: '2-digit',
          second: '2-digit',
        });
        setHistory((prev) => [
          ...prev.slice(-29),
          {
            time: label,
            gpuUtil: data.gpu_utilization_pct,
            vramUsed: data.vram_used_mib,
          },
        ]);
      } catch {
        // ignore
      }
    };
    return () => ws.close();
  }, []);

  if (loading && !env) {
    return <div className="text-sm text-slate-400">Loading GPU environment telemetry...</div>;
  }

  // Project-defined heuristic (NOT an official NVIDIA metric)
  const vramRatio =
    metrics?.vram_used_mib != null && metrics?.vram_total_mib
      ? metrics.vram_used_mib / metrics.vram_total_mib
      : null;
  const extFrag = workload ? Number(workload.external_fragmentation ?? 0) : 0;
  const pressureScore = vramRatio != null ? Math.min(1, 0.7 * vramRatio + 0.3 * extFrag) : null;
  const oomRisk =
    pressureScore == null ? null : pressureScore >= 0.8 ? 'High' : pressureScore >= 0.5 ? 'Moderate' : 'Low';

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h1 className="text-xl font-semibold text-slate-100">GPU &amp; Environment Overview</h1>
        <button
          onClick={loadInitial}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded border border-slate-700 bg-slate-900 text-xs font-medium text-slate-200 hover:bg-slate-800"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          Refresh
        </button>
      </div>

      {env && (
        <div
          className={`border rounded-md p-4 flex items-start justify-between gap-4 ${
            env.readiness.ready_for_all_allocators
              ? 'border-emerald-500/30 bg-emerald-500/10'
              : 'border-amber-500/30 bg-amber-500/10'
          }`}
        >
          <div className="flex items-start gap-3">
            {env.readiness.ready_for_all_allocators ? (
              <CheckCircle2 className="w-5 h-5 text-emerald-400 mt-0.5" />
            ) : (
              <AlertTriangle className="w-5 h-5 text-amber-400 mt-0.5" />
            )}
            <div>
              <div className="text-sm font-semibold text-slate-100">{env.readiness.status_label}</div>
              {env.readiness.missing_requirements.length > 0 && (
                <div className="text-xs text-slate-300 mt-0.5">
                  Missing: {env.readiness.missing_requirements.join(', ')}
                </div>
              )}
            </div>
          </div>
          <div className="text-xs font-mono text-slate-300 text-right shrink-0">
            <div>Python {env.python_version} ({env.python_bits}-bit)</div>
            <div>PyTorch {env.pytorch_version ?? 'Unavailable'} | CUDA {env.pytorch_cuda_version ?? 'Unavailable'}</div>
          </div>
        </div>
      )}

      {/* Hardware Monitoring Section */}
      <section className="space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="text-xs font-semibold text-slate-400 uppercase tracking-wide">
            Hardware Monitoring (nvidia-smi) &amp; Project Pressure Heuristic
          </h2>
          <span className="text-xs text-slate-500">Source: {metrics?.metric_source ?? 'unavailable'}</span>
        </div>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          <StatCard
            label="GPU Model"
            value={gpuInfo?.model}
            sublabel={gpuInfo?.manufacturer ? `${gpuInfo.manufacturer} • SM ${gpuInfo.compute_capability ?? 'N/A'}` : 'No GPU'}
            badge="Hardware"
          />
          <StatCard
            label="VRAM Used / Free / Total"
            value={metrics?.vram_used_mib != null ? `${metrics.vram_used_mib} / ${metrics.vram_free_mib}` : null}
            unit="MiB"
            sublabel={gpuInfo?.vram_total_mib ? `Total: ${gpuInfo.vram_total_mib} MiB (${gpuInfo.driver_model ?? 'GPU'})` : undefined}
            badge="Hardware"
          />
          <StatCard
            label="GPU Util / Temp"
            value={metrics?.gpu_utilization_pct}
            unit="%"
            sublabel={`Temp: ${metrics?.temperature_c != null ? `${metrics.temperature_c} °C` : 'Unavailable'}`}
            badge="Live"
          />
          <StatCard
            label="Project Pressure Heuristic"
            value={pressureScore != null ? `${(pressureScore * 100).toFixed(0)}% (${oomRisk} OOM Risk)` : null}
            sublabel="0.7*VRAM + 0.3*ExtFrag (non-NVIDIA)"
            badge="Heuristic"
          />
        </div>
      </section>

      {/* Live Telemetry Charts */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="border border-slate-800 rounded-md p-4 bg-slate-900">
          <div className="text-xs font-semibold text-slate-200 mb-3">Live GPU Utilization (%)</div>
          <div className="h-52">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={history}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="time" tick={{ fontSize: 11, fill: '#94a3b8' }} stroke="#475569" />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: '#94a3b8' }} stroke="#475569" />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f1f5f9' }} />
                <Line type="monotone" dataKey="gpuUtil" name="GPU Util (%)" stroke="#0ea5e9" dot={false} strokeWidth={2} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="border border-slate-800 rounded-md p-4 bg-slate-900">
          <div className="text-xs font-semibold text-slate-200 mb-3">Live Physical VRAM Used (MiB)</div>
          <div className="h-52">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={history}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="time" tick={{ fontSize: 11, fill: '#94a3b8' }} stroke="#475569" />
                <YAxis tick={{ fontSize: 11, fill: '#94a3b8' }} stroke="#475569" />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', color: '#f1f5f9' }} />
                <Line type="monotone" dataKey="vramUsed" name="VRAM Used (MiB)" stroke="#10b981" dot={false} strokeWidth={2} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* Software & Allocators */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="border border-slate-800 rounded-md p-4 bg-slate-900">
          <h2 className="text-xs font-semibold text-slate-200 uppercase tracking-wide mb-3">Software &amp; Toolchain</h2>
          <dl className="grid grid-cols-2 gap-y-2 text-xs">
            <dt className="text-slate-400">CUDA Runtime (PyTorch)</dt>
            <dd className="font-mono text-slate-100">{env?.cuda_runtime_available ? `Available (${env.pytorch_cuda_version})` : 'Unavailable'}</dd>
            <dt className="text-slate-400">Allocator Shared Library</dt>
            <dd className="font-mono text-slate-100">{env?.allocator_dll_available ? 'Available' : 'Unavailable'}</dd>
            <dt className="text-slate-400">gpu_aware Package</dt>
            <dd className="font-mono text-slate-100">{env?.package_installed ? `v${env.package_version}` : 'Not Installed'}</dd>
            <dt className="text-slate-400">CMake</dt>
            <dd className="font-mono text-slate-100">{env?.cmake_available ? env.cmake_version : 'Unavailable'}</dd>
            <dt className="text-slate-400">Backend PyTorch Allocator</dt>
            <dd className="font-mono text-slate-100">
              {torchMem?.allocated_mib != null
                ? `Alloc ${torchMem.allocated_mib} / Res ${torchMem.reserved_mib} MiB`
                : 'Unavailable'}
            </dd>
          </dl>
        </div>

        <div className="border border-slate-800 rounded-md p-4 bg-slate-900">
          <h2 className="text-xs font-semibold text-slate-200 uppercase tracking-wide mb-3">Allocators</h2>
          <div className="space-y-2">
            {allocators.map((a) => (
              <div key={a.name} className="border border-slate-800 rounded px-3 py-2 bg-slate-950/60 flex items-center justify-between">
                <span className="font-mono text-xs font-semibold text-slate-100">{a.name}</span>
                <span
                  className={`text-[11px] font-medium px-2 py-0.5 rounded border ${
                    a.available
                      ? 'bg-emerald-500/15 text-emerald-400 border-emerald-500/30'
                      : 'bg-red-500/15 text-red-400 border-red-500/30'
                  }`}
                >
                  {a.available ? 'Available' : 'Unavailable'}
                </span>
              </div>
            ))}
          </div>
        </div>
      </section>
    </div>
  );
};
