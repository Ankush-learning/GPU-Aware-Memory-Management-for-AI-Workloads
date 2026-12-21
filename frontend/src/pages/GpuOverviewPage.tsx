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
  const [history, setHistory] = useState<TelemetryPoint[]>([]);
  const [loading, setLoading] = useState(true);

  const loadInitial = async () => {
    setLoading(true);
    try {
      const [e, g, m, a, gm] = await Promise.all([
        fetchEnvironment(),
        fetchGpuInfo(),
        fetchGpuMetrics(),
        fetchAllocators(),
        fetchGpuMemory(),
      ]);
      setEnv(e);
      setGpuInfo(g);
      setMetrics(m);
      setAllocators(a);
      setTorchMem(gm.torch_cuda_memory);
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
        // ignore parse errors
      }
    };
    return () => ws.close();
  }, []);

  if (loading && !env) {
    return <div className="text-sm text-slate-500">Loading GPU environment telemetry...</div>;
  }

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h1 className="text-xl font-semibold text-slate-900">GPU & Environment Overview</h1>
        <button
          onClick={loadInitial}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded border border-slate-200 bg-white text-xs font-medium text-slate-700 hover:bg-slate-50"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          Refresh
        </button>
      </div>

      {/* Environment Readiness Banner */}
      {env && (
        <div
          className={`border rounded-md p-4 flex items-start justify-between gap-4 ${
            env.readiness.ready_for_all_allocators
              ? 'border-emerald-200 bg-emerald-50/50'
              : 'border-amber-200 bg-amber-50/50'
          }`}
        >
          <div className="flex items-start gap-3">
            {env.readiness.ready_for_all_allocators ? (
              <CheckCircle2 className="w-5 h-5 text-emerald-600 mt-0.5" />
            ) : (
              <AlertTriangle className="w-5 h-5 text-amber-600 mt-0.5" />
            )}
            <div>
              <div className="text-sm font-semibold text-slate-900">
                {env.readiness.status_label}
              </div>
              {env.readiness.missing_requirements.length > 0 && (
                <div className="text-xs text-slate-600 mt-0.5">
                  Missing: {env.readiness.missing_requirements.join(', ')}
                </div>
              )}
            </div>
          </div>
          <div className="text-xs font-mono text-slate-600 text-right shrink-0">
            <div>Python {env.python_version} ({env.python_bits}-bit)</div>
            <div>PyTorch {env.pytorch_version ?? 'Unavailable'} | CUDA {env.pytorch_cuda_version ?? 'Unavailable'}</div>
          </div>
        </div>
      )}

      {/* Hardware Monitoring Section */}
      <section className="space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-semibold text-slate-800 uppercase tracking-wide">
            Hardware Monitoring Metrics (nvidia-smi)
          </h2>
          <span className="text-xs text-slate-500">
            Source: {metrics?.metric_source ?? 'unavailable'}
          </span>
        </div>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          <StatCard
            label="GPU Model"
            value={gpuInfo?.model}
            sublabel={gpuInfo?.manufacturer ? `${gpuInfo.manufacturer} • SM ${gpuInfo.compute_capability ?? 'N/A'}` : 'No GPU'}
            badge="Hardware"
          />
          <StatCard
            label="VRAM Capacity"
            value={gpuInfo?.vram_total_mib}
            unit="MiB"
            sublabel={gpuInfo?.driver_model ? `Driver ${gpuInfo.driver_version} (${gpuInfo.driver_model})` : undefined}
            badge="Hardware"
          />
          <StatCard
            label="GPU Utilization"
            value={metrics?.gpu_utilization_pct}
            unit="%"
            sublabel={metrics?.power_draw_w != null ? `Power: ${metrics.power_draw_w} W` : 'Power: Unavailable'}
            badge="Live"
          />
          <StatCard
            label="VRAM Used / Temp"
            value={metrics?.vram_used_mib != null ? `${metrics.vram_used_mib}` : null}
            unit="MiB"
            sublabel={`Temp: ${metrics?.temperature_c != null ? `${metrics.temperature_c} °C` : 'Unavailable'}`}
            badge="Live"
          />
        </div>
      </section>

      {/* Live Telemetry Charts */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="border border-slate-200 rounded-md p-4 bg-slate-50/50">
          <div className="text-sm font-semibold text-slate-800 mb-3">Live GPU Utilization (%)</div>
          <div className="h-52">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={history}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="time" tick={{ fontSize: 11 }} stroke="#64748b" />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} stroke="#64748b" />
                <Tooltip />
                <Line type="monotone" dataKey="gpuUtil" name="GPU Util (%)" stroke="#2563eb" dot={false} strokeWidth={2} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="border border-slate-200 rounded-md p-4 bg-slate-50/50">
          <div className="text-sm font-semibold text-slate-800 mb-3">Live Physical VRAM Used (MiB)</div>
          <div className="h-52">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={history}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="time" tick={{ fontSize: 11 }} stroke="#64748b" />
                <YAxis tick={{ fontSize: 11 }} stroke="#64748b" />
                <Tooltip />
                <Line type="monotone" dataKey="vramUsed" name="VRAM Used (MiB)" stroke="#0f172a" dot={false} strokeWidth={2} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* Software & Allocator Readiness */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="border border-slate-200 rounded-md p-4 bg-white">
          <h2 className="text-sm font-semibold text-slate-800 mb-3">Software & Build Toolchain</h2>
          <dl className="grid grid-cols-2 gap-y-2 text-xs">
            <dt className="text-slate-500">CUDA Runtime (PyTorch)</dt>
            <dd className="font-mono text-slate-900">{env?.cuda_runtime_available ? `Available (${env.pytorch_cuda_version})` : 'Unavailable'}</dd>
            <dt className="text-slate-500">Allocator Shared Library</dt>
            <dd className="font-mono text-slate-900">{env?.allocator_dll_available ? 'Available' : 'Unavailable'}</dd>
            <dt className="text-slate-500">gpu_aware Package</dt>
            <dd className="font-mono text-slate-900">{env?.package_installed ? `v${env.package_version}` : 'Not Installed'}</dd>
            <dt className="text-slate-500">CMake</dt>
            <dd className="font-mono text-slate-900">{env?.cmake_available ? env.cmake_version : 'Unavailable'}</dd>
            <dt className="text-slate-500">Backend PyTorch Allocator</dt>
            <dd className="font-mono text-slate-900">
              {torchMem?.allocated_mib != null
                ? `Alloc ${torchMem.allocated_mib} MiB / Res ${torchMem.reserved_mib} MiB`
                : 'Unavailable'}
            </dd>
          </dl>
        </div>

        <div className="border border-slate-200 rounded-md p-4 bg-white">
          <h2 className="text-sm font-semibold text-slate-800 mb-3">Allocators</h2>
          <div className="space-y-2">
            {allocators.map((a) => (
              <div key={a.name} className="border border-slate-200 rounded px-3 py-2 bg-slate-50/50 flex items-center justify-between">
                <span className="font-mono text-xs font-semibold text-slate-900">{a.name}</span>
                <span
                  className={`text-[11px] font-medium px-2 py-0.5 rounded border ${
                    a.available
                      ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                      : 'bg-red-50 text-red-700 border-red-200'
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
