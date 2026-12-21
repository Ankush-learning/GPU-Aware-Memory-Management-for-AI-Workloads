import React, { useEffect, useState } from 'react';
import { Play, Sliders } from 'lucide-react';
import { fetchAdaptivePolicy, updateAdaptivePolicy } from '../services/api';
import { StatCard } from '../components/StatCard';

export const AdaptivePolicyLabPage: React.FC = () => {
  const [state, setState] = useState<Record<string, unknown> | null>(null);
  const [enableAdaptive, setEnableAdaptive] = useState(true);
  const [enablePredictive, setEnablePredictive] = useState(true);
  const [enableLifetime, setEnableLifetime] = useState(true);
  const [pressureThreshold, setPressureThreshold] = useState(0.75);
  const [retentionThreshold, setRetentionThreshold] = useState(0.65);
  const [probe, setProbe] = useState('bursty');
  const [running, setRunning] = useState(false);

  const loadPolicy = async () => {
    const res = await fetchAdaptivePolicy();
    setState(res);
    const ac = res.adaptive_config;
    if (ac) {
      setEnableAdaptive(Boolean(ac.enable_adaptive));
      setEnablePredictive(Boolean(ac.enable_predictive_reclamation));
      setEnableLifetime(Boolean(ac.enable_lifetime_awareness));
      setPressureThreshold(Number(ac.pressure_threshold ?? 0.75));
      setRetentionThreshold(Number(ac.retention_threshold ?? 0.65));
    }
  };

  useEffect(() => {
    loadPolicy();
  }, []);

  const runWithPolicy = async () => {
    setRunning(true);
    try {
      const res = await updateAdaptivePolicy({
        enable_adaptive: enableAdaptive,
        enable_predictive_reclamation: enablePredictive,
        enable_lifetime_awareness: enableLifetime,
        enable_telemetry_logs: true,
        pressure_threshold: pressureThreshold,
        retention_threshold: retentionThreshold,
        workload_probe: probe,
      });
      setState(res);
    } finally {
      setRunning(false);
    }
  };

  const pol = (state?.policy as Record<string, unknown> | undefined) ?? {};
  const wk = (state?.workload as Record<string, unknown> | undefined) ?? {};
  const history = (state?.policy_history as Record<string, unknown>[] | undefined) ?? [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold text-slate-100 flex items-center gap-2">
          <Sliders className="w-5 h-5 text-sky-400" />
          Adaptive Policy Lab
        </h1>
        <p className="text-xs text-slate-400 mt-0.5">
          Configure static vs. adaptive allocation, predictive reclamation, and lifetime-aware placement, and evaluate on real GPU probes.
        </p>
      </div>

      {/* Controls */}
      <div className="border border-slate-800 rounded-md bg-slate-900 p-4 space-y-4">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
          <label className="flex items-center gap-2 cursor-pointer">
            <input type="checkbox" checked={enableAdaptive} onChange={(e) => setEnableAdaptive(e.target.checked)} />
            <span>Adaptive Policy Mode (unchecked = Static)</span>
          </label>
          <label className="flex items-center gap-2 cursor-pointer">
            <input type="checkbox" checked={enablePredictive} onChange={(e) => setEnablePredictive(e.target.checked)} />
            <span>Predictive Reclamation</span>
          </label>
          <label className="flex items-center gap-2 cursor-pointer">
            <input type="checkbox" checked={enableLifetime} onChange={(e) => setEnableLifetime(e.target.checked)} />
            <span>Lifetime-Aware Placement</span>
          </label>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
          <div>
            <label className="block text-slate-400 mb-1">Pressure Threshold ({pressureThreshold})</label>
            <input
              type="range"
              min={0.3}
              max={0.95}
              step={0.05}
              value={pressureThreshold}
              onChange={(e) => setPressureThreshold(Number(e.target.value))}
              className="w-full"
            />
          </div>
          <div>
            <label className="block text-slate-400 mb-1">Retention Threshold ({retentionThreshold})</label>
            <input
              type="range"
              min={0.2}
              max={0.9}
              step={0.05}
              value={retentionThreshold}
              onChange={(e) => setRetentionThreshold(Number(e.target.value))}
              className="w-full"
            />
          </div>
          <div className="flex items-end gap-2">
            <select
              value={probe}
              onChange={(e) => setProbe(e.target.value)}
              className="flex-1 px-2.5 py-1.5 font-mono bg-slate-950 border border-slate-700 rounded text-slate-200"
            >
              <option value="stable">stable</option>
              <option value="bursty">bursty</option>
              <option value="variable_size">variable_size</option>
              <option value="high_churn">high_churn</option>
              <option value="multi_stream">multi_stream</option>
            </select>
            <button
              disabled={running}
              onClick={runWithPolicy}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-sky-600 text-white font-medium hover:bg-sky-500 disabled:opacity-50"
            >
              <Play className="w-3.5 h-3.5" />
              {running ? 'Running...' : 'Run Probe'}
            </button>
          </div>
        </div>
      </div>

      {/* Active Policy Parameters */}
      <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
        <StatCard label="Search Strategy" value={String(pol.search_strategy ?? 'BestFit')} />
        <StatCard label="Min Split Bytes" value={String(pol.min_split_bytes ?? 512)} unit="B" />
        <StatCard label="Small Slab" value={((Number(pol.small_slab_bytes ?? 2097152)) / (1024 * 1024)).toFixed(1)} unit="MiB" />
        <StatCard label="Retention Ratio" value={Number(pol.retention_threshold ?? 0.65).toFixed(2)} />
        <StatCard label="Predicted Pressure" value={`${(Number(wk.predicted_pressure ?? 0) * 100).toFixed(0)}%`} />
      </div>

      {/* Policy Change History */}
      <div className="border border-slate-800 rounded-md bg-slate-900 p-4 space-y-2">
        <div className="text-xs font-semibold text-slate-200">Policy Change History ({history.length})</div>
        {history.length === 0 ? (
          <div className="text-xs text-slate-500">No dynamic policy changes recorded in the current snapshot.</div>
        ) : (
          <div className="overflow-x-auto">
            <table className="min-w-full text-xs font-mono">
              <thead className="bg-slate-950 text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="px-2.5 py-1.5 text-left">Workload</th>
                  <th className="px-2.5 py-1.5 text-left">Parameter</th>
                  <th className="px-2.5 py-1.5 text-left">Change</th>
                  <th className="px-2.5 py-1.5 text-left">Trigger</th>
                  <th className="px-2.5 py-1.5 text-left">Reason</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {history.map((h, i) => (
                  <tr key={i}>
                    <td className="px-2.5 py-1.5 text-sky-400">{String(h.workload_class)}</td>
                    <td className="px-2.5 py-1.5 text-slate-200">{String(h.parameter)}</td>
                    <td className="px-2.5 py-1.5 text-emerald-400">{String(h.previous_value)} → {String(h.new_value)}</td>
                    <td className="px-2.5 py-1.5 text-slate-400">{String(h.trigger_metric)}</td>
                    <td className="px-2.5 py-1.5 text-slate-300 font-sans">{String(h.reason)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
