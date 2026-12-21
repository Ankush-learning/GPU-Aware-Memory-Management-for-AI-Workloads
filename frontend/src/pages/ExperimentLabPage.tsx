import React, { useEffect, useRef, useState } from 'react';
import { Play, Settings2, Square, Terminal, CheckCircle2, XCircle } from 'lucide-react';
import {
  cancelExperiment,
  fetchExperimentCatalog,
  fetchExperimentResults,
  fetchExperiments,
  runExperiment,
  wsUrl,
} from '../services/api';
import type {
  AllocatorName,
  ExperimentCatalogItem,
  ExperimentSummary,
  ExperimentType,
} from '../types/api';
import { StatusBadge } from '../components/StatusBadge';

const ALL_ALLOCATORS: AllocatorName[] = ['naive_cuda', 'pytorch_native', 'gpu_aware'];

export const ExperimentLabPage: React.FC = () => {
  const [catalog, setCatalog] = useState<ExperimentCatalogItem[]>([]);
  const [experiments, setExperiments] = useState<ExperimentSummary[]>([]);
  const [configuring, setConfiguring] = useState<ExperimentCatalogItem | null>(null);
  const [selectedAllocators, setSelectedAllocators] = useState<AllocatorName[]>(ALL_ALLOCATORS);
  const [paramValues, setParamValues] = useState<Record<string, unknown>>({});
  const [runLabel, setRunLabel] = useState('');
  const [activeExp, setActiveExp] = useState<ExperimentSummary | null>(null);
  const [logs, setLogs] = useState<string[]>([]);
  const [resultsRows, setResultsRows] = useState<Record<string, unknown>[]>([]);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const wsRef = useRef<WebSocket | null>(null);

  const loadData = async () => {
    const [cat, exps] = await Promise.all([fetchExperimentCatalog(), fetchExperiments()]);
    setCatalog(cat);
    setExperiments(exps);
    const running = exps.find((e) => e.status === 'Running' || e.status === 'Queued');
    if (running && !activeExp) {
      attachToExperiment(running);
    }
  };

  useEffect(() => {
    loadData();
    return () => {
      wsRef.current?.close();
    };
  }, []);

  const attachToExperiment = (exp: ExperimentSummary) => {
    setActiveExp(exp);
    setLogs([]);
    setResultsRows([]);
    wsRef.current?.close();

    const ws = new WebSocket(wsUrl(`/ws/experiments/${exp.experiment_id}`));
    wsRef.current = ws;
    ws.onmessage = async (evt) => {
      try {
        const msg = JSON.parse(evt.data);
        if (msg.type === 'snapshot') {
          const lines = [msg.stdout, msg.stderr].filter(Boolean).join('\n').split('\n').filter(Boolean);
          setLogs(lines);
          if (msg.status === 'Completed') {
            const res = await fetchExperimentResults(exp.experiment_id);
            setResultsRows(res.rows || []);
          }
        } else if (msg.type === 'log') {
          setLogs((prev) => [...prev.slice(-300), `[${msg.stream}] ${msg.line}`]);
        } else if (msg.type === 'status') {
          setActiveExp((prev) =>
            prev
              ? {
                  ...prev,
                  status: msg.status,
                  duration_seconds: msg.duration_seconds ?? prev.duration_seconds,
                  error_message: msg.error_message ?? prev.error_message,
                }
              : prev,
          );
          await loadData();
          if (msg.status === 'Completed') {
            try {
              const res = await fetchExperimentResults(exp.experiment_id);
              setResultsRows(res.rows || []);
            } catch {
              // ignore
            }
          }
        }
      } catch {
        // ignore
      }
    };
  };

  const openConfigure = (item: ExperimentCatalogItem) => {
    const defaults: Record<string, unknown> = {};
    item.parameters.forEach((p) => {
      defaults[p.name] = p.default;
    });
    setParamValues(defaults);
    setSelectedAllocators(ALL_ALLOCATORS);
    setRunLabel('');
    setConfiguring(item);
  };

  const handleRun = async (item: ExperimentCatalogItem, customParams?: Record<string, unknown>, allocs?: AllocatorName[]) => {
    setErrorMsg(null);
    const params = customParams ?? Object.fromEntries(item.parameters.map((p) => [p.name, p.default]));
    try {
      const created = await runExperiment({
        experiment_type: item.experiment_type as ExperimentType,
        allocators: allocs ?? ALL_ALLOCATORS,
        parameters: params,
        label: runLabel || undefined,
      });
      setConfiguring(null);
      await loadData();
      attachToExperiment(created);
    } catch (err: unknown) {
      const msg = (err as { response?: { data?: { detail?: string } } })?.response?.data?.detail ?? 'Failed to start experiment.';
      setErrorMsg(msg);
    }
  };

  const handleCancel = async () => {
    if (!activeExp) return;
    try {
      await cancelExperiment(activeExp.experiment_id);
    } catch {
      // ignore
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold text-slate-100">Experiment Lab</h1>
      </div>

      {errorMsg && (
        <div className="border border-red-500/30 bg-red-500/10 text-red-300 text-xs rounded-md p-3 flex items-center justify-between">
          <span>{errorMsg}</span>
          <button onClick={() => setErrorMsg(null)} className="underline">Dismiss</button>
        </div>
      )}

      {/* 5 Experiment Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
        {catalog.map((item) => {
          const runs = experiments.filter((e) => e.experiment_type === item.experiment_type);
          const latest = runs[0];
          const isRunning = activeExp?.status === 'Running' || activeExp?.status === 'Queued';
          return (
            <div key={item.experiment_type} className="border border-slate-800 rounded-md bg-slate-900 p-4 flex flex-col justify-between">
              <div>
                <div className="flex items-start justify-between gap-2">
                  <h2 className="text-sm font-semibold text-slate-100">{item.name}</h2>
                  <span className="text-[11px] font-mono px-1.5 py-0.5 rounded bg-slate-800 border border-slate-700 text-slate-300 shrink-0">
                    {runs.length} runs
                  </span>
                </div>
                <div className="mt-1 text-[11px] font-mono text-slate-400">{item.script}</div>
                {latest && (
                  <div className="mt-3 pt-2.5 border-t border-slate-800 flex items-center justify-between text-xs">
                    <span className="text-slate-400">Latest:</span>
                    <div className="flex items-center gap-2">
                      <StatusBadge status={latest.status} />
                      {latest.duration_seconds != null && (
                        <span className="font-mono text-slate-300">{latest.duration_seconds}s</span>
                      )}
                    </div>
                  </div>
                )}
              </div>

              <div className="mt-4 flex items-center gap-2">
                <button
                  onClick={() => openConfigure(item)}
                  className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-1.5 rounded border border-slate-700 bg-slate-800 text-xs font-medium text-slate-200 hover:bg-slate-700"
                >
                  <Settings2 className="w-3.5 h-3.5" />
                  Configure
                </button>
                <button
                  disabled={isRunning}
                  onClick={() => handleRun(item)}
                  className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-1.5 rounded bg-sky-600 text-white text-xs font-medium hover:bg-sky-500 disabled:opacity-50"
                >
                  <Play className="w-3.5 h-3.5" />
                  Run Default
                </button>
              </div>
            </div>
          );
        })}
      </div>

      {/* Configure Modal */}
      {configuring && (
        <div className="fixed inset-0 bg-black/60 flex items-center justify-center p-4 z-50">
          <div className="bg-slate-900 border border-slate-700 rounded-md max-w-lg w-full p-5 space-y-4">
            <div className="flex items-center justify-between border-b border-slate-800 pb-3">
              <div>
                <h3 className="text-sm font-semibold text-slate-100">Configure: {configuring.name}</h3>
                <div className="text-xs font-mono text-slate-400">{configuring.script}</div>
              </div>
              <button onClick={() => setConfiguring(null)} className="text-xs text-slate-400 hover:text-slate-200">Close</button>
            </div>

            <div className="space-y-3">
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1">Allocators</label>
                <div className="flex flex-wrap gap-2">
                  {ALL_ALLOCATORS.map((a) => {
                    const checked = selectedAllocators.includes(a);
                    return (
                      <label key={a} className="inline-flex items-center gap-1.5 text-xs font-mono px-2.5 py-1 rounded border border-slate-700 bg-slate-800 text-slate-200 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={(e) => {
                            if (e.target.checked) setSelectedAllocators([...selectedAllocators, a]);
                            else if (selectedAllocators.length > 1)
                              setSelectedAllocators(selectedAllocators.filter((x) => x !== a));
                          }}
                        />
                        {a}
                      </label>
                    );
                  })}
                </div>
              </div>

              {configuring.parameters.map((p) => (
                <div key={p.name}>
                  <label className="block text-xs font-medium text-slate-300 mb-1">{p.label}</label>
                  {p.type === 'int' ? (
                    <input
                      type="number"
                      min={p.min}
                      max={p.max}
                      value={Number(paramValues[p.name] ?? p.default)}
                      onChange={(e) => setParamValues({ ...paramValues, [p.name]: Number(e.target.value) })}
                      className="w-full px-2.5 py-1.5 text-xs font-mono border border-slate-700 bg-slate-950 text-slate-100 rounded"
                    />
                  ) : (
                    <div className="flex flex-wrap gap-1.5">
                      {(p.options ?? []).map((opt) => {
                        const arr = (paramValues[p.name] as (string | number)[]) ?? [];
                        const active = arr.includes(opt);
                        return (
                          <button
                            key={String(opt)}
                            type="button"
                            onClick={() => {
                              if (active && arr.length > 1) {
                                setParamValues({ ...paramValues, [p.name]: arr.filter((x) => x !== opt) });
                              } else if (!active) {
                                setParamValues({ ...paramValues, [p.name]: [...arr, opt] });
                              }
                            }}
                            className={`px-2 py-1 rounded text-xs font-mono border ${
                              active
                                ? 'bg-sky-500/20 text-sky-300 border-sky-500/40'
                                : 'bg-slate-800 text-slate-400 border-slate-700'
                            }`}
                          >
                            {String(opt)}
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>
              ))}

              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1">Optional Label</label>
                <input
                  type="text"
                  placeholder="e.g. RTX4050 verification run"
                  value={runLabel}
                  onChange={(e) => setRunLabel(e.target.value)}
                  className="w-full px-2.5 py-1.5 text-xs border border-slate-700 bg-slate-950 text-slate-100 rounded"
                />
              </div>
            </div>

            <div className="flex justify-end gap-2 pt-2 border-t border-slate-800">
              <button
                onClick={() => setConfiguring(null)}
                className="px-3 py-1.5 rounded border border-slate-700 text-xs font-medium text-slate-300"
              >
                Cancel
              </button>
              <button
                onClick={() => handleRun(configuring, paramValues, selectedAllocators)}
                className="px-4 py-1.5 rounded bg-sky-600 text-white text-xs font-medium hover:bg-sky-500"
              >
                Launch Subprocess
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Active Execution & Live Logs */}
      {activeExp && (
        <div className="border border-slate-800 rounded-md bg-slate-900 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2.5">
              <Terminal className="w-4 h-4 text-slate-400" />
              <span className="text-sm font-semibold font-mono text-slate-100">{activeExp.experiment_id}</span>
              <StatusBadge status={activeExp.status} />
            </div>
            {(activeExp.status === 'Running' || activeExp.status === 'Queued') && (
              <button
                onClick={handleCancel}
                className="inline-flex items-center gap-1.5 px-3 py-1 rounded border border-red-500/30 bg-red-500/15 text-red-400 text-xs font-medium hover:bg-red-500/25"
              >
                <Square className="w-3 h-3" />
                Cancel Run
              </button>
            )}
          </div>

          <div className="bg-slate-950 text-slate-200 border border-slate-800 rounded p-3 h-52 overflow-y-auto font-mono text-xs space-y-0.5">
            {logs.length === 0 ? (
              <div className="text-slate-500">Waiting for subprocess output...</div>
            ) : (
              logs.map((line, i) => <div key={i}>{line}</div>)
            )}
          </div>

          {activeExp.status === 'Completed' && resultsRows.length > 0 && (
            <div className="space-y-2 pt-2">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-emerald-400">
                <CheckCircle2 className="w-4 h-4" />
                Parsed CSV Results ({resultsRows.length} rows)
              </div>
              <div className="overflow-x-auto border border-slate-800 rounded">
                <table className="min-w-full text-xs font-mono">
                  <thead className="bg-slate-950 border-b border-slate-800 text-slate-400">
                    <tr>
                      {Object.keys(resultsRows[0]).map((col) => (
                        <th key={col} className="px-2.5 py-1.5 text-left font-medium">{col}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800">
                    {resultsRows.map((row, idx) => (
                      <tr key={idx} className="hover:bg-slate-800/50">
                        {Object.keys(resultsRows[0]).map((col) => (
                          <td key={col} className="px-2.5 py-1.5 text-slate-200">{String(row[col] ?? '')}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {activeExp.status === 'Failed' && activeExp.error_message && (
            <div className="flex items-center gap-2 text-xs text-red-400 bg-red-500/10 border border-red-500/30 rounded p-2.5">
              <XCircle className="w-4 h-4 shrink-0" />
              <span>{activeExp.error_message}</span>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
