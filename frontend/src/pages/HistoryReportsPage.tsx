import React, { useEffect, useState } from 'react';
import { Download, Eye, FileText, Image as ImageIcon } from 'lucide-react';
import {
  fetchComparison,
  fetchExperimentDetail,
  fetchExperiments,
  fetchGraphList,
  fetchReport,
} from '../services/api';
import type { ComparisonData, ExperimentDetail, ExperimentSummary } from '../types/api';
import { StatusBadge } from '../components/StatusBadge';

export const HistoryReportsPage: React.FC = () => {
  const [experiments, setExperiments] = useState<ExperimentSummary[]>([]);
  const [graphs, setGraphs] = useState<string[]>([]);
  const [comparison, setComparison] = useState<ComparisonData | null>(null);
  const [selectedDetail, setSelectedDetail] = useState<ExperimentDetail | null>(null);
  const [generatedReport, setGeneratedReport] = useState<Record<string, unknown> | null>(null);

  useEffect(() => {
    Promise.all([fetchExperiments(), fetchGraphList(), fetchComparison()]).then(([exps, g, comp]) => {
      setExperiments(exps);
      setGraphs(g);
      setComparison(comp);
    });
  }, []);

  const openDetail = async (id: string) => {
    const detail = await fetchExperimentDetail(id);
    setSelectedDetail(detail);
  };

  const viewReport = async (id: string) => {
    const rep = await fetchReport(id);
    setGeneratedReport(rep);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-slate-100">Historical Reports</h1>
          <p className="text-xs text-slate-400 mt-0.5">
            Inspect reproducibility metadata, export CSV/JSON/Markdown, and view research figures.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={() => viewReport('baseline')}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded border border-slate-700 bg-slate-900 text-xs font-medium text-slate-200 hover:bg-slate-800"
          >
            <FileText className="w-3.5 h-3.5" />
            Preview Baseline Report
          </button>
          <a
            href="/api/reports/baseline/export?format=markdown"
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-sky-600 text-white text-xs font-medium hover:bg-sky-500"
          >
            <Download className="w-3.5 h-3.5" />
            Export Baseline (.md)
          </a>
        </div>
      </div>

      {/* Experiment History Table */}
      <div className="border border-slate-800 rounded-md bg-slate-900 overflow-hidden">
        <div className="px-4 py-3 border-b border-slate-800 bg-slate-950/60 flex items-center justify-between">
          <h2 className="text-sm font-semibold text-slate-200">Dashboard Experiment Runs ({experiments.length})</h2>
          <span className="text-xs text-slate-500">results/dashboard/</span>
        </div>

        {experiments.length === 0 ? (
          <div className="p-6 text-xs text-slate-400">
            No dashboard runs recorded yet. Launch an experiment from the Experiment Lab to create persistent runs.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="min-w-full text-xs">
              <thead className="bg-slate-950 border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="px-3 py-2 text-left">Experiment ID</th>
                  <th className="px-3 py-2 text-left">Type</th>
                  <th className="px-3 py-2 text-left">Allocators</th>
                  <th className="px-3 py-2 text-left">Status</th>
                  <th className="px-3 py-2 text-right">Duration</th>
                  <th className="px-3 py-2 text-left">Created (UTC)</th>
                  <th className="px-3 py-2 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {experiments.map((e) => (
                  <tr key={e.experiment_id} className="hover:bg-slate-800/50">
                    <td className="px-3 py-2 font-mono text-slate-100">{e.experiment_id}</td>
                    <td className="px-3 py-2 font-mono text-slate-300">{e.experiment_type}</td>
                    <td className="px-3 py-2 font-mono text-slate-400">{e.allocators.join(', ')}</td>
                    <td className="px-3 py-2"><StatusBadge status={e.status} /></td>
                    <td className="px-3 py-2 text-right font-mono text-slate-300">
                      {e.duration_seconds != null ? `${e.duration_seconds}s` : '—'}
                    </td>
                    <td className="px-3 py-2 font-mono text-slate-400">{e.created_at_utc}</td>
                    <td className="px-3 py-2 text-right space-x-2 whitespace-nowrap">
                      <button
                        onClick={() => openDetail(e.experiment_id)}
                        className="inline-flex items-center gap-1 text-sky-400 hover:underline"
                      >
                        <Eye className="w-3.5 h-3.5" /> Inspect
                      </button>
                      {e.has_results && (
                        <>
                          <a
                            href={`/api/reports/${e.experiment_id}/export?format=csv`}
                            className="text-slate-300 hover:underline"
                          >
                            CSV
                          </a>
                          <a
                            href={`/api/reports/${e.experiment_id}/export?format=json`}
                            className="text-slate-300 hover:underline"
                          >
                            JSON
                          </a>
                          <a
                            href={`/api/reports/${e.experiment_id}/export?format=markdown`}
                            className="text-slate-300 hover:underline"
                          >
                            MD
                          </a>
                        </>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Calculated Experimental Summary */}
      {comparison && (
        <div className="border border-slate-800 rounded-md p-4 bg-slate-900 space-y-3">
          <h2 className="text-sm font-semibold text-slate-100">
            Experimental Summary (Calculated from Measured CSVs)
          </h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
            <div>
              <div className="font-semibold text-sky-400 mb-1">Where gpu_aware Performs Better</div>
              <ul className="list-disc pl-4 space-y-1 text-slate-300">
                {comparison.findings.gpu_aware_advantages.map((x, i) => <li key={i}>{x}</li>)}
              </ul>
            </div>
            <div>
              <div className="font-semibold text-slate-200 mb-1">Where pytorch_native Performs Better</div>
              <ul className="list-disc pl-4 space-y-1 text-slate-300">
                {comparison.findings.pytorch_native_advantages.map((x, i) => <li key={i}>{x}</li>)}
              </ul>
            </div>
            <div>
              <div className="font-semibold text-slate-200 mb-1">Performance Trade-offs</div>
              <ul className="list-disc pl-4 space-y-1 text-slate-300">
                {comparison.findings.trade_offs.map((x, i) => <li key={i}>{x}</li>)}
              </ul>
            </div>
            <div>
              <div className="font-semibold text-slate-200 mb-1">Experimental Limitations</div>
              <ul className="list-disc pl-4 space-y-1 text-slate-300">
                {comparison.findings.limitations.map((x, i) => <li key={i}>{x}</li>)}
              </ul>
            </div>
          </div>
        </div>
      )}

      {/* Baseline Research Figures */}
      {graphs.length > 0 && (
        <div className="border border-slate-800 rounded-md p-4 bg-slate-900 space-y-3">
          <div className="flex items-center gap-2">
            <ImageIcon className="w-4 h-4 text-slate-400" />
            <h2 className="text-sm font-semibold text-slate-200">Generated Research Figures (results/graphs/)</h2>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {graphs.map((g) => (
              <div key={g} className="border border-slate-800 rounded p-2 bg-slate-950">
                <div className="flex items-center justify-between text-xs font-mono text-slate-400 mb-2">
                  <span>{g}</span>
                  <a href={`/api/reports/graphs/${g}`} download className="text-sky-400 hover:underline">
                    Download PNG
                  </a>
                </div>
                <img src={`/api/reports/graphs/${g}`} alt={g} className="w-full rounded border border-slate-800 bg-white" />
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Detail Modal */}
      {selectedDetail && (
        <div className="fixed inset-0 bg-black/60 flex items-center justify-center p-4 z-50">
          <div className="bg-slate-900 border border-slate-700 rounded-md max-w-2xl w-full p-5 space-y-3 max-h-[85vh] overflow-y-auto">
            <div className="flex items-center justify-between border-b border-slate-800 pb-2">
              <h3 className="text-sm font-semibold font-mono text-slate-100">{selectedDetail.experiment_id}</h3>
              <button onClick={() => setSelectedDetail(null)} className="text-xs text-slate-400">Close</button>
            </div>
            <div className="text-xs font-mono bg-slate-950 text-slate-200 p-3 rounded border border-slate-800 overflow-x-auto">
              <pre>{JSON.stringify(selectedDetail.metadata, null, 2)}</pre>
            </div>
            {selectedDetail.stdout_tail && (
              <div>
                <div className="text-xs font-semibold text-slate-300 mb-1">stdout.log</div>
                <pre className="text-[11px] font-mono bg-slate-950 text-slate-200 border border-slate-800 p-3 rounded overflow-x-auto max-h-48">
                  {selectedDetail.stdout_tail}
                </pre>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Report Preview Modal */}
      {generatedReport && (
        <div className="fixed inset-0 bg-black/60 flex items-center justify-center p-4 z-50">
          <div className="bg-slate-900 border border-slate-700 rounded-md max-w-3xl w-full p-5 space-y-3 max-h-[85vh] overflow-y-auto">
            <div className="flex items-center justify-between border-b border-slate-800 pb-2">
              <h3 className="text-sm font-semibold text-slate-100">Research Report JSON Preview</h3>
              <button onClick={() => setGeneratedReport(null)} className="text-xs text-slate-400">Close</button>
            </div>
            <pre className="text-[11px] font-mono bg-slate-950 text-slate-200 p-3 rounded border border-slate-800 overflow-x-auto">
              {JSON.stringify(generatedReport, null, 2)}
            </pre>
          </div>
        </div>
      )}
    </div>
  );
};
