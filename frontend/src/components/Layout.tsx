import React from 'react';
import { NavLink } from 'react-router-dom';
import {
  Activity,
  BrainCircuit,
  Cpu,
  FlaskConical,
  GitCompare,
  History,
  Layers,
  Sliders,
} from 'lucide-react';

interface LayoutProps {
  children: React.ReactNode;
  readinessLabel?: string;
  gpuModel?: string | null;
}

const NAV_ITEMS = [
  { to: '/', label: 'GPU Overview', icon: Cpu },
  { to: '/explorer', label: 'Memory Explorer', icon: Layers },
  { to: '/workload', label: 'Workload Intelligence', icon: BrainCircuit },
  { to: '/policy', label: 'Adaptive Policy Lab', icon: Sliders },
  { to: '/comparison', label: 'Allocator Comparison', icon: GitCompare },
  { to: '/experiments', label: 'Experiment Lab', icon: FlaskConical },
  { to: '/history', label: 'Historical Reports', icon: History },
];

export const Layout: React.FC<LayoutProps> = ({ children, readinessLabel, gpuModel }) => {
  return (
    <div className="min-h-screen flex bg-slate-950 text-slate-100">
      <aside className="w-64 shrink-0 border-r border-slate-800 bg-slate-900 flex flex-col">
        <div className="h-14 px-4 border-b border-slate-800 flex items-center gap-2.5">
          <div className="w-7 h-7 rounded bg-sky-600 flex items-center justify-center text-white font-semibold text-xs">
            GA
          </div>
          <div className="leading-tight">
            <div className="text-sm font-semibold text-slate-100">GPU-Aware Lab</div>
            <div className="text-[11px] text-slate-400">Observability & Policy Engine</div>
          </div>
        </div>

        <nav className="flex-1 p-3 space-y-1">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === '/'}
              className={({ isActive }) =>
                `flex items-center gap-2.5 px-3 py-2 rounded-md text-sm font-medium transition-colors ${
                  isActive
                    ? 'bg-sky-500/15 text-sky-400 border border-sky-500/30'
                    : 'text-slate-300 hover:bg-slate-800 border border-transparent'
                }`
              }
            >
              <Icon className="w-4 h-4 shrink-0" />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="p-3 border-t border-slate-800 text-xs text-slate-400 space-y-1">
          <div className="flex items-center justify-between">
            <span className="font-mono text-[11px]">pytorch_native</span>
            <span>Baseline</span>
          </div>
          <div className="flex items-center justify-between">
            <span className="font-mono text-[11px]">cuda_malloc_async</span>
            <span>Stream-Ordered</span>
          </div>
          <div className="flex items-center justify-between">
            <span className="font-mono text-[11px] text-sky-400 font-semibold">gpu_aware</span>
            <span className="text-sky-400">Adaptive</span>
          </div>
        </div>
      </aside>

      <div className="flex-1 flex flex-col min-w-0">
        <header className="h-14 px-6 border-b border-slate-800 bg-slate-900/70 flex items-center justify-between shrink-0">
          <div className="flex items-center gap-3 text-sm">
            <Activity className="w-4 h-4 text-sky-400" />
            <span className="font-medium text-slate-200">
              {gpuModel ?? 'GPU Hardware: Unavailable'}
            </span>
          </div>
          <div className="flex items-center gap-3 text-xs">
            {readinessLabel && (
              <span className="px-2.5 py-1 rounded border border-slate-700 bg-slate-800 text-slate-200 font-medium">
                {readinessLabel}
              </span>
            )}
            <a
              href="http://localhost:8000/docs"
              target="_blank"
              rel="noreferrer"
              className="px-2.5 py-1 rounded border border-slate-700 text-slate-300 hover:text-sky-400 hover:border-sky-500/50"
            >
              API Docs
            </a>
          </div>
        </header>

        <main className="flex-1 p-6 overflow-y-auto bg-slate-950">
          <div className="max-w-7xl mx-auto">{children}</div>
        </main>
      </div>
    </div>
  );
};
