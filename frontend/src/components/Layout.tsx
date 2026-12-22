import React from 'react';
import { NavLink } from 'react-router-dom';
import {
  Activity,
  Cpu,
  FlaskConical,
  GitCompare,
  History,
  Layers,
  Zap,
} from 'lucide-react';

interface LayoutProps {
  children: React.ReactNode;
  readinessLabel?: string;
  gpuModel?: string | null;
}

const NAV_ITEMS = [
  { to: '/', label: 'GPU Overview', icon: Cpu },
  { to: '/experiments', label: 'Experiment Lab', icon: FlaskConical },
  { to: '/visualizer', label: 'Memory Visualizer', icon: Layers },
  { to: '/comparison', label: 'Allocator Comparison', icon: GitCompare },
  { to: '/training', label: 'Training Benchmarks', icon: Zap },
  { to: '/history', label: 'History & Reports', icon: History },
];

export const Layout: React.FC<LayoutProps> = ({ children, readinessLabel, gpuModel }) => {
  return (
    <div className="min-h-screen flex bg-white text-slate-900">
      {/* Persistent Sidebar */}
      <aside className="w-64 shrink-0 border-r border-slate-200 bg-slate-50 flex flex-col">
        <div className="h-14 px-4 border-b border-slate-200 flex items-center gap-2.5 bg-white">
          <div className="w-7 h-7 rounded bg-blue-600 flex items-center justify-center text-white font-semibold text-xs">
            GA
          </div>
          <div className="leading-tight">
            <div className="text-sm font-semibold text-slate-900">GPU-Aware Lab</div>
            <div className="text-[11px] text-slate-500">Memory Research Platform</div>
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
                    ? 'bg-blue-50 text-blue-700 border border-blue-200'
                    : 'text-slate-700 hover:bg-slate-100 border border-transparent'
                }`
              }
            >
              <Icon className="w-4 h-4 shrink-0" />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="p-3 border-t border-slate-200 bg-white text-xs text-slate-600 space-y-1">
          <div className="font-medium text-slate-800">Allocators</div>
          <div className="flex items-center justify-between">
            <span className="font-mono text-[11px]">naive_cuda</span>
            <span className="text-slate-400">Baseline A</span>
          </div>
          <div className="flex items-center justify-between">
            <span className="font-mono text-[11px]">pytorch_native</span>
            <span className="text-slate-400">Baseline B</span>
          </div>
          <div className="flex items-center justify-between">
            <span className="font-mono text-[11px] text-blue-700 font-semibold">gpu_aware</span>
            <span className="text-blue-600 font-medium">Proposed C</span>
          </div>
          <div className="flex items-center justify-between">
            <span className="font-mono text-[11px] text-emerald-700 font-semibold">gpu_aware_predictive</span>
            <span className="text-emerald-600 font-medium">Proposed D</span>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Navigation Bar */}
        <header className="h-14 px-6 border-b border-slate-200 bg-white flex items-center justify-between shrink-0">
          <div className="flex items-center gap-3 text-sm">
            <Activity className="w-4 h-4 text-blue-600" />
            <span className="font-medium text-slate-800">
              {gpuModel === undefined ? 'Detecting GPU...' : (gpuModel ?? 'GPU Hardware: Unavailable')}
            </span>
          </div>
          <div className="flex items-center gap-3 text-xs">
            {readinessLabel && (
              <span className="px-2.5 py-1 rounded border border-slate-200 bg-slate-50 text-slate-700 font-medium">
                {readinessLabel}
              </span>
            )}
            <a
              href="http://localhost:8000/docs"
              target="_blank"
              rel="noreferrer"
              className="px-2.5 py-1 rounded border border-slate-200 text-slate-600 hover:text-blue-700 hover:border-blue-300"
            >
              API Docs
            </a>
          </div>
        </header>

        <main className="flex-1 p-6 overflow-y-auto bg-white">
          <div className="max-w-7xl mx-auto">{children}</div>
        </main>
      </div>
    </div>
  );
};
