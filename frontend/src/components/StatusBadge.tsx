import React from 'react';

export const StatusBadge: React.FC<{ status: string }> = ({ status }) => {
  const styles: Record<string, string> = {
    Completed: 'bg-emerald-500/15 text-emerald-400 border-emerald-500/30',
    Running: 'bg-sky-500/15 text-sky-400 border-sky-500/30',
    Queued: 'bg-amber-500/15 text-amber-400 border-amber-500/30',
    Failed: 'bg-red-500/15 text-red-400 border-red-500/30',
    Cancelled: 'bg-slate-800 text-slate-400 border-slate-700',
  };
  return (
    <span
      className={`inline-flex items-center px-2 py-0.5 rounded text-xs font-medium border ${
        styles[status] ?? 'bg-slate-800 text-slate-300 border-slate-700'
      }`}
    >
      {status}
    </span>
  );
};
