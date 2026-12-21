import React from 'react';

interface StatCardProps {
  label: string;
  value: string | number | null | undefined;
  unit?: string;
  sublabel?: string;
  badge?: string;
}

export const StatCard: React.FC<StatCardProps> = ({ label, value, unit, sublabel, badge }) => {
  const isUnavailable = value === null || value === undefined || value === '';
  return (
    <div className="border border-slate-800 rounded-md bg-slate-900 p-4 min-w-0 overflow-hidden">
      <div className="flex items-center justify-between gap-2 mb-1">
        <span className="text-xs font-medium text-slate-400 uppercase tracking-wide truncate">{label}</span>
        {badge && (
          <span className="shrink-0 text-[10px] font-medium px-1.5 py-0.5 rounded bg-slate-800 border border-slate-700 text-slate-300">
            {badge}
          </span>
        )}
      </div>
      <div className="text-xl font-semibold text-slate-100 font-mono">
        {isUnavailable ? (
          <span className="text-slate-500 text-base">Unavailable</span>
        ) : (
          <>
            {value}
            {unit && <span className="text-xs font-normal text-slate-400 ml-1">{unit}</span>}
          </>
        )}
      </div>
      {sublabel && <div className="text-xs text-slate-400 mt-1 truncate">{sublabel}</div>}
    </div>
  );
};
