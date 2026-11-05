import React, { useEffect, useState } from 'react';
import { LiveScorecard } from '../types/index.js';
import { api } from '../api/client.js';
import { Target, Activity } from 'lucide-react';

const HORIZON_LABEL: Record<string, string> = { next_day: 'Next day', next_week: 'Next week' };

export const LiveScorecardPanel: React.FC = () => {
  const [data, setData] = useState<LiveScorecard | null>(null);
  const [error, setError] = useState<string>('');

  useEffect(() => {
    let isMounted = true;
    api.getLiveScorecard()
      .then(res => { if (isMounted) setData(res); })
      .catch(err => { if (isMounted) setError(err.message || 'Failed to load live scorecard'); });
    return () => { isMounted = false; };
  }, []);

  return (
    <div className="p-6 rounded-2xl bg-slate-900/80 border border-slate-800 shadow-lg">
      <div className="flex items-start justify-between gap-4 mb-4">
        <div>
          <h3 className="text-base font-bold text-white flex items-center gap-2">
            <Target className="h-5 w-5 text-emerald-400" />
            <span>Live Forecast Scorecard</span>
          </h3>
          <p className="text-xs text-slate-400 mt-1">
            Forecasts logged <span className="text-slate-200 font-semibold">before</span> the real demand was known,
            then scored once Grid-India publishes it. Pune is left out of the totals (it is a scaled copy of Mumbai).
          </p>
        </div>
        {data && (
          <div className="text-right text-xs font-mono shrink-0">
            <div className="text-slate-400">logged <span className="text-white font-bold">{data.logged}</span></div>
            <div className="text-slate-400">scored <span className="text-emerald-400 font-bold">{data.scored}</span></div>
          </div>
        )}
      </div>

      {error && <p className="text-xs text-red-300">{error}</p>}
      {!data && !error && (
        <div className="flex items-center gap-2 text-xs text-slate-400">
          <Activity className="h-4 w-4 animate-spin" /> Loading scorecard...
        </div>
      )}

      {data && data.scored === 0 && (
        <p className="text-xs text-slate-400">
          {data.note ?? 'Nothing scored yet.'} Check back after the next daily update.
        </p>
      )}

      {data && data.scored > 0 && (
        <div className="space-y-4">
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="text-left text-slate-400 border-b border-slate-800">
                  <th className="pb-2 pr-4">Horizon</th>
                  <th className="pb-2 pr-4">Scored</th>
                  <th className="pb-2 pr-4">Our error (MAPE)</th>
                  <th className="pb-2 pr-4">"Tomorrow = today" error</th>
                  <th className="pb-2 pr-4">Improvement</th>
                  <th className="pb-2">Closer than persistence</th>
                </tr>
              </thead>
              <tbody>
                {data.summary.map(s => (
                  <tr key={s.horizon} className="border-b border-slate-800/50 text-slate-300 font-mono">
                    <td className="py-2 pr-4 font-sans font-semibold text-white">{HORIZON_LABEL[s.horizon] ?? s.horizon}</td>
                    <td className="py-2 pr-4">{s.n}</td>
                    <td className="py-2 pr-4 text-cyan-300">{s.chosen_mape.toFixed(2)}%</td>
                    <td className="py-2 pr-4">{s.persistence_mape.toFixed(2)}%</td>
                    <td className={`py-2 pr-4 font-bold ${s.skill_vs_persistence > 0 ? 'text-emerald-400' : 'text-red-400'}`}>
                      {s.skill_vs_persistence > 0 ? '+' : ''}{(s.skill_vs_persistence * 100).toFixed(1)}%
                    </td>
                    <td className="py-2">{s.win_pct.toFixed(0)}% of days</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {data.note && (
            <p className="text-[11px] text-amber-300 bg-amber-500/10 border border-amber-500/30 rounded-lg px-3 py-2">
              {data.note}
            </p>
          )}

          {data.recent.length > 0 && (
            <details className="text-xs">
              <summary className="cursor-pointer text-cyan-400 font-semibold">Recent scored forecasts ({data.recent.length})</summary>
              <div className="overflow-x-auto mt-2">
                <table className="w-full">
                  <thead>
                    <tr className="text-left text-slate-400 border-b border-slate-800">
                      <th className="pb-2 pr-3">City</th><th className="pb-2 pr-3">Horizon</th><th className="pb-2 pr-3">Target day</th>
                      <th className="pb-2 pr-3">Actual (MW)</th><th className="pb-2 pr-3">Forecast (MW)</th><th className="pb-2">Persistence (MW)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.recent.map((r, i) => {
                      const closer = Math.abs(r.forecast_mw - r.actual_mw) < Math.abs(r.persistence_mw - r.actual_mw);
                      return (
                        <tr key={i} className="border-b border-slate-800/40 text-slate-300 font-mono">
                          <td className="py-1.5 pr-3 font-sans">{r.city}</td>
                          <td className="py-1.5 pr-3 font-sans">{HORIZON_LABEL[r.horizon] ?? r.horizon}</td>
                          <td className="py-1.5 pr-3">{r.target_date}</td>
                          <td className="py-1.5 pr-3">{r.actual_mw.toLocaleString()}</td>
                          <td className={`py-1.5 pr-3 ${closer ? 'text-emerald-400' : 'text-amber-400'}`}>{r.forecast_mw.toLocaleString()}</td>
                          <td className="py-1.5">{r.persistence_mw.toLocaleString()}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </details>
          )}
        </div>
      )}
    </div>
  );
};