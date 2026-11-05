import React, { useEffect, useState } from 'react';
import { City, ForecastResponse, ActualVsPredictedPoint, AccuracyResponse } from '../types/index.js';
import { api } from '../api/client.js';
import {
  TrendingUp,
  Activity,
  Calendar,
  Gauge
} from 'lucide-react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  BarChart,
  Bar,
  Cell,
  XAxis,
  YAxis,
  Tooltip,
  Legend
} from 'recharts';
import { LiveScorecardPanel } from './LiveScorecardPanel.js';

interface ForecastingViewProps {
  selectedCity: City;
}

const MODEL_LABEL: Record<string, string> = {
  persistence: 'Persistence (tomorrow = today)',
  same_weekday_last_week: 'Same weekday last week',
  gbt: 'GBT',
  lstm: 'LSTM',
  chosen: 'Model in use',
};
const MODEL_COLOR: Record<string, string> = {
  persistence: '#64748b',
  same_weekday_last_week: '#475569',
  gbt: '#38bdf8',
  lstm: '#a78bfa',
  chosen: '#06b6d4',
};

export const ForecastingView: React.FC<ForecastingViewProps> = ({ selectedCity }) => {
  const [horizon, setHorizon] = useState<'next_day' | 'next_week'>('next_day');
  const [asOfDate, setAsOfDate] = useState<string>('');
  const [latestInputDates, setLatestInputDates] = useState<{
    demand?: string;
    weather?: string;
  }>({});
  const [forecast, setForecast] = useState<ForecastResponse | null>(null);
  const [actualVsPred, setActualVsPred] = useState<ActualVsPredictedPoint[]>([]);
  const [accuracy, setAccuracy] = useState<AccuracyResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string>('');

  // Default to the newest date this city has a full lookback window for,
  // instead of letting the backend reject "today" (today's row doesn't exist yet).
  useEffect(() => {
    api.getLatestAvailableDate(selectedCity.name)
      .then(res => {
        setAsOfDate(res.latest_available_date);
        setLatestInputDates({
          demand: res.latest_demand_date,
          weather: res.latest_weather_date,
        });
      })
      .catch(err => console.error('Failed to fetch latest available date:', err));
  }, [selectedCity.name]);

  useEffect(() => {
    if (!asOfDate) return;
    let isMounted = true;
    setLoading(true);
    setError('');

    // allSettled: a missing accuracy file must not hide the forecast itself.
    Promise.allSettled([
      api.getForecast(selectedCity.name, horizon, asOfDate),
      api.getActualVsPredicted(selectedCity.name, horizon),
      api.getAccuracy(selectedCity.name)
    ]).then(([fRes, aRes, accRes]) => {
      if (!isMounted) return;
      if (fRes.status === 'fulfilled') setForecast(fRes.value);
      else { setForecast(null); setError(fRes.reason?.message || 'Failed to load forecast'); }
      setActualVsPred(aRes.status === 'fulfilled' ? aRes.value : []);
      setAccuracy(accRes.status === 'fulfilled' ? accRes.value : null);
      setLoading(false);
    });

    return () => { isMounted = false; };
  }, [selectedCity.name, horizon, asOfDate]);

  if (loading) {
    return (
      <div className="flex items-center justify-center min-h-[50vh]">
        <div className="flex items-center gap-3 text-cyan-400">
          <Activity className="h-6 w-6 animate-spin" />
          <span className="font-semibold text-slate-300">Running Forecast Models...</span>
        </div>
      </div>
    );
  }

  const acc = accuracy?.horizons.find(h => h.horizon === horizon);
  const accBars = acc
    ? Object.entries(acc.models).map(([key, m]) => ({ key, name: MODEL_LABEL[key] ?? key, mape: m.mape }))
    : [];

  return (
    <div className="space-y-6 pb-12">

      {/* Header & Controls */}
      <div className="p-6 rounded-2xl bg-gradient-to-r from-slate-900 via-slate-800 to-slate-900 border border-slate-800 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <TrendingUp className="h-5 w-5 text-cyan-400" />
            <h1 className="text-2xl font-extrabold text-white">{selectedCity.name} Load Forecasting</h1>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            Gradient-boosted trees and an LSTM, forecasting the change from today's demand using recent demand, weather and calendar.
            {acc && <> Model in use for this horizon: <span className="text-cyan-300 font-semibold">{acc.chosen_model}</span>.</>}
          </p>
        </div>

        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2 bg-slate-950 px-3 py-2 rounded-xl border border-slate-800">
            <Calendar className="h-4 w-4 text-slate-500" />
            <input
              type="date"
              value={asOfDate}
              onChange={(e) => setAsOfDate(e.target.value)}
              className="bg-transparent text-xs font-semibold text-cyan-300 focus:outline-none"
            />
            <span className="text-[10px] text-slate-500 whitespace-nowrap">
              Latest complete: {asOfDate || 'loading'}
            </span>
          </div>

          {latestInputDates.demand && latestInputDates.weather &&
            (latestInputDates.demand !== latestInputDates.weather ||
              latestInputDates.demand !== asOfDate) && (
            <div className="p-3 rounded-xl bg-amber-500/10 border border-amber-500/30 text-xs text-amber-200">
              Forecast uses the latest date with a complete demand and weather lookback.
              Demand data: {latestInputDates.demand}; weather data: {latestInputDates.weather};
              forecast-ready date: {asOfDate}.
            </div>
          )}

          <div className="flex items-center bg-slate-950 p-1.5 rounded-xl border border-slate-800 text-xs font-semibold">
            <button
              onClick={() => setHorizon('next_day')}
              className={`px-4 py-2 rounded-lg transition-all ${
                horizon === 'next_day' ? 'bg-cyan-500 text-slate-950 shadow font-bold' : 'text-slate-400 hover:text-white'
              }`}
            >
              Next Day
            </button>
            <button
              onClick={() => setHorizon('next_week')}
              className={`px-4 py-2 rounded-lg transition-all ${
                horizon === 'next_week' ? 'bg-cyan-500 text-slate-950 shadow font-bold' : 'text-slate-400 hover:text-white'
              }`}
            >
              Next Week (+7 days)
            </button>
          </div>
        </div>
      </div>

      {error && (
        <div className="p-4 rounded-xl bg-red-500/10 border border-red-500/30 text-xs text-red-300">
          {error}
        </div>
      )}

      {/* Prediction Telemetry Highlight */}
      {forecast && (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          <div className="p-5 rounded-2xl bg-slate-900/90 border border-slate-800 shadow-lg">
            <span className="text-xs font-bold uppercase tracking-wider text-slate-400">Target Predicted Load</span>
            <div className="text-3xl font-extrabold text-cyan-400 mt-1 font-mono">
              {forecast.predicted_mw.toLocaleString()} MW
            </div>
            <span className="text-[11px] text-slate-400 mt-2 block">Target Date: {forecast.target_date}</span>
          </div>

          <div className="p-5 rounded-2xl bg-slate-900/90 border border-slate-800 shadow-lg">
            <span className="text-xs font-bold uppercase tracking-wider text-slate-400">Confidence Interval</span>
            <div className="text-lg font-bold text-white mt-1 font-mono">
              {forecast.confidence_interval_mw
                ? `${forecast.confidence_interval_mw[0]} - ${forecast.confidence_interval_mw[1]} MW`
                : 'Not available'}
            </div>
            <span className="text-[11px] text-slate-400 mt-2 block">
              {forecast.confidence_interval_mw
                ? 'Calibrated uncertainty band'
                : 'Point forecast only — no fabricated interval'}
            </span>
          </div>

          <div className="p-5 rounded-2xl bg-slate-900/90 border border-slate-800 shadow-lg">
            <span className="text-xs font-bold uppercase tracking-wider text-slate-400">Model Version</span>
            <div className="text-lg font-bold text-slate-200 mt-1 break-all">{forecast.model_version}</div>
            <span className="text-[11px] text-slate-400 mt-2 block">As-of {forecast.as_of_date}</span>
          </div>
        </div>
      )}

      {/* Accuracy vs baselines */}
      <div className="p-6 rounded-2xl bg-slate-900/90 border border-slate-800 shadow-xl">
        <div className="flex items-start justify-between gap-4 mb-4">
          <div>
            <h3 className="text-base font-bold text-white flex items-center gap-2">
              <Gauge className="h-5 w-5 text-cyan-400" />
              <span>Forecast Error vs Simple Baselines ({horizon === 'next_day' ? 'next day' : 'next week'})</span>
            </h3>
            <p className="text-xs text-slate-400 mt-1">
              Mean absolute % error on {accuracy ? `${accuracy.n_test} held-out days (${accuracy.test_start} to ${accuracy.test_end})` : 'held-out days'}.
              Lower is better; a forecaster that can't beat "tomorrow = today" adds no value.
            </p>
          </div>
          {acc && (
            <div className="text-right shrink-0">
              <div className={`text-2xl font-extrabold font-mono ${acc.skill_vs_persistence > 0 ? 'text-emerald-400' : 'text-red-400'}`}>
                {acc.skill_vs_persistence > 0 ? '−' : '+'}{Math.abs(acc.skill_vs_persistence * 100).toFixed(0)}%
              </div>
              <div className="text-[11px] text-slate-400">error vs persistence</div>
            </div>
          )}
        </div>

        {acc ? (
          <>
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={accBars} layout="vertical" margin={{ left: 30, right: 30 }}>
                  <XAxis type="number" stroke="#64748b" fontSize={11} unit="%" />
                  <YAxis type="category" dataKey="name" stroke="#64748b" fontSize={11} width={190} />
                  <Tooltip
                    formatter={(v: number) => [`${v.toFixed(2)}%`, 'MAPE']}
                    contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '12px' }}
                  />
                  <Bar dataKey="mape" radius={[0, 6, 6, 0]}>
                    {accBars.map(b => <Cell key={b.key} fill={MODEL_COLOR[b.key] ?? '#94a3b8'} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
            <p className="text-[11px] text-slate-500 mt-2">
              Measured with models trained before this period. The models serving live forecasts are retrained on all
              available data, so the live scorecard below is the real out-of-sample check.
            </p>
          </>
        ) : (
          <div className="h-24 flex items-center justify-center text-xs text-slate-500">
            No accuracy results available for this city yet.
          </div>
        )}
      </div>

      {/* Actual vs Predicted Demand Line Chart */}
      <div className="p-6 rounded-2xl bg-slate-900/90 border border-slate-800 shadow-xl">
        <div className="mb-4">
          <h3 className="text-base font-bold text-white">Actual vs. Predicted Demand (Held-out Test Period)</h3>
          <p className="text-xs text-slate-400">
            Real demand vs the model's predictions on days it never saw during training, with the "tomorrow = today" baseline for comparison
          </p>
        </div>

        <div className="h-72">
          {actualVsPred.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={actualVsPred}>
                <XAxis dataKey="date" stroke="#64748b" fontSize={11} />
                <YAxis stroke="#64748b" fontSize={11} domain={['auto', 'auto']} />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '12px' }} />
                <Legend />
                <Line type="monotone" dataKey="actual_mw" stroke="#38bdf8" strokeWidth={2} name="Actual Load (MW)" dot={false} />
                <Line type="monotone" dataKey="predicted_mw" stroke="#f59e0b" strokeWidth={2} strokeDasharray="5 5" name="Model Prediction (MW)" dot={false} />
                <Line type="monotone" dataKey="persistence_mw" stroke="#64748b" strokeWidth={1} name="Persistence (MW)" dot={false} />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <div className="h-full flex items-center justify-center text-xs text-slate-500">No test-period data available for this city/horizon.</div>
          )}
        </div>
      </div>

      <LiveScorecardPanel />

    </div>
  );
};