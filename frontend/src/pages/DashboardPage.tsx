import { useState } from "react";
import { Link } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, Cell, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Activity, CheckCircle2, Cpu, ImageIcon, OctagonAlert, ScanSearch, TriangleAlert } from "lucide-react";
import AnalyticsFilters, { EMPTY_FILTERS, toParams, type AFilters } from "../components/AnalyticsFilters";
import ModelBanner from "../components/ModelBanner";
import { Card, EmptyState, ErrorBanner, LoadingBlock, PageHeader, SolarArt, StatTile, StatusPill, TierBadge } from "../components/ui";
import { useApp, useAsync } from "../hooks/useApp";
import { api } from "../services/api";
import { fmtDate, fmtDateTime, MAINTENANCE_LABEL, pct, TIER_STYLE } from "../lib/format";

export default function DashboardPage() {
  const { model } = useApp();
  const [f, setF] = useState<AFilters>(EMPTY_FILTERS);
  const { data, error, loading, reload } = useAsync(() => api.analytics(toParams(f)), [f.from, f.to, f.batch, f.tier]);
  const filtered = !!(f.from || f.to || f.batch || f.tier);

  return (
    <>
      <div className="card mb-6 flex flex-wrap items-center justify-between gap-4 overflow-hidden bg-navy-900 p-6 text-white">
        <div className="max-w-xl">
          <h1 className="text-2xl font-extrabold">Welcome back to SolarGuard AI</h1>
          <p className="mt-1 text-sm text-navy-200">Inspect cell images, understand what the model sees, and plan maintenance - with an engineer making every final decision.</p>
          <Link to="/inspect" className="btn mt-4 bg-solar-600 text-white hover:bg-solar-500"><ScanSearch className="h-4 w-4" aria-hidden /> Inspect a solar cell</Link>
        </div>
        <SolarArt className="hidden w-56 shrink-0 sm:block" />
      </div>

      <PageHeader title="Dashboard" description="Figures below are counts of inspections you have saved. They come from real model predictions, never from sample data." />
      <div className="mb-5"><ModelBanner /></div>
      <AnalyticsFilters value={f} onChange={setF} batches={data?.batch_options} />

      {model?.model_quality && model.model_quality.length > 0 && (
        <Card title="Model quality" subtitle="Saved test-set performance; this does not represent accuracy on live inspections." className="mb-5">
          <div className="max-w-3xl rounded-xl bg-navy-50 p-4 sm:p-5" role="img" aria-label="Saved test-set model accuracy">
            <p className="mb-4 text-center text-xs font-bold text-navy-700">Saved test-set model accuracy</p>
            <div className="space-y-3">
              {model.model_quality.map((item) => (
                <div key={item.name} className="grid grid-cols-[7.5rem_minmax(0,1fr)_3.5rem] items-center gap-2 text-xs sm:grid-cols-[9rem_minmax(0,1fr)_3.5rem]">
                  <span className="text-right text-navy-600">{item.name}</span>
                  <div className="h-4 overflow-hidden rounded-sm bg-white">
                    <div className="h-full rounded-sm bg-solar-600" style={{ width: `${Math.min(1, Math.max(0, item.accuracy)) * 100}%` }} />
                  </div>
                  <span className="text-right font-semibold tabular-nums text-navy-700">{pct(item.accuracy)}</span>
                </div>
              ))}
            </div>
            <div className="ml-[8rem] mt-2 flex justify-between text-[10px] text-navy-500 sm:ml-[9.5rem]" aria-hidden="true">
              {[0, 25, 50, 75, 100].map((value) => <span key={value}>{value}%</span>)}
            </div>
            <p className="mt-1 text-center text-xs text-navy-500">Accuracy</p>
          </div>
        </Card>
      )}

      {error && <ErrorBanner message={error} onRetry={reload} />}
      {loading && !data && <LoadingBlock label="Loading dashboard..." />}

      {data && (
        <>
          <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
            <StatTile label="Images inspected" value={data.total} icon={<ImageIcon className="h-5 w-5" aria-hidden />} />
            <StatTile label="Normal" value={data.normal} icon={<CheckCircle2 className="h-5 w-5" aria-hidden />} tone="green" hint={data.total ? pct(data.normal / data.total) : undefined} />
            <StatTile label="Defective" value={data.defective} icon={<TriangleAlert className="h-5 w-5" aria-hidden />} tone="teal" hint={data.defect_rate != null ? `${pct(data.defect_rate)} of inspected` : undefined} />
            <StatTile label="Critical - needs attention" value={data.critical} icon={<OctagonAlert className="h-5 w-5" aria-hidden />} tone="red" hint={data.severity_model_used || data.critical ? undefined : "Needs a severity model"} />
          </div>

          {data.total === 0 ? (
            <div className="mt-6">
              <EmptyState icon={<Activity className="h-10 w-10" aria-hidden />} title={filtered ? "No inspections match these filters" : "No inspections yet"}
                action={!filtered ? <Link to="/inspect" className="btn-primary">Run your first inspection</Link> : undefined}>
                {filtered ? "Widen the date range or clear the filters." : "Save an inspection and this dashboard will fill with your real results. No sample data is shown."}
              </EmptyState>
            </div>
          ) : (
            <>
              <div className="mt-5 grid gap-5 lg:grid-cols-2">
                <Card title="Defect distribution" subtitle="Predicted class per saved inspection">
                  <div className="h-64" role="img" aria-label="Bar chart of predicted class counts">
                    <ResponsiveContainer><BarChart data={data.class_distribution} layout="vertical" margin={{ left: 8, right: 16 }}>
                      <CartesianGrid horizontal={false} stroke="#e1e7ef" /><XAxis type="number" allowDecimals={false} tick={{ fontSize: 12 }} />
                      <YAxis type="category" dataKey="name" width={110} tick={{ fontSize: 12 }} />
                      <Tooltip cursor={{ fill: "#f1f4f8" }} /><Bar dataKey="count" name="Inspections" fill="#1f6f4a" radius={[0, 6, 6, 0]} />
                    </BarChart></ResponsiveContainer>
                  </div>
                </Card>
                <Card title="Severity distribution" subtitle={data.severity_model_used ? "From the model's severity output" : "No severity model in use - defective cells are not rated"}>
                  <div className="h-64" role="img" aria-label="Bar chart of severity tiers">
                    <ResponsiveContainer><BarChart data={data.severity_distribution} margin={{ left: -8, right: 8 }}>
                      <CartesianGrid vertical={false} stroke="#e1e7ef" /><XAxis dataKey="label" tick={{ fontSize: 11 }} interval={0} />
                      <YAxis allowDecimals={false} tick={{ fontSize: 12 }} /><Tooltip cursor={{ fill: "#f1f4f8" }} />
                      <Bar dataKey="count" name="Inspections" radius={[6, 6, 0, 0]}>{data.severity_distribution.map((s) => <Cell key={s.tier} fill={TIER_STYLE[s.tier].hex} />)}</Bar>
                    </BarChart></ResponsiveContainer>
                  </div>
                </Card>
              </div>

              <div className="mt-5 grid gap-5 lg:grid-cols-3">
                <Card title="Recent inspection activity" className="lg:col-span-2" subtitle="Inspections per day">
                  <div className="h-60" role="img" aria-label="Line chart of inspections per day">
                    <ResponsiveContainer><LineChart data={data.trend} margin={{ left: -8, right: 12 }}>
                      <CartesianGrid vertical={false} stroke="#e1e7ef" /><XAxis dataKey="date" tick={{ fontSize: 11 }} /><YAxis allowDecimals={false} tick={{ fontSize: 12 }} />
                      <Tooltip />
                      <Line type="monotone" dataKey="total" name="Inspected" stroke="#12263f" strokeWidth={2} dot={{ r: 3 }} />
                      <Line type="monotone" dataKey="defective" name="Defective" stroke="#147e84" strokeWidth={2} dot={{ r: 3 }} />
                    </LineChart></ResponsiveContainer>
                  </div>
                </Card>
                <Card title="Model status">
                  <dl className="space-y-2 text-sm">
                    <div className="flex items-center gap-2"><Cpu className="h-4 w-4 text-navy-400" aria-hidden /><StatusPill tone={model?.ready ? "good" : "warn"}>{model?.ready ? "Ready" : "Not ready"}</StatusPill></div>
                    <div><dt className="text-xs text-navy-600">Model</dt><dd className="font-semibold">{model?.model_name ?? "Not configured"}</dd></div>
                    <div><dt className="text-xs text-navy-600">Outputs</dt><dd className="font-semibold">{model ? [model.tasks.defect.supported && "Defect", model.tasks.severity.supported && "Severity", model.gradcam.available && "Grad-CAM"].filter(Boolean).join(", ") || "None" : "-"}</dd></div>
                    <div><dt className="text-xs text-navy-600">Last inspection</dt><dd className="font-semibold">{fmtDateTime(data.last_inspection_at)}</dd></div>
                  </dl>
                </Card>
              </div>

              <div className="mt-5 grid gap-5 lg:grid-cols-2">
                <Card title="Maintenance priority list" subtitle="Open critical, moderate and unrated findings">
                  {data.priority_list.length === 0 ? <p className="text-sm text-navy-600">No open findings need attention.</p> : (
                    <ul className="divide-y divide-navy-100">
                      {data.priority_list.map((p) => (
                        <li key={p.id} className="flex flex-wrap items-center justify-between gap-2 py-2.5">
                          <div className="min-w-0"><Link className="break-all text-sm font-semibold text-solar-700 hover:underline" to={`/history?open=${encodeURIComponent(p.id)}`}>{p.filename}</Link>
                            <p className="text-xs text-navy-600">{MAINTENANCE_LABEL[p.maintenance_status]}{p.planned_date ? ` - planned ${fmtDate(p.planned_date)}` : ""}</p></div>
                          <TierBadge tier={p.tier} />
                        </li>))}
                    </ul>)}
                </Card>
                <Card title="Recent inspection results">
                  <ul className="divide-y divide-navy-100">
                    {data.recent.map((r) => (
                      <li key={r.id} className="flex flex-wrap items-center justify-between gap-2 py-2.5">
                        <div className="min-w-0"><Link className="break-all text-sm font-semibold text-solar-700 hover:underline" to={`/history?open=${encodeURIComponent(r.id)}`}>{r.filename}</Link>
                          <p className="text-xs text-navy-600">{r.predicted_class} &middot; {pct(r.confidence)} &middot; {fmtDateTime(r.created_at)}</p></div>
                        <TierBadge tier={r.tier} />
                      </li>))}
                  </ul>
                </Card>
              </div>
              <p className="mt-4 text-xs text-navy-600">{data.note}</p>
            </>
          )}
        </>
      )}
    </>
  );
}
