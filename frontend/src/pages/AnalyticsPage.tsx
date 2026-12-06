import { useState } from "react";
import { Link } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { BarChart3 } from "lucide-react";
import AnalyticsFilters, { EMPTY_FILTERS, toParams, type AFilters } from "../components/AnalyticsFilters";
import { Card, EmptyState, ErrorBanner, LoadingBlock, Notice, PageHeader } from "../components/ui";
import { useAsync } from "../hooks/useApp";
import { api } from "../services/api";
import { fmtDateTime, MAINTENANCE_LABEL, pct, TIER_STYLE } from "../lib/format";

const grid = { stroke: "#e1e7ef" };

export default function AnalyticsPage() {
  const [f, setF] = useState<AFilters>(EMPTY_FILTERS);
  const { data, error, loading, reload } = useAsync(() => api.analytics(toParams(f)), [f.from, f.to, f.batch, f.tier]);

  const batchChart = data?.batches.map((b) => ({ name: b.name.length > 18 ? `${b.name.slice(0, 17)}...` : b.name, full: b.name, Normal: b.normal, Mild: b.mild, Moderate: b.moderate, Critical: b.critical, "Severity n/a": b.unrated })) ?? [];
  const maintChart = data?.maintenance_status.map((m) => ({ name: MAINTENANCE_LABEL[m.status], count: m.count })) ?? [];

  return (
    <>
      <PageHeader title="Defect Analytics" description="Statistics calculated from your saved inspection records. Counts reflect model predictions, not measured energy loss, power loss or financial impact." />
      <AnalyticsFilters value={f} onChange={setF} batches={data?.batch_options} />
      {error && <ErrorBanner message={error} onRetry={reload} />}
      {loading && !data && <LoadingBlock label="Calculating analytics..." />}

      {data && data.total === 0 && (
        <EmptyState icon={<BarChart3 className="h-10 w-10" aria-hidden />} title="No saved inspections to analyse"
          action={<Link className="btn-primary" to="/inspect">Run an inspection</Link>}>Analytics are built only from saved inspection records. Nothing here is sample data.</EmptyState>
      )}

      {data && data.total > 0 && (
        <div className="space-y-5">
          {!data.severity_model_used && <Notice tone="info" title="No severity data">The saved results come from a model without a severity output, so the severity chart only separates normal from defective-but-unrated cells.</Notice>}
          <div className="grid gap-5 lg:grid-cols-2">
            <Card title="Defect class distribution">
              <div className="h-64" role="img" aria-label="Bar chart of defect class counts"><ResponsiveContainer><BarChart data={data.class_distribution} layout="vertical" margin={{ left: 8, right: 16 }}>
                <CartesianGrid horizontal={false} {...grid} /><XAxis type="number" allowDecimals={false} tick={{ fontSize: 12 }} /><YAxis type="category" dataKey="name" width={110} tick={{ fontSize: 12 }} />
                <Tooltip cursor={{ fill: "#f1f4f8" }} /><Bar dataKey="count" name="Inspections" fill="#1f6f4a" radius={[0, 6, 6, 0]} /></BarChart></ResponsiveContainer></div>
            </Card>
            <Card title="Severity distribution">
              <div className="h-64" role="img" aria-label="Bar chart of severity tiers"><ResponsiveContainer><BarChart data={data.severity_distribution} margin={{ left: -8, right: 8 }}>
                <CartesianGrid vertical={false} {...grid} /><XAxis dataKey="label" tick={{ fontSize: 11 }} interval={0} /><YAxis allowDecimals={false} tick={{ fontSize: 12 }} /><Tooltip cursor={{ fill: "#f1f4f8" }} />
                <Bar dataKey="count" name="Inspections" radius={[6, 6, 0, 0]}>{data.severity_distribution.map((s) => <Cell key={s.tier} fill={TIER_STYLE[s.tier].hex} />)}</Bar></BarChart></ResponsiveContainer></div>
            </Card>
          </div>

          <Card title="Inspection trend over time" subtitle="Saved inspections per day">
            <div className="h-64" role="img" aria-label="Line chart of inspections per day"><ResponsiveContainer><LineChart data={data.trend} margin={{ left: -8, right: 12 }}>
              <CartesianGrid vertical={false} {...grid} /><XAxis dataKey="date" tick={{ fontSize: 11 }} /><YAxis allowDecimals={false} tick={{ fontSize: 12 }} /><Tooltip /><Legend />
              <Line type="monotone" dataKey="total" name="Inspected" stroke="#12263f" strokeWidth={2} dot={{ r: 3 }} />
              <Line type="monotone" dataKey="defective" name="Defective" stroke="#147e84" strokeWidth={2} dot={{ r: 3 }} />
              <Line type="monotone" dataKey="critical" name="Critical" stroke="#b42318" strokeWidth={2} dot={{ r: 3 }} /></LineChart></ResponsiveContainer></div>
          </Card>

          <div className="grid gap-5 lg:grid-cols-2">
            <Card title="Critical findings by batch">
              <div className="h-64" role="img" aria-label="Bar chart of critical findings per batch"><ResponsiveContainer><BarChart data={batchChart} margin={{ left: -8, right: 8 }}>
                <CartesianGrid vertical={false} {...grid} /><XAxis dataKey="name" tick={{ fontSize: 11 }} interval={0} /><YAxis allowDecimals={false} tick={{ fontSize: 12 }} />
                <Tooltip cursor={{ fill: "#f1f4f8" }} labelFormatter={(_l, p) => p?.[0]?.payload?.full ?? ""} /><Bar dataKey="Critical" fill="#b42318" radius={[6, 6, 0, 0]} /></BarChart></ResponsiveContainer></div>
            </Card>
            <Card title="Maintenance status">
              <div className="h-64" role="img" aria-label="Bar chart of maintenance status counts"><ResponsiveContainer><BarChart data={maintChart} margin={{ left: -8, right: 8 }}>
                <CartesianGrid vertical={false} {...grid} /><XAxis dataKey="name" tick={{ fontSize: 11 }} interval={0} /><YAxis allowDecimals={false} tick={{ fontSize: 12 }} /><Tooltip cursor={{ fill: "#f1f4f8" }} />
                <Bar dataKey="count" name="Inspections" fill="#2c4468" radius={[6, 6, 0, 0]} /></BarChart></ResponsiveContainer></div>
            </Card>
          </div>

          <Card title="Batch comparison" subtitle="Result mix per inspection batch">
            <div className="h-72" role="img" aria-label="Stacked bar chart comparing batches"><ResponsiveContainer><BarChart data={batchChart} margin={{ left: -8, right: 8 }}>
              <CartesianGrid vertical={false} {...grid} /><XAxis dataKey="name" tick={{ fontSize: 11 }} interval={0} /><YAxis allowDecimals={false} tick={{ fontSize: 12 }} /><Tooltip cursor={{ fill: "#f1f4f8" }} labelFormatter={(_l, p) => p?.[0]?.payload?.full ?? ""} /><Legend />
              <Bar dataKey="Normal" stackId="a" fill={TIER_STYLE.normal.hex} /><Bar dataKey="Mild" stackId="a" fill={TIER_STYLE.mild.hex} /><Bar dataKey="Moderate" stackId="a" fill={TIER_STYLE.moderate.hex} />
              <Bar dataKey="Critical" stackId="a" fill={TIER_STYLE.critical.hex} /><Bar dataKey="Severity n/a" stackId="a" fill={TIER_STYLE.unrated.hex} /></BarChart></ResponsiveContainer></div>
            <div className="mt-4 overflow-x-auto">
              <table className="w-full min-w-[560px] text-left text-sm">
                <thead className="text-xs uppercase tracking-wide text-navy-600"><tr><th className="py-2 pr-3">Batch</th><th className="pr-3">Images</th><th className="pr-3">Defective</th><th className="pr-3">Defect rate</th><th className="pr-3">Critical</th><th>Last inspection</th></tr></thead>
                <tbody>{data.batches.map((b) => (
                  <tr key={b.batch_id ?? "single"} className="border-t border-navy-100"><td className="py-2 pr-3 font-semibold">{b.batch_id ? <Link className="text-solar-700 hover:underline" to={`/history?batch=${encodeURIComponent(b.batch_id)}`}>{b.name}</Link> : b.name}</td>
                    <td className="pr-3 tabular-nums">{b.total}</td><td className="pr-3 tabular-nums">{b.defective}</td><td className="pr-3 tabular-nums">{pct(b.defect_rate)}</td><td className="pr-3 tabular-nums">{b.critical}</td><td className="text-navy-600">{fmtDateTime(b.last_at)}</td></tr>))}</tbody>
              </table>
            </div>
          </Card>
          <p className="text-xs text-navy-600">{data.note}</p>
        </div>
      )}
    </>
  );
}
