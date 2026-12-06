import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { CalendarCheck, Loader2, Save } from "lucide-react";
import ModelBanner from "../components/ModelBanner";
import { Card, EmptyState, ErrorBanner, LoadingBlock, Notice, PageHeader, TierBadge, useToast } from "../components/ui";
import { useAsync } from "../hooks/useApp";
import { api, errorMessage } from "../services/api";
import { fmtDateTime, MAINTENANCE_LABEL, pct } from "../lib/format";
import type { Inspection, MaintenanceStatus, Tier } from "../types";

const GROUPS: { id: string; title: string; tiers: Tier[]; text: string }[] = [
  { id: "critical", title: "Critical", tiers: ["critical"], text: "Urgent engineer review" },
  { id: "moderate", title: "Moderate", tiers: ["moderate"], text: "Schedule a follow-up inspection" },
  { id: "mild", title: "Mild / severity not rated", tiers: ["mild", "unrated"], text: "Monitor or inspect as appropriate" },
  { id: "normal", title: "Normal", tiers: ["normal"], text: "No defect-related action indicated by the model" },
];
const WORKFLOW: MaintenanceStatus[] = ["pending", "under_maintenance", "resolved"];

function PlannerItem({ r, onChanged }: { r: Inspection; onChanged: () => void }) {
  const toast = useToast();
  const [status, setStatus] = useState(r.maintenance_status);
  const [date, setDate] = useState(r.planned_date ?? "");
  const [notes, setNotes] = useState(r.maintenance_notes ?? "");
  const [busy, setBusy] = useState(false);
  useEffect(() => { setStatus(r.maintenance_status); setDate(r.planned_date ?? ""); setNotes(r.maintenance_notes ?? ""); }, [r.maintenance_status, r.planned_date, r.maintenance_notes, r.updated_at]);
  const dirty = status !== r.maintenance_status || date !== (r.planned_date ?? "") || notes !== (r.maintenance_notes ?? "");

  async function save() {
    setBusy(true);
    try { await api.updateInspection(r.id, { maintenance_status: status, planned_date: date, maintenance_notes: notes }); toast("success", "Maintenance plan updated."); onChanged(); }
    catch (e) { toast("error", errorMessage(e)); } finally { setBusy(false); }
  }
  const sid = `p-${r.id}`;
  return (
    <li className="rounded-xl border border-navy-100 bg-white p-3.5">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0">
          <Link className="break-all text-sm font-bold text-solar-700 hover:underline" to={`/history?open=${encodeURIComponent(r.id)}`}>{r.filename}</Link>
          <p className="text-xs text-navy-600">{r.predicted_class} &middot; {pct(r.confidence)} &middot; {fmtDateTime(r.created_at)}</p>
        </div>
        <TierBadge tier={r.tier} />
      </div>
      <p className="mt-2 text-xs text-navy-600">Suggested: {r.recommendation}</p>
      <div className="mt-3 grid gap-3 sm:grid-cols-2">
        <fieldset>
          <legend className="label">Status</legend>
          <div className="flex flex-wrap gap-1.5">
            {(r.tier === "normal" ? (["not_required", ...WORKFLOW] as MaintenanceStatus[]) : WORKFLOW).map((s) => (
              <button key={s} type="button" aria-pressed={status === s} onClick={() => setStatus(s)}
                className={`rounded-lg border px-2.5 py-1.5 text-xs font-semibold ${status === s ? "border-navy-900 bg-navy-900 text-white" : "border-navy-200 bg-white text-navy-800 hover:bg-navy-50"}`}>{MAINTENANCE_LABEL[s]}</button>))}
          </div>
        </fieldset>
        <div><label className="label" htmlFor={`${sid}-d`}>Planned inspection date</label><input id={`${sid}-d`} type="date" className="input" value={date} onChange={(e) => setDate(e.target.value)} /></div>
        <div className="sm:col-span-2"><label className="label" htmlFor={`${sid}-n`}>Maintenance notes</label><textarea id={`${sid}-n`} className="input min-h-[60px]" maxLength={5000} value={notes} onChange={(e) => setNotes(e.target.value)} /></div>
      </div>
      {dirty && <button className="btn-primary mt-3 !py-2" onClick={save} disabled={busy}>{busy ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : <Save className="h-4 w-4" aria-hidden />} Save plan</button>}
    </li>
  );
}

export default function PlannerPage() {
  const [hideResolved, setHideResolved] = useState(true);
  const { data, error, loading, reload } = useAsync(() => api.listInspections({ sort: "tier", order: "asc", limit: 500 }), []);
  const items = data?.items ?? [];

  const grouped = useMemo(() => GROUPS.map((g) => {
    const all = items.filter((i) => g.tiers.includes(i.tier));
    const shown = hideResolved ? all.filter((i) => i.maintenance_status !== "resolved") : all;
    return { ...g, all: all.length, shown };
  }), [items, hideResolved]);

  return (
    <>
      <PageHeader title="Maintenance Planner" description="Findings grouped by recommended priority. Statuses, dates and notes are workflow records for your team - recommendations, not guaranteed engineering decisions."
        actions={<label className="flex items-center gap-2 text-sm font-semibold"><input type="checkbox" checked={hideResolved} onChange={(e) => setHideResolved(e.target.checked)} /> Hide resolved</label>} />
      <div className="mb-5"><ModelBanner compact /></div>
      {error && <ErrorBanner message={error} onRetry={reload} />}
      {loading && !data && <LoadingBlock label="Loading planner..." />}
      {data && items.length === 0 && (
        <EmptyState icon={<CalendarCheck className="h-10 w-10" aria-hidden />} title="Nothing to plan yet" action={<Link className="btn-primary" to="/inspect">Run an inspection</Link>}>Saved inspections appear here, grouped by priority.</EmptyState>
      )}
      {data && items.length > 0 && (
        <div className="space-y-5">
          {data.total > items.length && <Notice tone="warn">Showing the {items.length} most relevant of {data.total} records. Use Inspection History filters for the rest.</Notice>}
          {grouped.map((g) => (
            <Card key={g.id} title={`${g.title} (${g.shown.length}${g.shown.length !== g.all ? ` of ${g.all}` : ""})`} subtitle={g.text}>
              {g.shown.length === 0 ? <p className="text-sm text-navy-600">{g.all ? "All items in this group are resolved." : "No inspections in this group."}</p> : (
                <ul className="grid gap-3 xl:grid-cols-2">{g.shown.map((r) => <PlannerItem key={r.id} r={r} onChanged={reload} />)}</ul>)}
            </Card>))}
        </div>
      )}
    </>
  );
}
