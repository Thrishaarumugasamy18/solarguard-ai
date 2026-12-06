import type { Analytics } from "../types";
import { Card } from "./ui";

export interface AFilters { from: string; to: string; batch: string; tier: string }
export const EMPTY_FILTERS: AFilters = { from: "", to: "", batch: "", tier: "" };

export default function AnalyticsFilters({ value, onChange, batches }: { value: AFilters; onChange: (v: AFilters) => void; batches: Analytics["batch_options"] | undefined }) {
  const set = (patch: Partial<AFilters>) => onChange({ ...value, ...patch });
  const active = value.from || value.to || value.batch || value.tier;
  return (
    <Card className="mb-5 !p-4">
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
        <div><label className="label" htmlFor="af-from">From</label><input id="af-from" type="date" className="input" value={value.from} max={value.to || undefined} onChange={(e) => set({ from: e.target.value })} /></div>
        <div><label className="label" htmlFor="af-to">To</label><input id="af-to" type="date" className="input" value={value.to} min={value.from || undefined} onChange={(e) => set({ to: e.target.value })} /></div>
        <div><label className="label" htmlFor="af-batch">Inspection batch</label>
          <select id="af-batch" className="input" value={value.batch} onChange={(e) => set({ batch: e.target.value })}>
            <option value="">All batches</option><option value="none">Single inspections</option>
            {batches?.map((b) => <option key={b.id} value={b.id}>{b.name} ({b.count})</option>)}
          </select></div>
        <div><label className="label" htmlFor="af-tier">Severity</label>
          <select id="af-tier" className="input" value={value.tier} onChange={(e) => set({ tier: e.target.value })}>
            <option value="">All</option><option value="critical">Critical</option><option value="moderate">Moderate</option><option value="mild">Mild</option><option value="unrated">Defective (severity n/a)</option><option value="normal">Normal</option>
          </select></div>
        <div className="flex items-end"><button className="btn-ghost w-full" disabled={!active} onClick={() => onChange(EMPTY_FILTERS)}>Clear filters</button></div>
      </div>
    </Card>
  );
}

export const toParams = (f: AFilters) => ({ date_from: f.from || undefined, date_to: f.to || undefined, batch_id: f.batch || undefined, tier: f.tier || undefined });
