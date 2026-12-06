import { useState } from "react";
import { Link } from "react-router-dom";
import { FileDown, FileSpreadsheet, FileText } from "lucide-react";
import { Card, EmptyState, ErrorBanner, LoadingBlock, PageHeader, TierBadge } from "../components/ui";
import { useAsync } from "../hooks/useApp";
import { api } from "../services/api";
import { downloadUrl, fmtDateTime, pct } from "../lib/format";

export default function ReportsPage() {
  const [batch, setBatch] = useState("");
  const [q, setQ] = useState("");
  const { data, error, loading, reload } = useAsync(() => api.listInspections({ batch_id: batch, q, sort: "created_at", order: "desc", limit: 50 }), [batch, q]);

  return (
    <>
      <PageHeader title="Reports" description="Download a PDF report for any saved inspection, or export saved results as CSV. Reports contain the real saved prediction data - nothing is pre-filled." />

      <div className="mb-5 grid gap-5 md:grid-cols-2">
        <Card title="Single-inspection PDF" subtitle="Includes image, prediction, severity (if supported), confidence, Grad-CAM (if generated), recommendation, notes and the AI disclaimer.">
          <p className="flex items-start gap-2 text-sm text-navy-600"><FileText className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />Pick an inspection from the list below. If images were not stored, the report says so instead of showing an empty picture.</p>
        </Card>
        <Card title="CSV export" subtitle="Spreadsheet-ready results for the selected batch (or everything).">
          <div className="flex flex-wrap items-end gap-3">
            <div className="min-w-[12rem] flex-1"><label className="label" htmlFor="r-batch">Batch</label>
              <select id="r-batch" className="input" value={batch} onChange={(e) => setBatch(e.target.value)}>
                <option value="">All inspections</option><option value="none">Single inspections</option>
                {data?.batches.map((b) => <option key={b.id} value={b.id}>{b.name} ({b.count})</option>)}
              </select></div>
            <button className="btn-primary" disabled={!data?.total} onClick={() => downloadUrl(api.csvUrl({ batch_id: batch, q }))}><FileSpreadsheet className="h-4 w-4" aria-hidden /> Export CSV</button>
          </div>
        </Card>
      </div>

      <Card title="Saved inspections" actions={<div className="w-56"><label className="sr-only" htmlFor="r-q">Search</label><input id="r-q" className="input" placeholder="Search filename, ID, notes" value={q} onChange={(e) => setQ(e.target.value)} /></div>}>
        {error && <ErrorBanner message={error} onRetry={reload} />}
        {loading && !data && <LoadingBlock />}
        {data && data.total === 0 && <EmptyState title="No saved inspections" action={<Link className="btn-primary" to="/inspect">Run an inspection</Link>}>Save an inspection to generate its report.</EmptyState>}
        {data && data.total > 0 && (
          <>
            <ul className="divide-y divide-navy-100">
              {data.items.map((r) => (
                <li key={r.id} className="flex flex-wrap items-center justify-between gap-3 py-3">
                  <div className="min-w-0"><Link className="break-all font-semibold text-solar-700 hover:underline" to={`/history?open=${encodeURIComponent(r.id)}`}>{r.filename}</Link>
                    <p className="text-xs text-navy-600">{r.id} &middot; {fmtDateTime(r.created_at)} &middot; {r.predicted_class} {pct(r.confidence)}</p></div>
                  <div className="flex items-center gap-3"><TierBadge tier={r.tier} />
                    <button className="btn-ghost !py-1.5" onClick={() => downloadUrl(api.reportPdfUrl(r.id))} aria-label={`Download PDF report for ${r.filename}`}><FileDown className="h-4 w-4" aria-hidden /> PDF</button></div>
                </li>))}
            </ul>
            {data.total > data.items.length && <p className="mt-3 text-xs text-navy-600">Showing the latest {data.items.length} of {data.total}. Refine the search to find older records.</p>}
          </>)}
      </Card>
    </>
  );
}
