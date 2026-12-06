import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { ArrowDown, ArrowUp, ChevronLeft, ChevronRight, FileDown, History, Loader2, Search, Trash2, X } from "lucide-react";
import InspectionEditor from "../components/InspectionEditor";
import ResultView from "../components/ResultView";
import { Card, ConfirmDialog, EmptyState, ErrorBanner, LoadingBlock, PageHeader, StatusPill, TierBadge, useToast } from "../components/ui";
import { useAsync } from "../hooks/useApp";
import { api, errorMessage } from "../services/api";
import { downloadUrl, fmtDateTime, MAINTENANCE_LABEL, pct } from "../lib/format";
import type { Inspection, MaintenanceStatus } from "../types";

const PAGE = 20;
const COLS: { key: string; label: string; sortable: boolean }[] = [
  { key: "created_at", label: "Date", sortable: true },
  { key: "filename", label: "Image", sortable: true },
  { key: "predicted_class", label: "Prediction", sortable: true },
  { key: "confidence", label: "Confidence", sortable: true },
  { key: "tier", label: "Priority", sortable: true },
  { key: "review_status", label: "Review", sortable: true },
  { key: "maintenance_status", label: "Maintenance", sortable: true },
];

export default function HistoryPage() {
  const toast = useToast();
  const [params, setParams] = useSearchParams();
  const [q, setQ] = useState("");
  const [tier, setTier] = useState("");
  const [review, setReview] = useState("");
  const [maint, setMaint] = useState("");
  const [from, setFrom] = useState("");
  const [to, setTo] = useState("");
  const [sort, setSort] = useState("created_at");
  const [order, setOrder] = useState<"asc" | "desc">("desc");
  const [page, setPage] = useState(0);
  const [debouncedQ, setDebouncedQ] = useState("");
  const batch = params.get("batch") ?? "";
  const openId = params.get("open");

  const [openRec, setOpenRec] = useState<Inspection | null>(null);
  const [openErr, setOpenErr] = useState<string | null>(null);
  const [toDelete, setToDelete] = useState<Inspection | null>(null);
  const [deleting, setDeleting] = useState(false);

  useEffect(() => { const t = setTimeout(() => { setDebouncedQ(q); setPage(0); }, 300); return () => clearTimeout(t); }, [q]);

  const filters = { q: debouncedQ, tier, review_status: review, maintenance_status: maint, date_from: from, date_to: to, batch_id: batch };
  const list = useAsync(() => api.listInspections({ ...filters, sort, order, limit: PAGE, offset: page * PAGE }),
    [debouncedQ, tier, review, maint, from, to, batch, sort, order, page]);

  useEffect(() => {
    if (!openId) { setOpenRec(null); setOpenErr(null); return; }
    let live = true;
    setOpenErr(null);
    api.getInspection(openId).then((r) => live && setOpenRec(r)).catch((e) => live && setOpenErr(errorMessage(e)));
    return () => { live = false; };
  }, [openId]);

  function setOpen(id: string | null) {
    const next = new URLSearchParams(params);
    if (id) next.set("open", id); else next.delete("open");
    setParams(next, { replace: false });
  }

  function toggleSort(key: string) {
    if (sort === key) setOrder(order === "asc" ? "desc" : "asc"); else { setSort(key); setOrder(key === "created_at" || key === "confidence" ? "desc" : "asc"); }
    setPage(0);
  }

  async function confirmDelete() {
    if (!toDelete) return;
    setDeleting(true);
    try {
      await api.deleteInspection(toDelete.id);
      toast("success", "Inspection deleted.");
      if (openId === toDelete.id) setOpen(null);
      setToDelete(null);
      list.reload();
    } catch (e) { toast("error", errorMessage(e)); } finally { setDeleting(false); }
  }

  const data = list.data;
  const totalPages = data ? Math.max(1, Math.ceil(data.total / PAGE)) : 1;
  const anyFilter = !!(debouncedQ || tier || review || maint || from || to || batch);
  const csvParams = { q: debouncedQ, tier, review_status: review, maintenance_status: maint, date_from: from, date_to: to, batch_id: batch };

  function updateRow(updated: Inspection) {
    setOpenRec(updated);
    list.reload();
  }

  return (
    <>
      <PageHeader title="Inspection History" description="Every saved inspection with its prediction, engineer review and maintenance state. Search, filter, sort and open any record."
        actions={<button className="btn-ghost" disabled={!data?.total} onClick={() => downloadUrl(api.csvUrl(csvParams))}><FileDown className="h-4 w-4" aria-hidden /> Export CSV</button>} />

      <Card className="mb-5">
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-6">
          <div className="sm:col-span-2">
            <label className="label" htmlFor="h-q">Search</label>
            <div className="relative"><Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-navy-400" aria-hidden /><input id="h-q" className="input pl-9" placeholder="Filename, ID or notes" value={q} onChange={(e) => setQ(e.target.value)} /></div>
          </div>
          <div><label className="label" htmlFor="h-tier">Priority</label>
            <select id="h-tier" className="input" value={tier} onChange={(e) => { setTier(e.target.value); setPage(0); }}>
              <option value="">All</option><option value="critical">Critical</option><option value="moderate">Moderate</option><option value="mild">Mild</option><option value="unrated">Defective (severity n/a)</option><option value="normal">Normal</option>
            </select></div>
          <div><label className="label" htmlFor="h-rev">Review</label>
            <select id="h-rev" className="input" value={review} onChange={(e) => { setReview(e.target.value); setPage(0); }}>
              <option value="">All</option><option value="unreviewed">Awaiting review</option><option value="reviewed">Reviewed</option>
            </select></div>
          <div><label className="label" htmlFor="h-m">Maintenance</label>
            <select id="h-m" className="input" value={maint} onChange={(e) => { setMaint(e.target.value); setPage(0); }}>
              <option value="">All</option>{(Object.keys(MAINTENANCE_LABEL) as MaintenanceStatus[]).map((k) => <option key={k} value={k}>{MAINTENANCE_LABEL[k]}</option>)}
            </select></div>
          <div><label className="label" htmlFor="h-b">Batch</label>
            <select id="h-b" className="input" value={batch} onChange={(e) => { const n = new URLSearchParams(params); if (e.target.value) n.set("batch", e.target.value); else n.delete("batch"); setParams(n); setPage(0); }}>
              <option value="">All</option><option value="none">Single inspections</option>
              {data?.batches.map((b) => <option key={b.id} value={b.id}>{b.name} ({b.count})</option>)}
            </select></div>
          <div><label className="label" htmlFor="h-f">From</label><input id="h-f" type="date" className="input" value={from} max={to || undefined} onChange={(e) => { setFrom(e.target.value); setPage(0); }} /></div>
          <div><label className="label" htmlFor="h-t">To</label><input id="h-t" type="date" className="input" value={to} min={from || undefined} onChange={(e) => { setTo(e.target.value); setPage(0); }} /></div>
          {anyFilter && <div className="flex items-end"><button className="btn-ghost w-full" onClick={() => { setQ(""); setDebouncedQ(""); setTier(""); setReview(""); setMaint(""); setFrom(""); setTo(""); const n = new URLSearchParams(params); n.delete("batch"); setParams(n); setPage(0); }}><X className="h-4 w-4" aria-hidden /> Clear filters</button></div>}
        </div>
      </Card>

      {list.error && <ErrorBanner message={list.error} onRetry={list.reload} />}
      {list.loading && !data && <LoadingBlock label="Loading inspections..." />}

      {data && data.total === 0 && (
        <EmptyState icon={<History className="h-10 w-10" aria-hidden />} title={anyFilter ? "No inspections match these filters" : "No saved inspections yet"}
          action={!anyFilter ? <Link className="btn-primary" to="/inspect">Inspect a solar cell</Link> : undefined}>
          {anyFilter ? "Try removing a filter or searching for something else." : "Analyse an image and choose Save inspection - it will appear here and survive restarts."}
        </EmptyState>
      )}

      {data && data.total > 0 && (
        <Card className="!p-0">
          <div className="overflow-x-auto">
            <table className="w-full min-w-[820px] text-left text-sm">
              <thead className="border-b border-navy-100 text-xs uppercase tracking-wide text-navy-600">
                <tr>
                  {COLS.map((c) => (
                    <th key={c.key} className="px-4 py-3" aria-sort={sort === c.key ? (order === "asc" ? "ascending" : "descending") : "none"}>
                      <button className="inline-flex items-center gap-1 font-bold uppercase" onClick={() => toggleSort(c.key)}>
                        {c.label}{sort === c.key && (order === "asc" ? <ArrowUp className="h-3 w-3" aria-hidden /> : <ArrowDown className="h-3 w-3" aria-hidden />)}
                      </button>
                    </th>
                  ))}
                  <th className="px-4 py-3"><span className="sr-only">Actions</span></th>
                </tr>
              </thead>
              <tbody className={list.loading ? "opacity-60" : ""}>
                {data.items.map((r) => (
                  <tr key={r.id} className="border-t border-navy-100 hover:bg-navy-50/50">
                    <td className="whitespace-nowrap px-4 py-3 text-navy-600">{fmtDateTime(r.created_at)}</td>
                    <td className="max-w-[14rem] px-4 py-3"><button className="break-all text-left font-semibold text-solar-700 underline-offset-2 hover:underline" onClick={() => setOpen(r.id)}>{r.filename}</button><p className="font-mono text-[11px] text-navy-400">{r.id}</p></td>
                    <td className="px-4 py-3">{r.predicted_class ?? "-"}</td>
                    <td className="px-4 py-3 tabular-nums">{pct(r.confidence)}</td>
                    <td className="px-4 py-3"><TierBadge tier={r.tier} /></td>
                    <td className="px-4 py-3"><StatusPill tone={r.review_status === "reviewed" ? "good" : "warn"}>{r.review_status === "reviewed" ? "Reviewed" : "Awaiting"}</StatusPill></td>
                    <td className="px-4 py-3"><StatusPill>{MAINTENANCE_LABEL[r.maintenance_status]}</StatusPill></td>
                    <td className="whitespace-nowrap px-4 py-3 text-right">
                      <button className="btn-ghost !px-3 !py-1.5" onClick={() => setOpen(r.id)}>Details</button>
                      <button className="ml-1 rounded-lg p-2 text-red-700 hover:bg-red-50" aria-label={`Delete inspection ${r.id}`} onClick={() => setToDelete(r)}><Trash2 className="h-4 w-4" /></button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-navy-100 px-4 py-3 text-sm text-navy-600">
            <span>{data.total} record{data.total === 1 ? "" : "s"} &middot; page {page + 1} of {totalPages}</span>
            <span className="flex gap-2">
              <button className="btn-ghost !py-1.5" disabled={page === 0} onClick={() => setPage(page - 1)}><ChevronLeft className="h-4 w-4" aria-hidden />Prev</button>
              <button className="btn-ghost !py-1.5" disabled={page + 1 >= totalPages} onClick={() => setPage(page + 1)}>Next<ChevronRight className="h-4 w-4" aria-hidden /></button>
            </span>
          </div>
        </Card>
      )}

      {openId && (
        <div className="fixed inset-0 z-40 flex justify-end" role="dialog" aria-modal="true" aria-label="Inspection details">
          <div className="absolute inset-0 bg-navy-950/50" onClick={() => setOpen(null)} />
          <div className="relative h-full w-full max-w-3xl overflow-y-auto bg-paper p-4 shadow-2xl sm:p-6">
            <div className="mb-4 flex items-center justify-between">
              <h2 className="text-lg font-extrabold">Inspection details</h2>
              <button className="rounded-lg p-2 hover:bg-navy-100" aria-label="Close details" onClick={() => setOpen(null)}><X className="h-5 w-5" /></button>
            </div>
            {openErr && <ErrorBanner message={openErr} />}
            {!openRec && !openErr && <div className="flex justify-center py-10"><Loader2 className="h-6 w-6 animate-spin text-navy-400" aria-label="Loading" /></div>}
            {openRec && (
              <div className="space-y-5">
                <ResultView r={openRec} actions={
                  <div className="flex flex-wrap gap-2">
                    <button className="btn-primary" onClick={() => downloadUrl(api.reportPdfUrl(openRec.id))}><FileDown className="h-4 w-4" aria-hidden /> Download report (PDF)</button>
                    <button className="btn-danger" onClick={() => setToDelete(openRec)}><Trash2 className="h-4 w-4" aria-hidden /> Delete inspection</button>
                  </div>} />
                <InspectionEditor r={openRec} onSaved={updateRow} />
              </div>
            )}
          </div>
        </div>
      )}

      <ConfirmDialog open={!!toDelete} busy={deleting} title="Delete this inspection?" onCancel={() => setToDelete(null)} onConfirm={confirmDelete}
        message={<>This permanently removes <span className="font-mono text-xs font-semibold">{toDelete?.id}</span> ({toDelete?.filename}), its notes and any stored images from this computer. This cannot be undone.</>} />
    </>
  );
}
