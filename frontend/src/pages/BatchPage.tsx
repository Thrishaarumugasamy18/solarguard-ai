import { useMemo, useRef, useState, type DragEvent } from "react";
import { Link } from "react-router-dom";
import { CheckCircle2, CircleAlert, Clock, FileDown, Loader2, Play, Square, Trash2, UploadCloud } from "lucide-react";
import ModelBanner from "../components/ModelBanner";
import { Card, EmptyState, PageHeader, StatTile, TierBadge, useToast } from "../components/ui";
import { useApp } from "../hooks/useApp";
import { api, errorMessage } from "../services/api";
import { csvEscape, downloadText, pct } from "../lib/format";
import type { Inspection } from "../types";
import { validateFile } from "./InspectPage";

type ItemState = "queued" | "invalid" | "running" | "done" | "failed" | "cancelled";
interface Item { key: string; file: File; state: ItemState; error?: string; result?: Inspection }

let counter = 0;

export default function BatchPage() {
  const { config, model, backendUp } = useApp();
  const toast = useToast();
  const maxMb = config?.max_upload_mb ?? 10;
  const maxFiles = config?.max_batch_files ?? 100;
  const inputRef = useRef<HTMLInputElement>(null);
  const cancelRef = useRef(false);

  const [items, setItems] = useState<Item[]>([]);
  const [running, setRunning] = useState(false);
  const [batchName, setBatchName] = useState("");
  const [saveToHistory, setSaveToHistory] = useState(true);
  const [storeImages, setStoreImages] = useState(true);
  const [dragging, setDragging] = useState(false);
  const [batchId, setBatchId] = useState<string | null>(null);

  const modelReady = !!model?.ready && backendUp !== false;

  function addFiles(list: FileList | File[]) {
    const incoming = Array.from(list);
    setItems((cur) => {
      const known = new Set(cur.map((i) => `${i.file.name}:${i.file.size}:${i.file.lastModified}`));
      const next = [...cur];
      let skippedDup = 0, skippedLimit = 0;
      for (const f of incoming) {
        const sig = `${f.name}:${f.size}:${f.lastModified}`;
        if (known.has(sig)) { skippedDup++; continue; }
        if (next.length >= maxFiles) { skippedLimit++; continue; }
        known.add(sig);
        const problem = validateFile(f, maxMb);
        next.push({ key: `f${++counter}`, file: f, state: problem ? "invalid" : "queued", error: problem ?? undefined });
      }
      if (skippedDup) toast("info", `${skippedDup} duplicate file(s) were skipped.`);
      if (skippedLimit) toast("error", `Only ${maxFiles} images are allowed per batch; ${skippedLimit} were not added.`);
      return next;
    });
  }

  function onDrop(e: DragEvent) { e.preventDefault(); setDragging(false); const dropped = e.dataTransfer?.files; if (dropped) addFiles(dropped); }

  const update = (key: string, patch: Partial<Item>) => setItems((cur) => cur.map((i) => (i.key === key ? { ...i, ...patch } : i)));

  async function start() {
    const queue = items.filter((i) => i.state === "queued" || i.state === "failed" || i.state === "cancelled");
    if (!queue.length) return;
    const id = batchId ?? `BATCH-${new Date().toISOString().replace(/[-:T]/g, "").slice(0, 14)}`;
    setBatchId(id);
    const name = batchName.trim() || id;
    cancelRef.current = false;
    setRunning(true);
    for (const it of queue) {
      if (cancelRef.current) { update(it.key, { state: "cancelled" }); continue; }
      update(it.key, { state: "running", error: undefined });
      try {
        const r = await api.predict(it.file, { save: saveToHistory, storeImages, batchId: id, batchName: name });
        update(it.key, { state: "done", result: r });
      } catch (e) {
        update(it.key, { state: "failed", error: errorMessage(e) });
      }
    }
    setRunning(false);
    toast("success", cancelRef.current ? "Batch stopped." : "Batch finished.");
  }

  const stats = useMemo(() => {
    const done = items.filter((i) => i.state === "done" && i.result).map((i) => i.result as Inspection);
    return {
      done: done.length,
      normal: done.filter((r) => r.tier === "normal").length,
      defective: done.filter((r) => r.tier !== "normal").length,
      critical: done.filter((r) => r.tier === "critical").length,
      failed: items.filter((i) => i.state === "failed").length,
      invalid: items.filter((i) => i.state === "invalid").length,
      pending: items.filter((i) => i.state === "queued" || i.state === "running" || i.state === "cancelled").length,
    };
  }, [items]);

  function exportCsv() {
    const head = ["Filename", "Status", "Predicted class", "Confidence", "Severity", "Severity confidence", "Priority tier", "Recommendation", "Inspection ID", "Saved to history", "Error"];
    const rows = items.map((i) => {
      const r = i.result;
      return [
        i.file.name, i.state === "done" ? "completed" : i.state, r?.predicted_class ?? "", r?.confidence != null ? r.confidence.toFixed(4) : "",
        r ? (r.severity.available ? r.severity.class_name : "Not available") : "", r?.severity.confidence != null ? r.severity.confidence.toFixed(4) : "",
        r?.tier ?? "", r?.recommendation ?? "", r?.id ?? "", r ? (r.saved ? "yes" : "no") : "", i.error ?? "",
      ].map(csvEscape).join(",");
    });
    downloadText(`solarguard_batch_${(batchId ?? "results")}.csv`, [head.join(","), ...rows].join("\r\n"));
  }

  const rank = (i: Item) => (i.state === "done" && i.result ? ({ critical: 0, moderate: 1, mild: 2, unrated: 3, normal: 4 }[i.result.tier] ?? 5) : 9);
  const ordered = running ? items : [...items].sort((a, b) => rank(a) - rank(b));

  return (
    <>
      <PageHeader title="Batch Inspection" description="Analyse many images in one run. Every image goes through the same trained model; an image that fails never stops the rest of the batch." />
      <div className="mb-5"><ModelBanner /></div>

      <div className="grid gap-5 lg:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
        <Card title="1. Select images" subtitle={`JPG, JPEG or PNG, up to ${maxMb} MB each, ${maxFiles} images per batch.`}>
          <div onDragOver={(e) => { e.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={onDrop}
            className={`flex flex-col items-center rounded-2xl border-2 border-dashed p-6 text-center ${dragging ? "border-teal2-500 bg-teal2-50" : "border-navy-200 bg-navy-50/50"}`}>
            <UploadCloud className="h-8 w-8 text-navy-400" aria-hidden />
            <p className="mt-2 font-bold">Drop images here or</p>
            <button className="btn-navy mt-2" onClick={() => inputRef.current?.click()} disabled={running}>Select images</button>
            <input ref={inputRef} type="file" multiple accept=".jpg,.jpeg,.png,image/jpeg,image/png" className="sr-only" aria-label="Select solar cell images"
              onChange={(e) => { if (e.target.files) addFiles(e.target.files); e.target.value = ""; }} />
          </div>
        </Card>

        <Card title="2. Options">
          <label className="label" htmlFor="batch-name">Batch name (optional)</label>
          <input id="batch-name" className="input" maxLength={80} value={batchName} onChange={(e) => setBatchName(e.target.value)} placeholder="e.g. Block A - Row 3" disabled={running || !!batchId} />
          <label className="mt-3 flex items-start gap-2 text-sm"><input type="checkbox" className="mt-1" checked={saveToHistory} onChange={(e) => setSaveToHistory(e.target.checked)} disabled={running} /><span>Save results to Inspection History</span></label>
          <label className="mt-2 flex items-start gap-2 text-sm"><input type="checkbox" className="mt-1" checked={storeImages} disabled={!saveToHistory || running} onChange={(e) => setStoreImages(e.target.checked)} /><span>Keep the images and heatmaps on this computer (can be deleted in Settings)</span></label>
          {!saveToHistory && <p className="mt-2 text-xs text-amber-800">Results will only be visible on this page and in the CSV export; they will not appear in history, analytics or the planner.</p>}
        </Card>
      </div>

      <Card className="mt-5" title={`3. Queue (${items.length})`}
        actions={
          <div className="flex flex-wrap gap-2">
            {!running ? (
              <button className="btn-primary" onClick={start} disabled={!modelReady || !items.some((i) => ["queued", "failed", "cancelled"].includes(i.state))}><Play className="h-4 w-4" aria-hidden /> {stats.done || stats.failed ? "Run remaining" : "Analyze batch"}</button>
            ) : (
              <button className="btn-danger" onClick={() => { cancelRef.current = true; }}><Square className="h-4 w-4" aria-hidden /> Stop after current image</button>
            )}
            <button className="btn-ghost" onClick={exportCsv} disabled={!items.some((i) => i.state === "done")}><FileDown className="h-4 w-4" aria-hidden /> Export CSV</button>
            <button className="btn-ghost" onClick={() => { setItems([]); setBatchId(null); }} disabled={running || !items.length}><Trash2 className="h-4 w-4" aria-hidden /> Clear list</button>
          </div>
        }>
        {!items.length ? (
          <EmptyState title="No images selected" icon={<UploadCloud className="h-9 w-9" aria-hidden />}>Select or drop images above to build a batch.</EmptyState>
        ) : (
          <>
            <div className="mb-4 grid grid-cols-2 gap-3 md:grid-cols-4">
              <StatTile label="Analysed" value={stats.done} hint={`${stats.pending} waiting`} tone="navy" />
              <StatTile label="Normal" value={stats.normal} tone="green" />
              <StatTile label="Defective" value={stats.defective} tone="teal" />
              <StatTile label="Critical" value={stats.critical} tone="red" hint={stats.critical ? "Needs urgent review" : undefined} />
            </div>
            {(stats.failed > 0 || stats.invalid > 0) && <p className="mb-3 text-sm font-semibold text-red-800">{stats.failed} failed, {stats.invalid} rejected before analysis. Other images were not affected.</p>}
            {stats.done > 0 && batchId && saveToHistory && <p className="mb-3 text-sm"><Link className="font-semibold text-solar-700 underline" to={`/history?batch=${encodeURIComponent(batchId)}`}>Open this batch in Inspection History</Link></p>}

            <div className="overflow-x-auto">
              <table className="w-full min-w-[640px] text-left text-sm">
                <thead className="text-xs uppercase tracking-wide text-navy-600"><tr><th className="py-2 pr-3">File</th><th className="pr-3">Status</th><th className="pr-3">Prediction</th><th className="pr-3">Severity</th><th className="pr-3">Priority</th><th></th></tr></thead>
                <tbody>
                  {ordered.map((i) => {
                    const r = i.result;
                    const hot = r && (r.tier === "critical");
                    return (
                      <tr key={i.key} className={`border-t border-navy-100 align-top ${hot ? "bg-red-50/60" : ""}`}>
                        <td className="max-w-[16rem] break-all py-2.5 pr-3 font-semibold">{i.file.name}</td>
                        <td className="pr-3">
                          {i.state === "queued" && <span className="inline-flex items-center gap-1 text-navy-600"><Clock className="h-4 w-4" aria-hidden />Waiting</span>}
                          {i.state === "running" && <span className="inline-flex items-center gap-1 text-teal2-700"><Loader2 className="h-4 w-4 animate-spin" aria-hidden />Analyzing</span>}
                          {i.state === "done" && <span className="inline-flex items-center gap-1 text-emerald-800"><CheckCircle2 className="h-4 w-4" aria-hidden />Done</span>}
                          {i.state === "cancelled" && <span className="text-navy-600">Stopped</span>}
                          {(i.state === "failed" || i.state === "invalid") && <span className="inline-flex items-center gap-1 text-red-800"><CircleAlert className="h-4 w-4" aria-hidden />{i.state === "invalid" ? "Rejected" : "Failed"}</span>}
                          {i.error && <p className="mt-0.5 max-w-xs text-xs text-red-800">{i.error}</p>}
                        </td>
                        <td className="pr-3">{r ? <>{r.predicted_class}<span className="block text-xs text-navy-600">{pct(r.confidence)}</span></> : "-"}</td>
                        <td className="pr-3">{r ? (r.severity.available ? <>{r.severity.class_name}<span className="block text-xs text-navy-600">{pct(r.severity.confidence)}</span></> : <span className="text-xs text-navy-600">Not available</span>) : "-"}</td>
                        <td className="pr-3">{r ? <TierBadge tier={r.tier} /> : "-"}</td>
                        <td className="text-right">{r?.saved && <Link className="text-xs font-semibold text-solar-700 underline" to={`/history?open=${encodeURIComponent(r.id)}`}>Details</Link>}
                          {!running && (i.state === "queued" || i.state === "invalid" || i.state === "failed") && <button className="ml-2 text-xs font-semibold text-navy-600 underline" onClick={() => setItems((c) => c.filter((x) => x.key !== i.key))}>Remove</button>}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </>
        )}
      </Card>
    </>
  );
}
