import { useCallback, useEffect, useRef, useState, type DragEvent } from "react";
import { Link } from "react-router-dom";
import { CheckCircle2, FileDown, History, Loader2, RefreshCw, Save, ScanSearch, Trash2, UploadCloud } from "lucide-react";
import ModelBanner from "../components/ModelBanner";
import ResultView from "../components/ResultView";
import { Card, ErrorBanner, PageHeader, useToast } from "../components/ui";
import { useApp } from "../hooks/useApp";
import { api, ApiError, errorMessage } from "../services/api";
import { downloadUrl } from "../lib/format";
import type { Inspection } from "../types";

const ALLOWED = ["image/jpeg", "image/png"];
const ALLOWED_EXT = /\.(jpe?g|png)$/i;

export function validateFile(file: File, maxMb: number): string | null {
  if (!ALLOWED_EXT.test(file.name) || (file.type && !ALLOWED.includes(file.type))) return `"${file.name}" is not supported. Please choose a JPG, JPEG or PNG image.`;
  if (file.size === 0) return `"${file.name}" is empty.`;
  if (file.size > maxMb * 1024 * 1024) return `"${file.name}" is ${(file.size / 1048576).toFixed(1)} MB; the limit is ${maxMb} MB.`;
  return null;
}

const STEPS = ["Upload image", "Preview", "Analyze", "View prediction", "Review heatmap", "Decide action"];

export default function InspectPage() {
  const { config, model, backendUp } = useApp();
  const toast = useToast();
  const maxMb = config?.max_upload_mb ?? 10;
  const inputRef = useRef<HTMLInputElement>(null);

  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [apiError, setApiError] = useState<ApiError | null>(null);
  const [result, setResult] = useState<Inspection | null>(null);
  const [storeImages, setStoreImages] = useState(true);
  const [notes, setNotes] = useState("");
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    if (!file) { setPreviewUrl(null); return; }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  useEffect(() => {
    if (!busy) { setElapsed(0); return; }
    const t = setInterval(() => setElapsed((e) => e + 1), 1000);
    return () => clearInterval(t);
  }, [busy]);

  const choose = useCallback((f: File | undefined | null) => {
    if (!f) return;
    const problem = validateFile(f, maxMb);
    setResult(null); setApiError(null);
    if (problem) { setFileError(problem); setFile(null); return; }
    setFileError(null); setFile(f);
  }, [maxMb]);

  function onDrop(e: DragEvent) {
    e.preventDefault(); setDragging(false);
    const dropped = e.dataTransfer?.files;
    if (!dropped || dropped.length === 0) return;
    if (dropped.length > 1) toast("info", "Only the first image was used. Use Batch Inspection for several images.");
    choose(dropped[0]);
  }

  function reset() {
    setFile(null); setResult(null); setApiError(null); setFileError(null); setNotes("");
    if (inputRef.current) inputRef.current.value = "";
  }

  async function analyze() {
    if (!file) return;
    setBusy(true); setApiError(null); setResult(null);
    try {
      const r = await api.predict(file);
      setResult(r);
    } catch (e) {
      setApiError(e instanceof ApiError ? e : new ApiError(errorMessage(e)));
    } finally {
      setBusy(false);
    }
  }

  async function save() {
    if (!result) return;
    setSaving(true);
    try {
      const saved = await api.saveInspection(result.id, { store_images: storeImages, notes: notes.trim() || undefined });
      // keep inline images when the files were not stored, so the page still shows them
      setResult({ ...saved, images: storeImages ? saved.images : result.images });
      toast("success", "Inspection saved to history.");
    } catch (e) {
      toast("error", errorMessage(e));
    } finally {
      setSaving(false);
    }
  }

  const modelReady = !!model?.ready && backendUp !== false;
  const stage = result ? (result.saved ? 5 : 3) : busy ? 2 : file ? 1 : 0;

  return (
    <>
      <PageHeader title="Inspect Solar Cell" description="Upload one solar cell image (for example an electroluminescence image), analyse it with the trained model, review the Grad-CAM heatmap and decide on maintenance." />

      <ol className="mb-5 grid grid-cols-2 gap-2 text-xs sm:grid-cols-3 lg:grid-cols-6" aria-label="Inspection workflow">
        {STEPS.map((s, i) => (
          <li key={s} aria-current={i === stage ? "step" : undefined}
            className={`flex items-center gap-2 rounded-lg border px-2.5 py-2 font-semibold ${i < stage ? "border-solar-200 bg-solar-50 text-solar-800" : i === stage ? "border-navy-900 bg-navy-900 text-white" : "border-navy-100 bg-white text-navy-600"}`}>
            <span className={`grid h-5 w-5 shrink-0 place-items-center rounded-full text-[11px] ${i < stage ? "bg-solar-700 text-white" : i === stage ? "bg-white text-navy-900" : "bg-navy-100"}`}>{i < stage ? <CheckCircle2 className="h-3.5 w-3.5" aria-hidden /> : i + 1}</span>
            {s}
          </li>
        ))}
      </ol>

      <div className="mb-5"><ModelBanner /></div>

      <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <Card title="1. Upload and preview" subtitle={`JPG, JPEG or PNG, up to ${maxMb} MB. Grayscale EL images are fine.`}>
          {!file ? (
            <div
              onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
              onDragLeave={() => setDragging(false)}
              onDrop={onDrop}
              className={`flex min-h-[260px] flex-col items-center justify-center rounded-2xl border-2 border-dashed p-6 text-center transition ${dragging ? "border-teal2-500 bg-teal2-50" : "border-navy-200 bg-navy-50/50"}`}>
              <UploadCloud className="h-10 w-10 text-navy-400" aria-hidden />
              <p className="mt-3 font-bold">Drag and drop an image here</p>
              <p className="text-sm text-navy-600">or</p>
              <button className="btn-navy mt-2" onClick={() => inputRef.current?.click()}>Choose image</button>
              <p className="mt-4 max-w-xs text-xs text-navy-600">Tip: use a sharp, evenly lit image of a single cell. The model resizes images itself, so you do not need to edit them first.</p>
            </div>
          ) : (
            <div>
              <div className="grid place-items-center overflow-hidden rounded-2xl border border-navy-100 bg-navy-950">
                {previewUrl && <img src={previewUrl} alt={`Preview of ${file.name}`} className="max-h-[360px] w-full object-contain" />}
              </div>
              <p className="mt-2 break-all text-sm font-semibold">{file.name} <span className="font-normal text-navy-600">({(file.size / 1024).toFixed(0)} KB)</span></p>
              <div className="mt-3 flex flex-wrap gap-2">
                <button className="btn-ghost" onClick={() => inputRef.current?.click()} disabled={busy}><RefreshCw className="h-4 w-4" aria-hidden /> Replace image</button>
                <button className="btn-danger" onClick={reset} disabled={busy}><Trash2 className="h-4 w-4" aria-hidden /> Remove</button>
              </div>
            </div>
          )}
          <input ref={inputRef} type="file" accept=".jpg,.jpeg,.png,image/jpeg,image/png" className="sr-only" aria-label="Choose a solar cell image"
            onChange={(e) => { choose(e.target.files?.[0]); e.target.value = ""; }} />
          {fileError && <div className="mt-3"><ErrorBanner title="Image not accepted" message={fileError} /></div>}
        </Card>

        <Card title="2. Analyze" subtitle="Runs the trained model on the backend and generates a Grad-CAM explanation.">
          <button className="btn-primary w-full !py-3.5 text-base" onClick={analyze} disabled={!file || busy || !modelReady}>
            {busy ? <Loader2 className="h-5 w-5 animate-spin" aria-hidden /> : <ScanSearch className="h-5 w-5" aria-hidden />}
            {busy ? "Analyzing..." : "Analyze Solar Cell"}
          </button>
          {!file && <p className="mt-2 text-xs text-navy-600">Choose an image first.</p>}
          {file && !modelReady && <p className="mt-2 text-xs font-semibold text-amber-800">Analysis is disabled until the backend is reachable and the trained model is loaded.</p>}
          {busy && (
            <div className="mt-4" role="status" aria-live="polite">
              <div className="h-2 overflow-hidden rounded-full bg-navy-100"><div className="h-full w-1/3 animate-pulse rounded-full bg-solar-600" /></div>
              <p className="mt-2 text-sm text-navy-600">Validating image, running the model and building the heatmap... {elapsed}s</p>
            </div>
          )}
          {apiError && (
            <div className="mt-4"><ErrorBanner title={apiError.code === "model_not_ready" ? "Model not ready" : "Analysis failed"} message={apiError.message} onRetry={file ? analyze : undefined} /></div>
          )}
          {!result && !busy && !apiError && (
            <div className="mt-5 rounded-xl bg-navy-50 p-4 text-sm text-navy-800">
              <p className="font-bold">What you will get</p>
              <ul className="mt-1.5 list-disc space-y-1 pl-5 text-navy-600">
                <li>Predicted defect class and model probability</li>
                <li>Severity estimate, only if the loaded model supports it</li>
                <li>Grad-CAM heatmap and overlay</li>
                <li>A suggested maintenance action for engineer review</li>
              </ul>
              <p className="mt-2 text-xs text-navy-600">Nothing is stored until you choose to save the result.</p>
            </div>
          )}
        </Card>
      </div>

      {result && (
        <div className="mt-6">
          <h2 className="mb-3 text-lg font-extrabold">3. Results</h2>
          <ResultView r={result} actions={
            <div className="space-y-4">
              {!result.saved && (
                <div className="rounded-xl border border-navy-100 bg-navy-50/50 p-4">
                  <label className="label" htmlFor="save-notes">Notes (optional)</label>
                  <textarea id="save-notes" className="input min-h-[70px]" maxLength={5000} value={notes} onChange={(e) => setNotes(e.target.value)} placeholder="e.g. string 4, row 12, module 7" />
                  <label className="mt-3 flex items-start gap-2 text-sm">
                    <input type="checkbox" className="mt-1" checked={storeImages} onChange={(e) => setStoreImages(e.target.checked)} />
                    <span>Also keep the image and heatmap on this computer (in the backend <code>data/images</code> folder). Untick to save only the prediction record. You can delete saved images any time in Settings.</span>
                  </label>
                </div>
              )}
              <div className="flex flex-wrap gap-2">
                {!result.saved && <button className="btn-primary" onClick={save} disabled={saving}>{saving ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : <Save className="h-4 w-4" aria-hidden />} Save inspection</button>}
                <button className="btn-ghost" disabled={!result.saved} title={result.saved ? undefined : "Save the inspection first"} onClick={() => downloadUrl(api.reportPdfUrl(result.id))}><FileDown className="h-4 w-4" aria-hidden /> Download report (PDF)</button>
                <button className="btn-ghost" onClick={reset}><RefreshCw className="h-4 w-4" aria-hidden /> Analyze another image</button>
                <Link className="btn-ghost" to={result.saved ? `/history?open=${encodeURIComponent(result.id)}` : "/history"}><History className="h-4 w-4" aria-hidden /> View inspection history</Link>
              </div>
              {!result.saved && <p className="text-xs text-navy-600">The PDF report is created from saved data, so save the inspection first.</p>}
            </div>
          } />
        </div>
      )}
    </>
  );
}
