import { useState } from "react";
import { Database, Loader2, RefreshCw, Save, Trash2 } from "lucide-react";
import { Card, ConfirmDialog, Notice, PageHeader, StatusPill, useToast } from "../components/ui";
import { useApp } from "../hooks/useApp";
import { useProfile } from "../hooks/useProfile";
import { api, errorMessage } from "../services/api";

export default function SettingsPage() {
  const toast = useToast();
  const { model, config, backendUp, reloadModel, refresh } = useApp();
  const { profile, save } = useProfile();
  const [draft, setDraft] = useState(profile);
  const [reloading, setReloading] = useState(false);
  const [confirm, setConfirm] = useState<null | "images" | "all">(null);
  const [typed, setTyped] = useState("");
  const [busy, setBusy] = useState(false);

  async function doReload() {
    setReloading(true);
    try { await reloadModel(); toast("info", "Model configuration reloaded."); } catch (e) { toast("error", errorMessage(e)); } finally { setReloading(false); }
  }

  async function doDestructive() {
    setBusy(true);
    try {
      if (confirm === "images") { const r = await api.clearImages(); toast("success", `Stored images removed for ${r.images_removed_for} inspection(s). Records were kept.`); }
      if (confirm === "all") { const r = await api.deleteAll(); toast("success", `${r.deleted} inspection(s) deleted.`); }
      setConfirm(null); setTyped(""); void refresh();
    } catch (e) { toast("error", errorMessage(e)); } finally { setBusy(false); }
  }

  return (
    <>
      <PageHeader title="Settings" description="Engineer profile, trained-model status, and control over what is stored on this computer." />
      <div className="grid gap-5 lg:grid-cols-2">
        <Card title="Engineer profile" subtitle="Optional notes about your site. Stored only in this browser.">
          <div className="space-y-3">
            <div><label className="label" htmlFor="s-name">Name</label><input id="s-name" className="input" maxLength={60} value={draft.name} onChange={(e) => setDraft({ ...draft, name: e.target.value })} /></div>
            <div><label className="label" htmlFor="s-role">Role</label><input id="s-role" className="input" maxLength={60} value={draft.role} onChange={(e) => setDraft({ ...draft, role: e.target.value })} /></div>
            <div><label className="label" htmlFor="s-site">Site / solar farm</label><input id="s-site" className="input" maxLength={60} value={draft.site} onChange={(e) => setDraft({ ...draft, site: e.target.value })} /></div>
            <button className="btn-primary" onClick={() => { save({ ...draft, name: draft.name.trim() || "Solar Engineer" }); toast("success", "Profile saved."); }}><Save className="h-4 w-4" aria-hidden /> Save profile</button>
          </div>
        </Card>

        <Card title="Connection and model status" actions={<button className="btn-ghost !py-1.5" onClick={doReload} disabled={reloading || backendUp === false}>{reloading ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : <RefreshCw className="h-4 w-4" aria-hidden />} Reload model</button>}>
          <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-2 text-sm">
            <dt className="text-navy-600">Backend API</dt><dd><StatusPill tone={backendUp ? "good" : "warn"}>{backendUp === null ? "Checking" : backendUp ? "Connected" : "Offline"}</StatusPill></dd>
            <dt className="text-navy-600">Model</dt><dd><StatusPill tone={model?.ready ? "good" : "warn"}>{model?.ready ? "Loaded" : model?.state?.replace(/_/g, " ") ?? "unknown"}</StatusPill></dd>
            {model?.model_name && (<><dt className="text-navy-600">Name</dt><dd className="font-semibold">{model.model_name}</dd></>)}
            {model?.architecture && (<><dt className="text-navy-600">Architecture</dt><dd>{model.architecture}{model.multitask ? " (multi-task)" : ""}</dd></>)}
            {model?.ready && (<><dt className="text-navy-600">Device</dt><dd>{model.device} &middot; PyTorch {model.torch_version}</dd></>)}
            <dt className="text-navy-600">Defect head</dt><dd>{model?.tasks.defect.supported ? `${model.tasks.defect.classes.map((c) => c.name).join(", ")}` : "Not configured"}</dd>
            <dt className="text-navy-600">Severity head</dt><dd>{model?.tasks.severity.supported ? `${model.tasks.severity.classes.map((c) => `${c.name} (${c.tier})`).join(", ")}` : "Not configured"}</dd>
            <dt className="text-navy-600">Grad-CAM</dt><dd>{model?.gradcam.available ? `${model.gradcam.method} on ${model.gradcam.target_layer}` : (model?.gradcam.reason ?? "Unavailable")}</dd>
          </dl>
          {model && !model.ready && <div className="mt-4"><Notice tone="warn" title="Why the model is not ready">{model.message}</Notice></div>}
          {model && (
            <details className="mt-4 text-xs text-navy-600"><summary className="cursor-pointer font-semibold">File locations</summary>
              <p className="mt-1 break-all">Config: <code>{model.config_path}</code></p>
              <p className="break-all">Checkpoint: <code>{model.checkpoint_path ?? "not resolved"}</code></p></details>)}
        </Card>

        <Card className="lg:col-span-2" title="Data storage and privacy" subtitle="Saved inspections stay on the computer running the backend. Nothing is uploaded to any online service.">
          <div className="grid gap-4 md:grid-cols-2">
            <div className="space-y-2 text-sm">
              <p className="flex items-start gap-2"><Database className="mt-0.5 h-4 w-4 shrink-0 text-navy-400" aria-hidden /><span>Records database: <code className="break-all text-xs">{config?.storage.database ?? "-"}</code></span></p>
              <p className="pl-6">Stored images: <code className="break-all text-xs">{config?.storage.images ?? "-"}</code></p>
              <p className="pl-6 text-navy-600">Analysed images are kept in memory only until you save them (or restart the backend). When you save, you choose whether the image and heatmap files are kept.</p>
            </div>
            <div className="space-y-3">
              <button className="btn-danger w-full" onClick={() => setConfirm("images")}><Trash2 className="h-4 w-4" aria-hidden /> Delete all stored images (keep records)</button>
              <button className="btn-danger w-full" onClick={() => { setTyped(""); setConfirm("all"); }}><Trash2 className="h-4 w-4" aria-hidden /> Delete ALL inspection records and images</button>
            </div>
          </div>
        </Card>

        <Card className="lg:col-span-2" title="About">
          <p className="text-sm font-bold">{config?.app_name ?? "SolarGuard AI"} - {config?.subtitle ?? "Intelligent Solar Cell Inspection & Maintenance"}</p>
          <p className="mt-1 text-sm text-navy-600">{config?.project_title}</p>
          <p className="mt-3 text-sm text-navy-800">Predictions are AI-assisted assessments and must be verified by a qualified engineer. Grad-CAM shows where the model looked; it is not proof of a physical defect. Severity classes are dataset-derived unless your model documentation states otherwise.</p>
        </Card>
      </div>

      <ConfirmDialog open={confirm === "images"} busy={busy} title="Delete all stored images?" confirmLabel="Delete images" onCancel={() => setConfirm(null)} onConfirm={doDestructive}
        message="Image, heatmap and overlay files will be removed from this computer. Inspection records, notes and statuses are kept, but PDF reports will no longer include pictures." />
      <ConfirmDialog open={confirm === "all"} busy={busy || typed !== "DELETE"} title="Delete everything?" confirmLabel="Delete everything" onCancel={() => setConfirm(null)} onConfirm={doDestructive}
        message={<><p>This permanently deletes every saved inspection, note, maintenance record and stored image. It cannot be undone.</p>
          <label className="label mt-3" htmlFor="s-typed">Type DELETE to confirm</label><input id="s-typed" className="input" value={typed} onChange={(e) => setTyped(e.target.value)} autoComplete="off" /></>} />
    </>
  );
}
