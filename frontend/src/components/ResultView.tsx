import { useState, type ReactNode } from "react";
import { AlertTriangle, ImageOff, Info, ShieldCheck } from "lucide-react";
import type { HeadResult, Inspection } from "../types";
import { fmtDate, fmtDateTime, MAINTENANCE_LABEL, pct, TIER_STYLE } from "../lib/format";
import { api } from "../services/api";
import { Card, Notice, ProgressBar, StatusPill, TierBadge } from "./ui";

function HeadCard({ title, head, unavailable }: { title: string; head: HeadResult; unavailable: string }) {
  if (!head.available) {
    return (
      <div className="rounded-xl border border-dashed border-navy-200 bg-navy-50/50 p-4">
        <p className="text-xs font-semibold uppercase tracking-wide text-navy-600">{title}</p>
        <p className="mt-2 flex items-start gap-2 text-sm font-semibold text-navy-800"><Info className="mt-0.5 h-4 w-4 shrink-0 text-navy-400" aria-hidden />{head.message ?? unavailable}</p>
      </div>
    );
  }
  const probs = [...(head.probabilities ?? [])].sort((a, b) => b.probability - a.probability);
  return (
    <div className="rounded-xl border border-navy-100 p-4">
      <p className="text-xs font-semibold uppercase tracking-wide text-navy-600">{title}</p>
      <p className="mt-1 text-xl font-extrabold text-navy-900">{head.class_name}</p>
      <p className="text-sm text-navy-600">
        {head.source === "defect_class_rule" ? "Source defect model confidence: " : "Model probability: "}
        <span className="font-bold text-navy-900">{pct(head.confidence)}</span>
        {head.dataset_label && <> &middot; dataset label {head.dataset_label}</>}
      </p>
      {probs.length > 0 && (
        <ul className="mt-3 space-y-1.5" aria-label={`${title} class probabilities`}>
          {probs.map((p) => (
            <li key={p.name} className="grid grid-cols-[minmax(0,7rem)_1fr_3.5rem] items-center gap-2 text-xs">
              <span className="truncate font-semibold text-navy-800" title={p.name}>{p.name}</span>
              <ProgressBar value={p.probability} />
              <span className="text-right tabular-nums text-navy-600">{pct(p.probability)}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function ImagePanel({ label, src, missing }: { label: string; src: string | null | undefined; missing?: string }) {
  const [failed, setFailed] = useState(false);
  const url = src ? (src.startsWith("data:") ? src : api.url(src)) : null;
  return (
    <figure className="min-w-0">
      <div className="grid aspect-square place-items-center overflow-hidden rounded-xl border border-navy-100 bg-navy-950">
        {url && !failed ? (
          <img src={url} alt={label} className="h-full w-full object-contain" onError={() => setFailed(true)} />
        ) : (
          <div className="p-4 text-center text-xs text-navy-200"><ImageOff className="mx-auto mb-2 h-6 w-6" aria-hidden />{missing ?? "Not available"}</div>
        )}
      </div>
      <figcaption className="mt-1.5 text-center text-xs font-semibold text-navy-600">{label}</figcaption>
    </figure>
  );
}

export default function ResultView({ r, actions }: { r: Inspection; actions?: ReactNode }) {
  const ts = TIER_STYLE[r.tier] ?? TIER_STYLE.unrated;
  const imgs = r.images;
  const noImages = r.images_stored === false;
  return (
    <div className="space-y-5">
      {/* A. Summary */}
      <Card>
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="min-w-0">
            <p className="text-xs font-semibold uppercase tracking-wide text-navy-600">Inspection summary</p>
            <h2 className="mt-1 break-all text-xl font-extrabold">{r.filename}</h2>
            <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-sm">
              <dt className="text-navy-600">Inspection ID</dt><dd className="font-mono text-xs font-semibold leading-5">{r.id}</dd>
              <dt className="text-navy-600">Date &amp; time</dt><dd>{fmtDateTime(r.created_at)}</dd>
              <dt className="text-navy-600">Status</dt>
              <dd className="flex flex-wrap gap-1.5"><StatusPill tone="good">Analysis completed</StatusPill><StatusPill tone={r.saved ? "info" : "warn"}>{r.saved ? "Saved to history" : "Not saved yet"}</StatusPill></dd>
              {r.batch_name && (<><dt className="text-navy-600">Batch</dt><dd>{r.batch_name}</dd></>)}
              <dt className="text-navy-600">Model</dt><dd>{r.model_name ?? "n/a"}</dd>
            </dl>
          </div>
          <div className="text-right"><TierBadge tier={r.tier} size="lg" /><p className="mt-1.5 text-xs text-navy-600">{ts.short}</p></div>
        </div>
      </Card>

      {r.warnings.length > 0 && (
        <Notice tone="warn" title="Review advised">{r.warnings.map((w) => <p key={w}>{w}</p>)}</Notice>
      )}

      {/* B. Prediction */}
      <Card title="AI prediction" subtitle="Probabilities are the model's softmax outputs, not calibrated likelihoods of a real fault.">
        <div className="grid gap-4 md:grid-cols-2">
          <HeadCard title="Defect classification" head={r.defect} unavailable="Defect classification unavailable" />
          <HeadCard title="Severity estimation" head={r.severity} unavailable="Severity prediction unavailable — model not configured" />
        </div>
        <p className="mt-4 text-sm text-navy-800">{r.explanation}</p>
        {r.severity.available && r.severity.dataset_label && (
          <p className="mt-2 text-xs text-navy-600">Severity classes are derived from dataset annotation labels (e.g. ELPV defect probability). They are a dataset-based baseline, not a physically validated engineering severity measurement.</p>
        )}
      </Card>

      {/* C. Explainability */}
      <Card title="Explainability (Grad-CAM)" subtitle={r.gradcam.available ? (r.gradcam.description ?? undefined) : undefined}>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
          <ImagePanel label="Original image" src={imgs?.original} missing={noImages ? "Images were not stored for this inspection" : undefined} />
          <ImagePanel label="Grad-CAM heatmap" src={imgs?.heatmap} missing={r.gradcam.available ? "Image not stored" : (r.gradcam.reason ?? "Grad-CAM unavailable")} />
          <ImagePanel label="Overlay" src={imgs?.overlay} missing={r.gradcam.available ? "Image not stored" : (r.gradcam.reason ?? "Grad-CAM unavailable")} />
        </div>
        {!r.gradcam.available && (
          <p className="mt-3 flex items-start gap-2 text-sm text-navy-800"><Info className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />No heatmap is shown because none was generated: {r.gradcam.reason ?? "Grad-CAM is not available for this model."}</p>
        )}
        <p className="mt-3 text-xs text-navy-600">Warmer colours mark regions that influenced the model most. This highlights model attention - it is not proof of a physical defect at that spot.</p>
      </Card>

      {/* D. Maintenance */}
      <Card title="Maintenance recommendation">
        <div className="grid gap-4 md:grid-cols-[1fr_auto]">
          <div>
            <p className="flex items-center gap-2 text-sm"><span className="text-navy-600">Priority level:</span><span className="font-bold">{r.priority}</span><TierBadge tier={r.tier} /></p>
            <p className="mt-2 flex items-start gap-2 text-sm"><ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-solar-700" aria-hidden /><span><span className="font-bold">Recommended next action: </span>{r.recommendation}</span></p>
          </div>
          <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-sm md:text-right">
            <dt className="text-navy-600">Engineer verification</dt><dd className="font-semibold">{r.review_status === "reviewed" ? "Reviewed" : "Awaiting engineer review"}</dd>
            <dt className="text-navy-600">Maintenance status</dt><dd className="font-semibold">{MAINTENANCE_LABEL[r.maintenance_status]}</dd>
            {r.planned_date && (<><dt className="text-navy-600">Planned inspection</dt><dd className="font-semibold">{fmtDate(r.planned_date)}</dd></>)}
          </dl>
        </div>
        <p className="mt-4 flex items-start gap-2 rounded-lg bg-amber-50 p-3 text-xs text-amber-900"><AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />{r.disclaimer}</p>
      </Card>

      {actions && <Card title="Available actions">{actions}</Card>}
    </div>
  );
}
