import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { AlertTriangle, CheckCircle2, CircleAlert, Info, Loader2, ShieldAlert, X, CircleCheck, Eye, OctagonAlert } from "lucide-react";
import type { Tier } from "../types";
import { TIER_STYLE } from "../lib/format";

/* ------------------------------------------------------------------ layout bits */
export function PageHeader({ title, description, actions }: { title: string; description?: string; actions?: ReactNode }) {
  return (
    <div className="mb-6 flex flex-wrap items-start justify-between gap-3">
      <div className="min-w-0">
        <h1 className="text-2xl font-extrabold text-navy-900">{title}</h1>
        {description && <p className="mt-1 max-w-3xl text-sm text-navy-600">{description}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  );
}

export function Card({ title, subtitle, actions, children, className = "" }: {
  title?: string; subtitle?: string; actions?: ReactNode; children: ReactNode; className?: string;
}) {
  return (
    <section className={`card p-5 ${className}`}>
      {(title || actions) && (
        <header className="mb-4 flex flex-wrap items-start justify-between gap-2">
          <div>
            {title && <h2 className="text-base font-bold text-navy-900">{title}</h2>}
            {subtitle && <p className="mt-0.5 text-xs text-navy-600">{subtitle}</p>}
          </div>
          {actions}
        </header>
      )}
      {children}
    </section>
  );
}

export function Spinner({ label }: { label?: string }) {
  return (
    <span role="status" className="inline-flex items-center gap-2 text-sm text-navy-600">
      <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> {label ?? "Loading..."}
    </span>
  );
}

export function LoadingBlock({ label = "Loading..." }: { label?: string }) {
  return <div className="flex min-h-[160px] items-center justify-center"><Spinner label={label} /></div>;
}

export function EmptyState({ icon, title, children, action }: { icon?: ReactNode; title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center rounded-2xl border border-dashed border-navy-200 bg-navy-50/40 px-6 py-12 text-center">
      {icon && <div className="mb-3 text-navy-400">{icon}</div>}
      <h3 className="text-base font-bold text-navy-900">{title}</h3>
      {children && <div className="mt-1 max-w-md text-sm text-navy-600">{children}</div>}
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function ErrorBanner({ message, onRetry, title = "Something went wrong" }: { message: string; onRetry?: () => void; title?: string }) {
  return (
    <div role="alert" className="flex items-start gap-3 rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-900">
      <CircleAlert className="mt-0.5 h-5 w-5 shrink-0" aria-hidden />
      <div className="min-w-0 flex-1">
        <p className="font-bold">{title}</p>
        <p className="mt-0.5 break-words">{message}</p>
      </div>
      {onRetry && <button className="btn-ghost !py-1.5" onClick={onRetry}>Retry</button>}
    </div>
  );
}

export function Notice({ tone = "info", title, children }: { tone?: "info" | "warn" | "ok"; title?: string; children: ReactNode }) {
  const styles = {
    info: "border-teal2-100 bg-teal2-50 text-teal2-700",
    warn: "border-amber-200 bg-amber-50 text-amber-900",
    ok: "border-emerald-200 bg-emerald-50 text-emerald-900",
  }[tone];
  const Icon = tone === "warn" ? AlertTriangle : tone === "ok" ? CheckCircle2 : Info;
  return (
    <div className={`flex items-start gap-3 rounded-xl border p-3.5 text-sm ${styles}`}>
      <Icon className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
      <div className="min-w-0">{title && <p className="font-bold">{title}</p>}<div>{children}</div></div>
    </div>
  );
}

/* ------------------------------------------------------------------ badges */
const TIER_ICON: Record<Tier, ReactNode> = {
  critical: <OctagonAlert className="h-3.5 w-3.5" aria-hidden />,
  moderate: <AlertTriangle className="h-3.5 w-3.5" aria-hidden />,
  mild: <Eye className="h-3.5 w-3.5" aria-hidden />,
  unrated: <ShieldAlert className="h-3.5 w-3.5" aria-hidden />,
  normal: <CircleCheck className="h-3.5 w-3.5" aria-hidden />,
};

export function TierBadge({ tier, size = "sm" }: { tier: Tier; size?: "sm" | "lg" }) {
  const s = TIER_STYLE[tier] ?? TIER_STYLE.unrated;
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border font-semibold ${s.chip} ${size === "lg" ? "px-3.5 py-1.5 text-sm" : "px-2.5 py-0.5 text-xs"}`}>
      {TIER_ICON[tier] ?? TIER_ICON.unrated}
      {s.label}
    </span>
  );
}

export function StatusPill({ children, tone = "neutral" }: { children: ReactNode; tone?: "neutral" | "good" | "warn" | "info" }) {
  const cls = {
    neutral: "bg-navy-50 text-navy-800 border-navy-100",
    good: "bg-emerald-50 text-emerald-800 border-emerald-200",
    warn: "bg-amber-50 text-amber-800 border-amber-200",
    info: "bg-teal2-50 text-teal2-700 border-teal2-100",
  }[tone];
  return <span className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-semibold ${cls}`}>{children}</span>;
}

export function ProgressBar({ value, tier }: { value: number; tier?: Tier }) {
  const pctVal = Math.max(0, Math.min(1, value)) * 100;
  return (
    <div className="h-2 w-full overflow-hidden rounded-full bg-navy-100" role="presentation">
      <div className={`h-full rounded-full ${tier ? TIER_STYLE[tier].bar : "bg-solar-600"}`} style={{ width: `${pctVal}%` }} />
    </div>
  );
}

export function StatTile({ label, value, hint, icon, tone = "navy" }: { label: string; value: ReactNode; hint?: string; icon?: ReactNode; tone?: "navy" | "green" | "red" | "teal" }) {
  const tones = { navy: "bg-navy-50 text-navy-800", green: "bg-solar-50 text-solar-700", red: "bg-red-50 text-red-700", teal: "bg-teal2-50 text-teal2-700" }[tone];
  return (
    <div className="card flex items-start gap-3 p-4">
      {icon && <div className={`rounded-xl p-2.5 ${tones}`}>{icon}</div>}
      <div className="min-w-0">
        <p className="text-xs font-semibold uppercase tracking-wide text-navy-600">{label}</p>
        <p className="mt-0.5 text-2xl font-extrabold tabular-nums text-navy-900">{value}</p>
        {hint && <p className="text-xs text-navy-600">{hint}</p>}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ confirm dialog */
export function ConfirmDialog({ open, title, message, confirmLabel = "Delete", busy, onConfirm, onCancel }: {
  open: boolean; title: string; message: ReactNode; confirmLabel?: string; busy?: boolean; onConfirm: () => void; onCancel: () => void;
}) {
  const ref = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!open) return;
    ref.current?.focus();
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onCancel();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onCancel]);
  if (!open) return null;
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-navy-950/50 p-4" onClick={onCancel}>
      <div role="alertdialog" aria-modal="true" aria-labelledby="confirm-title" className="card w-full max-w-md p-6" onClick={(e) => e.stopPropagation()}>
        <h2 id="confirm-title" className="text-lg font-extrabold">{title}</h2>
        <div className="mt-2 text-sm text-navy-600">{message}</div>
        <div className="mt-5 flex justify-end gap-2">
          <button ref={ref} className="btn-ghost" onClick={onCancel} disabled={busy}>Cancel</button>
          <button className="btn bg-red-700 text-white hover:bg-red-800" onClick={onConfirm} disabled={busy}>
            {busy && <Loader2 className="h-4 w-4 animate-spin" aria-hidden />} {confirmLabel}
          </button>
        </div>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ toasts */
type ToastKind = "success" | "error" | "info";
interface ToastItem { id: number; kind: ToastKind; text: string }
const ToastCtx = createContext<(kind: ToastKind, text: string) => void>(() => undefined);
export const useToast = () => useContext(ToastCtx);

export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<ToastItem[]>([]);
  const idRef = useRef(0);
  const push = useCallback((kind: ToastKind, text: string) => {
    const id = ++idRef.current;
    setItems((s) => [...s, { id, kind, text }]);
    setTimeout(() => setItems((s) => s.filter((t) => t.id !== id)), kind === "error" ? 7000 : 4000);
  }, []);
  return (
    <ToastCtx.Provider value={push}>
      {children}
      <div className="pointer-events-none fixed bottom-4 right-4 z-[60] flex w-[min(24rem,calc(100vw-2rem))] flex-col gap-2" aria-live="polite">
        {items.map((t) => (
          <div key={t.id} role={t.kind === "error" ? "alert" : "status"}
            className={`pointer-events-auto flex items-start gap-2 rounded-xl border px-4 py-3 text-sm shadow-lg ${
              t.kind === "error" ? "border-red-200 bg-red-50 text-red-900" : t.kind === "success" ? "border-emerald-200 bg-emerald-50 text-emerald-900" : "border-navy-100 bg-white text-navy-900"}`}>
            {t.kind === "error" ? <CircleAlert className="mt-0.5 h-4 w-4 shrink-0" aria-hidden /> : <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />}
            <span className="min-w-0 flex-1 break-words">{t.text}</span>
            <button aria-label="Dismiss" onClick={() => setItems((s) => s.filter((x) => x.id !== t.id))}><X className="h-4 w-4" /></button>
          </div>
        ))}
      </div>
    </ToastCtx.Provider>
  );
}

/* ------------------------------------------------------------------ decorative solar-cell art (original SVG) */
export function SolarArt({ className = "" }: { className?: string }) {
  const cells = Array.from({ length: 24 }, (_, i) => i);
  return (
    <svg viewBox="0 0 240 160" className={className} role="img" aria-label="Illustration of a photovoltaic panel">
      <defs>
        <linearGradient id="pv" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#1d3b63" /><stop offset="1" stopColor="#0f2a47" />
        </linearGradient>
      </defs>
      <rect x="6" y="6" width="228" height="148" rx="10" fill="#c3cedd" />
      <rect x="12" y="12" width="216" height="136" rx="6" fill="url(#pv)" />
      {cells.map((i) => {
        const c = i % 6, r = Math.floor(i / 6);
        return (
          <g key={i} transform={`translate(${18 + c * 34.5}, ${18 + r * 32})`}>
            <rect width="31" height="29" rx="2" fill="#244a78" stroke="#4a78ad" strokeWidth=".6" />
            <path d="M0 10H31M0 19H31" stroke="#6f9bd0" strokeWidth=".5" opacity=".7" />
            <path d="M10 0V29M21 0V29" stroke="#8fb4de" strokeWidth=".35" opacity=".5" />
          </g>
        );
      })}
      <path d="M12 12 L228 148" stroke="#fff" strokeOpacity=".06" strokeWidth="40" />
    </svg>
  );
}
