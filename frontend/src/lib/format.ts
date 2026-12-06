import type { MaintenanceStatus, Tier } from "../types";

export const pct = (v: number | null | undefined, digits = 1) =>
  v === null || v === undefined ? "n/a" : `${(v * 100).toFixed(digits)}%`;

export function fmtDateTime(iso: string | null | undefined): string {
  if (!iso) return "-";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

export function fmtDate(iso: string | null | undefined): string {
  if (!iso) return "-";
  const d = new Date(iso.length === 10 ? `${iso}T00:00:00` : iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleDateString(undefined, { dateStyle: "medium" });
}

export const MAINTENANCE_LABEL: Record<MaintenanceStatus, string> = {
  not_required: "No action indicated",
  pending: "Pending",
  under_maintenance: "Under maintenance",
  resolved: "Resolved",
};

export const TIER_ORDER: Tier[] = ["critical", "moderate", "mild", "unrated", "normal"];

/** Colour + text + icon name: meaning is never carried by colour alone. */
export const TIER_STYLE: Record<Tier, { label: string; short: string; chip: string; bar: string; hex: string }> = {
  critical: { label: "Critical", short: "Urgent inspection recommended", chip: "bg-red-50 text-red-800 border-red-200", bar: "bg-red-600", hex: "#b42318" },
  moderate: { label: "Moderate", short: "Inspection recommended", chip: "bg-orange-50 text-orange-800 border-orange-200", bar: "bg-orange-500", hex: "#c2570c" },
  mild: { label: "Mild", short: "Low priority - monitor", chip: "bg-amber-50 text-amber-800 border-amber-200", bar: "bg-amber-500", hex: "#a16207" },
  unrated: { label: "Defective (severity n/a)", short: "Defect flagged; severity not estimated", chip: "bg-slate-100 text-slate-800 border-slate-300", bar: "bg-slate-500", hex: "#475467" },
  normal: { label: "Normal", short: "No defect indicated", chip: "bg-emerald-50 text-emerald-800 border-emerald-200", bar: "bg-emerald-600", hex: "#1f6f4a" },
};

export function downloadUrl(url: string) {
  const a = document.createElement("a");
  a.href = url;
  a.rel = "noopener";
  document.body.appendChild(a);
  a.click();
  a.remove();
}

export function csvEscape(v: unknown): string {
  let s = v === null || v === undefined ? "" : String(v);
  if (/^[=+\-@\t\r]/.test(s)) s = `'${s}`;
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

export function downloadText(filename: string, text: string, mime = "text/csv;charset=utf-8") {
  const blob = new Blob(["﻿", text], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}
