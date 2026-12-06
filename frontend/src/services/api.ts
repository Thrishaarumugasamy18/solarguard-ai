import type { Analytics, AppConfig, AttendanceList, AuthState, Health, Inspection, InspectionList, ManagedUser, ModelStatus, Role, User } from "../types";

export class ApiError extends Error {
  code: string;
  status: number;
  constructor(message: string, code = "error", status = 0) {
    super(message);
    this.code = code;
    this.status = status;
  }
}

const BASE = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, "") ?? "";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${BASE}${path}`, init);
  } catch {
    throw new ApiError(
      "Cannot reach the SolarGuard backend. Start it with: uvicorn app.main:app --port 8000 (see README).",
      "network",
    );
  }
  if (!res.ok) {
    let message = res.status === 500
      ? "The backend encountered an internal error. Check the backend terminal for the traceback, then restart it and try again."
      : `Request failed (${res.status}).`;
    let code = "error";
    try {
      const body = await res.json();
      if (body?.error) {
        message = body.error.message ?? message;
        code = body.error.code ?? code;
      }
    } catch {
      /* non-JSON error body */
    }
    // a session that expired or was ended by an admin: tell the app so it can show the sign-in page
    if (res.status === 401 && code === "not_authenticated") window.dispatchEvent(new Event("solarguard-unauthorized"));
    throw new ApiError(message, code, res.status);
  }
  return (await res.json()) as T;
}

const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export function qs(params: Record<string, string | number | boolean | undefined | null>): string {
  const p = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => {
    if (v !== undefined && v !== null && v !== "") p.set(k, String(v));
  });
  const s = p.toString();
  return s ? `?${s}` : "";
}

export const api = {
  url: (path: string) => `${BASE}${path}`,
  health: () => request<Health>("/api/health"),
  config: () => request<AppConfig>("/api/config"),
  modelStatus: () => request<ModelStatus>("/api/model-status"),
  reloadModel: () => request<ModelStatus>("/api/model/reload", { method: "POST" }),

  predict(file: File, opts: { save?: boolean; storeImages?: boolean; batchId?: string; batchName?: string } = {}) {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("save", String(!!opts.save));
    fd.append("store_images", String(opts.storeImages ?? true));
    if (opts.batchId) fd.append("batch_id", opts.batchId);
    if (opts.batchName) fd.append("batch_name", opts.batchName);
    return request<Inspection>("/api/predict", { method: "POST", body: fd });
  },
  saveInspection: (id: string, body: { store_images: boolean; notes?: string }) =>
    request<Inspection>(`/api/inspections/${encodeURIComponent(id)}/save`, json("POST", body)),

  listInspections: (params: Record<string, string | number | undefined>) =>
    request<InspectionList>(`/api/inspections${qs(params)}`),
  getInspection: (id: string) => request<Inspection>(`/api/inspections/${encodeURIComponent(id)}`),
  updateInspection: (id: string, patch: Partial<Pick<Inspection, "review_status" | "maintenance_status" | "planned_date" | "notes" | "maintenance_notes">>) =>
    request<Inspection>(`/api/inspections/${encodeURIComponent(id)}`, json("PATCH", patch)),
  deleteInspection: (id: string) => request<{ deleted: string }>(`/api/inspections/${encodeURIComponent(id)}`, { method: "DELETE" }),
  deleteAll: () => request<{ deleted: number }>("/api/inspections?confirm=true", { method: "DELETE" }),
  clearImages: () => request<{ images_removed_for: number }>("/api/storage/clear-images", { method: "POST" }),

  analytics: (params: Record<string, string | undefined> = {}) => request<Analytics>(`/api/analytics${qs(params)}`),

  // --- sign-in (cookie based; the browser sends it automatically, including for images and PDF links)
  me: () => request<AuthState>("/api/auth/me"),
  login: (username: string, password: string) => request<AuthState>("/api/auth/login", json("POST", { username, password })),
  logout: () => request<{ ok: boolean }>("/api/auth/logout", { method: "POST" }),
  changePassword: (current_password: string, new_password: string) =>
    request<{ ok: boolean; message: string }>("/api/auth/change-password", json("POST", { current_password, new_password })),

  // --- administrator
  adminUsers: () => request<{ items: ManagedUser[] }>("/api/admin/users"),
  adminCreateUser: (body: { username: string; full_name: string; password: string; role: Role }) =>
    request<User>("/api/admin/users", json("POST", body)),
  adminUpdateUser: (id: number, patch: { full_name?: string; role?: Role; active?: boolean; password?: string }) =>
    request<User>(`/api/admin/users/${id}`, json("PATCH", patch)),
  adminForceLogout: (id: number) => request<{ closed_sessions: number }>(`/api/admin/users/${id}/force-logout`, { method: "POST" }),
  adminAttendance: (params: Record<string, string | number | boolean | undefined> = {}) =>
    request<AttendanceList>(`/api/admin/attendance${qs(params)}`),
  attendanceCsvUrl: (params: Record<string, string | number | undefined> = {}) => `${BASE}/api/admin/attendance/export.csv${qs(params)}`,

  reportPdfUrl: (id: string) => `${BASE}/api/reports/${encodeURIComponent(id)}?format=pdf`,
  csvUrl: (params: Record<string, string | undefined> = {}) => `${BASE}/api/inspections/export.csv${qs(params)}`,
};

export function errorMessage(e: unknown): string {
  return e instanceof Error ? e.message : "Something went wrong.";
}
