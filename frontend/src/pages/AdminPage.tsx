import { useState, type FormEvent } from "react";
import { Download, KeyRound, Loader2, LogOut, ShieldCheck, UserCheck, UserPlus, UserX } from "lucide-react";
import { Card, EmptyState, ErrorBanner, LoadingBlock, PageHeader, StatusPill, useToast } from "../components/ui";
import { useAuth } from "../hooks/useAuth";
import { useAsync } from "../hooks/useApp";
import { fmtDateTime } from "../lib/format";
import { api, errorMessage } from "../services/api";
import type { ManagedUser, Role } from "../types";

const REASON: Record<string, string> = {
  manual: "Signed out",
  expired: "Session expired",
  admin: "Ended by admin",
  account_changed: "Account changed",
};

function duration(mins: number): string {
  const h = Math.floor(mins / 60);
  return h ? `${h} h ${mins % 60} min` : `${mins} min`;
}

/* ------------------------------------------------------------------ employees */
function EmployeesTab() {
  const toast = useToast();
  const { user: me } = useAuth();
  const { data, error, loading, reload } = useAsync(() => api.adminUsers(), []);
  const [form, setForm] = useState({ username: "", full_name: "", password: "", role: "employee" as Role });
  const [creating, setCreating] = useState(false);
  const [resetFor, setResetFor] = useState<ManagedUser | null>(null);
  const [newPassword, setNewPassword] = useState("");
  const [busyId, setBusyId] = useState<number | null>(null);

  async function create(e: FormEvent) {
    e.preventDefault();
    setCreating(true);
    try {
      await api.adminCreateUser({ ...form, username: form.username.trim() });
      toast("success", `Account '${form.username.trim().toLowerCase()}' created.`);
      setForm({ username: "", full_name: "", password: "", role: "employee" });
      reload();
    } catch (err) { toast("error", errorMessage(err)); } finally { setCreating(false); }
  }

  async function run(u: ManagedUser, fn: () => Promise<unknown>, okMsg: string) {
    setBusyId(u.id);
    try { await fn(); toast("success", okMsg); reload(); } catch (err) { toast("error", errorMessage(err)); } finally { setBusyId(null); }
  }

  async function doReset(e: FormEvent) {
    e.preventDefault();
    if (!resetFor) return;
    const u = resetFor;
    await run(u, () => api.adminUpdateUser(u.id, { password: newPassword }), `Password reset for ${u.username}. They are signed out everywhere.`);
    setResetFor(null);
    setNewPassword("");
  }

  return (
    <div className="grid gap-5 lg:grid-cols-3">
      <Card title="Add an account" subtitle="Employees sign in with these details. Share the password privately." className="lg:col-span-1">
        <form onSubmit={create} className="space-y-3">
          <div><label className="label" htmlFor="n-name">Full name</label><input id="n-name" className="input" maxLength={80} value={form.full_name} onChange={(e) => setForm({ ...form, full_name: e.target.value })} /></div>
          <div><label className="label" htmlFor="n-user">Username</label><input id="n-user" className="input" maxLength={32} autoComplete="off" value={form.username} onChange={(e) => setForm({ ...form, username: e.target.value })} placeholder="e.g. asha.k" /></div>
          <div><label className="label" htmlFor="n-pass">Temporary password</label><input id="n-pass" type="text" className="input" autoComplete="off" value={form.password} onChange={(e) => setForm({ ...form, password: e.target.value })} placeholder="at least 8 characters" /></div>
          <div><label className="label" htmlFor="n-role">Role</label>
            <select id="n-role" className="input" value={form.role} onChange={(e) => setForm({ ...form, role: e.target.value as Role })}>
              <option value="employee">Employee</option><option value="admin">Administrator</option>
            </select></div>
          <button className="btn-primary w-full" type="submit" disabled={creating || !form.full_name.trim() || !form.username.trim() || form.password.length < 8}>
            {creating ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : <UserPlus className="h-4 w-4" aria-hidden />} Create account
          </button>
        </form>
      </Card>

      <Card title="Accounts" className="lg:col-span-2">
        {loading && !data ? <LoadingBlock /> : error ? <ErrorBanner message={error} onRetry={reload} /> : !data || data.items.length === 0 ? (
          <EmptyState title="No accounts yet" />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[640px] text-left text-sm">
              <thead><tr className="border-b border-navy-100 text-xs uppercase tracking-wide text-navy-600">
                <th className="py-2 pr-3">Name</th><th className="pr-3">Role</th><th className="pr-3">Status</th><th className="pr-3">Last sign-in</th><th className="text-right">Actions</th></tr></thead>
              <tbody>
                {data.items.map((u) => {
                  const self = u.id === me?.id;
                  const busy = busyId === u.id;
                  return (
                    <tr key={u.id} className="border-b border-navy-50 align-middle">
                      <td className="py-2.5 pr-3"><p className="font-semibold">{u.full_name}{self && <span className="ml-1 text-xs font-normal text-navy-600">(you)</span>}</p><p className="text-xs text-navy-600">{u.username}</p></td>
                      <td className="pr-3">{u.role === "admin" ? <StatusPill tone="info">Admin</StatusPill> : <StatusPill>Employee</StatusPill>}</td>
                      <td className="pr-3">{!u.active ? <StatusPill tone="warn">Deactivated</StatusPill> : u.signed_in ? <StatusPill tone="good">Signed in now</StatusPill> : <StatusPill>Signed out</StatusPill>}</td>
                      <td className="pr-3 text-xs text-navy-700">{fmtDateTime(u.last_login_at)}</td>
                      <td className="text-right">
                        <div className="flex flex-wrap justify-end gap-1.5">
                          {u.signed_in && !self && <button className="btn-ghost !px-2.5 !py-1.5 !text-xs" disabled={busy} onClick={() => run(u, () => api.adminForceLogout(u.id), `${u.username} was signed out.`)}><LogOut className="h-3.5 w-3.5" aria-hidden /> Sign out</button>}
                          <button className="btn-ghost !px-2.5 !py-1.5 !text-xs" disabled={busy} onClick={() => { setResetFor(u); setNewPassword(""); }}><KeyRound className="h-3.5 w-3.5" aria-hidden /> Reset password</button>
                          {!self && (u.active
                            ? <button className="btn-danger !px-2.5 !py-1.5 !text-xs" disabled={busy} onClick={() => run(u, () => api.adminUpdateUser(u.id, { active: false }), `${u.username} deactivated and signed out.`)}><UserX className="h-3.5 w-3.5" aria-hidden /> Deactivate</button>
                            : <button className="btn-ghost !px-2.5 !py-1.5 !text-xs" disabled={busy} onClick={() => run(u, () => api.adminUpdateUser(u.id, { active: true }), `${u.username} reactivated.`)}><UserCheck className="h-3.5 w-3.5" aria-hidden /> Reactivate</button>)}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      {resetFor && (
        <div className="fixed inset-0 z-50 grid place-items-center bg-navy-950/60 px-4" role="dialog" aria-modal="true" aria-label="Reset password">
          <form onSubmit={doReset} className="w-full max-w-sm space-y-3 rounded-2xl bg-white p-5 shadow-card">
            <h2 className="text-base font-bold">Reset password for {resetFor.full_name}</h2>
            <p className="text-sm text-navy-600">They will be signed out everywhere and must use the new password.</p>
            <input className="input" autoFocus autoComplete="off" placeholder="New password (min 8 characters)" value={newPassword} onChange={(e) => setNewPassword(e.target.value)} />
            <div className="flex justify-end gap-2">
              <button type="button" className="btn-ghost" onClick={() => setResetFor(null)}>Cancel</button>
              <button type="submit" className="btn-primary" disabled={newPassword.length < 8}>Reset password</button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
}

/* ----------------------------------------------------------------- attendance */
const PAGE = 50;

function AttendanceTab() {
  const users = useAsync(() => api.adminUsers(), []);
  const [userId, setUserId] = useState("");
  const [from, setFrom] = useState("");
  const [to, setTo] = useState("");
  const [openOnly, setOpenOnly] = useState(false);
  const [page, setPage] = useState(0);
  const filters = { user_id: userId || undefined, date_from: from || undefined, date_to: to || undefined };
  const { data, error, loading, reload } = useAsync(
    () => api.adminAttendance({ ...filters, open_only: openOnly || undefined, limit: PAGE, offset: page * PAGE }),
    [userId, from, to, openOnly, page],
  );
  const reset = () => setPage(0);

  return (
    <Card title="Login / logout log" subtitle="Times are shown in your local time zone and stored in UTC."
      actions={<a className="btn-ghost !py-1.5" href={api.attendanceCsvUrl(filters)}><Download className="h-4 w-4" aria-hidden /> Export CSV</a>}>
      <div className="mb-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <div><label className="label" htmlFor="a-user">Employee</label>
          <select id="a-user" className="input" value={userId} onChange={(e) => { setUserId(e.target.value); reset(); }}>
            <option value="">Everyone</option>
            {users.data?.items.map((u) => <option key={u.id} value={u.id}>{u.full_name} ({u.username})</option>)}
          </select></div>
        <div><label className="label" htmlFor="a-from">From</label><input id="a-from" type="date" className="input" value={from} onChange={(e) => { setFrom(e.target.value); reset(); }} /></div>
        <div><label className="label" htmlFor="a-to">To</label><input id="a-to" type="date" className="input" value={to} onChange={(e) => { setTo(e.target.value); reset(); }} /></div>
        <label className="flex items-end gap-2 pb-2 text-sm font-semibold"><input type="checkbox" checked={openOnly} onChange={(e) => { setOpenOnly(e.target.checked); reset(); }} /> Only people signed in now</label>
      </div>

      {loading && !data ? <LoadingBlock /> : error ? <ErrorBanner message={error} onRetry={reload} /> : !data || data.items.length === 0 ? (
        <EmptyState title="No sign-ins match these filters" />
      ) : (
        <>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[680px] text-left text-sm">
              <thead><tr className="border-b border-navy-100 text-xs uppercase tracking-wide text-navy-600">
                <th className="py-2 pr-3">Employee</th><th className="pr-3">Signed in</th><th className="pr-3">Signed out</th><th className="pr-3">Duration</th><th>How it ended</th></tr></thead>
              <tbody>
                {data.items.map((r) => (
                  <tr key={r.id} className="border-b border-navy-50">
                    <td className="py-2.5 pr-3"><p className="font-semibold">{r.full_name}</p><p className="text-xs text-navy-600">{r.username}</p></td>
                    <td className="pr-3">{fmtDateTime(r.login_at)}</td>
                    <td className="pr-3">{r.open ? <StatusPill tone="good">Still signed in</StatusPill> : fmtDateTime(r.logout_at)}</td>
                    <td className="pr-3">{duration(r.duration_minutes)}</td>
                    <td>{r.open ? "-" : REASON[r.logout_reason ?? ""] ?? r.logout_reason ?? "-"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="mt-3 flex items-center justify-between text-sm text-navy-700">
            <span>{data.offset + 1}-{data.offset + data.items.length} of {data.total}</span>
            <div className="flex gap-2">
              <button className="btn-ghost !py-1.5" disabled={page === 0} onClick={() => setPage(page - 1)}>Previous</button>
              <button className="btn-ghost !py-1.5" disabled={(page + 1) * PAGE >= data.total} onClick={() => setPage(page + 1)}>Next</button>
            </div>
          </div>
        </>
      )}
    </Card>
  );
}

/* ------------------------------------------------------------------------ page */
export default function AdminPage() {
  const [tab, setTab] = useState<"employees" | "attendance">("employees");
  const tabs = [["employees", "Employees"], ["attendance", "Login / logout log"]] as const;
  return (
    <>
      <PageHeader title="Administration" description="Create employee accounts, end sessions, and review who signed in and out." actions={<StatusPill tone="info"><ShieldCheck className="mr-1 h-3.5 w-3.5" aria-hidden /> Admin only</StatusPill>} />
      <div role="tablist" className="mb-5 flex gap-1 border-b border-navy-100">
        {tabs.map(([key, label]) => (
          <button key={key} role="tab" aria-selected={tab === key} onClick={() => setTab(key)}
            className={`-mb-px border-b-2 px-4 py-2 text-sm font-semibold ${tab === key ? "border-solar-700 text-solar-800" : "border-transparent text-navy-600 hover:text-navy-900"}`}>{label}</button>
        ))}
      </div>
      {tab === "employees" ? <EmployeesTab /> : <AttendanceTab />}
    </>
  );
}
