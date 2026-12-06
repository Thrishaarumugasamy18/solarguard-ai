import { useState, type FormEvent } from "react";
import { Loader2, LogIn, ScanSearch, ShieldCheck } from "lucide-react";
import { ErrorBanner } from "../components/ui";
import { useAuth } from "../hooks/useAuth";
import { errorMessage } from "../services/api";

export default function LoginPage() {
  const { login } = useAuth();
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try { await login(username.trim(), password); } catch (err) { setError(errorMessage(err)); } finally { setBusy(false); }
  }

  return (
    <div className="login-background relative isolate flex min-h-screen items-center justify-center overflow-hidden px-4 py-10 sm:px-6 lg:justify-end lg:px-[8vw]">
      <div className="login-grid pointer-events-none absolute inset-0 -z-10" aria-hidden />
      <div className="relative z-10 grid w-full max-w-6xl items-center gap-10 lg:grid-cols-[minmax(0,1fr)_26rem] xl:gap-20">
        <section className="hidden max-w-xl text-white lg:block" aria-label="About SolarGuard AI">
          <div className="mb-8 flex items-center gap-3">
            <svg viewBox="0 0 32 32" className="h-11 w-11 shrink-0" aria-hidden>
              <rect width="32" height="32" rx="8" fill="#2f8f62" />
              <g fill="#fff"><rect x="6" y="6" width="9" height="9" rx="1.5" /><rect x="17" y="6" width="9" height="9" rx="1.5" opacity=".85" /><rect x="6" y="17" width="9" height="9" rx="1.5" opacity=".85" /></g>
              <rect x="17" y="17" width="9" height="9" rx="1.5" fill="#12263f" />
            </svg>
            <div className="leading-tight">
              <p className="text-lg font-extrabold tracking-tight">SolarGuard AI</p>
              <p className="mt-1 text-xs text-teal2-100">Intelligent solar inspection</p>
            </div>
          </div>

          <p className="mb-3 text-xs font-bold uppercase tracking-[0.2em] text-teal2-100">See more. Maintain smarter.</p>
          <h1 className="max-w-lg text-4xl font-extrabold leading-tight tracking-tight xl:text-5xl">
            Keep every solar cell in <span className="text-emerald-300">clear view.</span>
          </h1>
          <p className="mt-4 max-w-lg text-sm leading-7 text-navy-200">
            AI-assisted defect insights help your team review panels and plan the right maintenance.
          </p>

          <div className="mt-8 flex flex-wrap gap-3 text-xs font-semibold text-white/90">
            <span className="inline-flex items-center gap-2 rounded-full border border-white/15 bg-white/[0.07] px-3 py-2"><ScanSearch className="h-4 w-4 text-emerald-300" aria-hidden /> Image inspection</span>
            <span className="inline-flex items-center gap-2 rounded-full border border-white/15 bg-white/[0.07] px-3 py-2"><ShieldCheck className="h-4 w-4 text-emerald-300" aria-hidden /> Explainable results</span>
          </div>

          <p className="mt-10 text-xs text-navy-400">AI-assisted assessments require engineering verification.</p>
        </section>

        <section className="w-full max-w-md justify-self-center rounded-3xl border border-white/70 bg-white p-6 shadow-[0_24px_80px_rgba(3,15,29,0.35)] sm:p-8 lg:justify-self-end" aria-label="Sign in">
          <div className="mb-6 flex items-center gap-3 lg:hidden">
            <svg viewBox="0 0 32 32" className="h-10 w-10 shrink-0" aria-hidden>
              <rect width="32" height="32" rx="8" fill="#2f8f62" />
              <g fill="#fff"><rect x="6" y="6" width="9" height="9" rx="1.5" /><rect x="17" y="6" width="9" height="9" rx="1.5" opacity=".85" /><rect x="6" y="17" width="9" height="9" rx="1.5" opacity=".85" /></g>
              <rect x="17" y="17" width="9" height="9" rx="1.5" fill="#12263f" />
            </svg>
            <div className="leading-tight">
              <p className="text-xl font-extrabold text-navy-900">SolarGuard AI</p>
              <p className="text-xs text-navy-600">Intelligent solar inspection</p>
            </div>
          </div>
          <h2 className="text-2xl font-extrabold tracking-tight text-navy-900">Welcome back</h2>
          <p className="mt-1 text-sm text-navy-600">Sign in to continue to your workspace.</p>

          <form onSubmit={submit} className="mt-6 space-y-4" noValidate>
            {error && <ErrorBanner title="Could not sign in" message={error} />}
            <div>
              <label className="label" htmlFor="l-user">Username</label>
              <input id="l-user" className="input" autoComplete="username" autoFocus value={username} onChange={(e) => setUsername(e.target.value)} />
            </div>
            <div>
              <label className="label" htmlFor="l-pass">Password</label>
              <input id="l-pass" type="password" className="input" autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} />
            </div>
            <button className="btn-primary w-full !py-3" type="submit" disabled={busy || !username.trim() || !password}>
              {busy ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : <LogIn className="h-4 w-4" aria-hidden />} Sign in
            </button>
          </form>
          <p className="mt-5 border-t border-navy-100 pt-4 text-xs leading-relaxed text-navy-600">Your sign-in and sign-out times are recorded for attendance. Accounts are created by the administrator.</p>
        </section>
      </div>
    </div>
  );
}
