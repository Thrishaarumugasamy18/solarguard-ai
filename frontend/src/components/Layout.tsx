import { useEffect, useState } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import { BarChart3, CalendarCheck, FileText, History, Images, LayoutDashboard, LogOut, Menu, ScanSearch, Settings, ShieldCheck, X, Wifi, WifiOff, Cpu } from "lucide-react";
import { useApp } from "../hooks/useApp";
import { useAuth } from "../hooks/useAuth";

export const NAV = [
  { to: "/", label: "Dashboard", title: "Dashboard", icon: LayoutDashboard },
  { to: "/inspect", label: "Inspect Solar Cell", title: "Inspect Solar Cell", icon: ScanSearch },
  { to: "/batch", label: "Batch Inspection", title: "Batch Inspection", icon: Images },
  { to: "/history", label: "Inspection History", title: "Inspection History", icon: History },
  { to: "/analytics", label: "Defect Analytics", title: "Defect Analytics", icon: BarChart3 },
  { to: "/maintenance", label: "Maintenance Planner", title: "Maintenance Planner", icon: CalendarCheck },
  { to: "/reports", label: "Reports", title: "Reports", icon: FileText },
  { to: "/settings", label: "Settings", title: "Settings", icon: Settings },
  { to: "/admin", label: "Administration", title: "Administration", icon: ShieldCheck, adminOnly: true },
];

function Logo() {
  return (
    <div className="flex items-center gap-3">
      <svg viewBox="0 0 32 32" className="h-9 w-9 shrink-0" aria-hidden>
        <rect width="32" height="32" rx="8" fill="#2f8f62" />
        <g fill="#fff"><rect x="6" y="6" width="9" height="9" rx="1.5" /><rect x="17" y="6" width="9" height="9" rx="1.5" opacity=".85" /><rect x="6" y="17" width="9" height="9" rx="1.5" opacity=".85" /></g>
        <rect x="17" y="17" width="9" height="9" rx="1.5" fill="#12263f" />
      </svg>
      <div className="min-w-0 leading-tight">
        <p className="text-lg font-extrabold tracking-tight text-white">SolarGuard AI</p>
        <p className="text-[11px] text-navy-200">Intelligent Solar Cell Inspection &amp; Maintenance</p>
      </div>
    </div>
  );
}

function SideNav({ onNavigate }: { onNavigate?: () => void }) {
  const { user } = useAuth();
  return (
    <nav aria-label="Main navigation" className="mt-6 flex flex-1 flex-col gap-1">
      {NAV.filter((n) => !("adminOnly" in n && n.adminOnly) || user?.role === "admin").map(({ to, label, icon: Icon }) => (
        <NavLink key={to} to={to} end={to === "/"} onClick={onNavigate}
          className={({ isActive }) => `flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-semibold transition ${isActive ? "bg-solar-700 text-white" : "text-navy-200 hover:bg-navy-800 hover:text-white"}`}>
          <Icon className="h-[18px] w-[18px] shrink-0" aria-hidden /> {label}
        </NavLink>
      ))}
    </nav>
  );
}

export default function Layout() {
  const [open, setOpen] = useState(false);
  const { pathname } = useLocation();
  const { model, backendUp } = useApp();
  const { user, logout, authRequired } = useAuth();
  const current = NAV.find((n) => (n.to === "/" ? pathname === "/" : pathname.startsWith(n.to)));

  useEffect(() => { setOpen(false); window.scrollTo(0, 0); }, [pathname]);
  useEffect(() => { document.title = `${current?.title ?? "SolarGuard AI"} | SolarGuard AI`; }, [current]);

  const displayName = user?.full_name ?? "Solar Engineer";
  const initials = displayName.split(/\s+/).filter(Boolean).slice(0, 2).map((w) => w[0]?.toUpperCase()).join("") || "SE";
  const modelTone = model?.ready ? "text-emerald-800 bg-emerald-50 border-emerald-200" : "text-amber-900 bg-amber-50 border-amber-200";

  return (
    <div className="min-h-screen lg:pl-64">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-[70] focus:rounded-lg focus:bg-white focus:px-3 focus:py-2">Skip to content</a>

      <aside className="fixed inset-y-0 left-0 z-30 hidden w-64 flex-col bg-navy-900 p-5 lg:flex">
        <Logo />
        <SideNav />
        <p className="mt-4 text-[11px] leading-relaxed text-navy-400">AI-assisted assessments require engineering verification.</p>
      </aside>

      {open && (
        <div className="fixed inset-0 z-40 lg:hidden" role="dialog" aria-modal="true" aria-label="Navigation">
          <div className="absolute inset-0 bg-navy-950/60" onClick={() => setOpen(false)} />
          <aside className="absolute inset-y-0 left-0 flex w-72 max-w-[85vw] flex-col bg-navy-900 p-5">
            <div className="flex items-start justify-between gap-2"><Logo /><button aria-label="Close menu" className="text-navy-200" onClick={() => setOpen(false)}><X className="h-5 w-5" /></button></div>
            <SideNav onNavigate={() => setOpen(false)} />
          </aside>
        </div>
      )}

      <header className="sticky top-0 z-20 border-b border-navy-100 bg-white/90 backdrop-blur">
        <div className="flex items-center gap-3 px-4 py-3 sm:px-6">
          <button className="rounded-lg p-2 text-navy-800 hover:bg-navy-50 lg:hidden" aria-label="Open menu" onClick={() => setOpen(true)}><Menu className="h-5 w-5" /></button>
          <p className="min-w-0 flex-1 truncate text-sm font-bold text-navy-900 sm:text-base">{current?.title ?? "SolarGuard AI"}</p>

          <span className={`hidden items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-semibold sm:inline-flex ${backendUp ? "border-emerald-200 bg-emerald-50 text-emerald-800" : backendUp === false ? "border-red-200 bg-red-50 text-red-800" : "border-navy-100 bg-navy-50 text-navy-600"}`}>
            {backendUp === false ? <WifiOff className="h-3.5 w-3.5" aria-hidden /> : <Wifi className="h-3.5 w-3.5" aria-hidden />}
            API {backendUp === null ? "checking" : backendUp ? "connected" : "offline"}
          </span>
          <span className={`hidden items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-semibold md:inline-flex ${modelTone}`}>
            <Cpu className="h-3.5 w-3.5" aria-hidden /> {model?.ready ? "Model ready" : "Model not ready"}
          </span>

          <div className="flex items-center gap-2.5 border-l border-navy-100 pl-3">
            <div className="grid h-9 w-9 place-items-center rounded-full bg-navy-900 text-xs font-bold text-white" aria-hidden>{initials}</div>
            <div className="hidden leading-tight sm:block">
              <p className="text-sm font-bold">{displayName}</p>
              <p className="text-xs text-navy-600">{user?.role === "admin" ? "Administrator" : "Employee"}</p>
            </div>
            {authRequired && <button className="rounded-lg p-2 text-navy-700 hover:bg-navy-50" aria-label="Sign out" title="Sign out" onClick={() => void logout()}><LogOut className="h-5 w-5" aria-hidden /></button>}
          </div>
        </div>
      </header>

      <main id="main" className="mx-auto max-w-7xl px-4 py-6 sm:px-6"><Outlet /></main>
    </div>
  );
}
