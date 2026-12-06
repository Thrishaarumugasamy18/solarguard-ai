import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { api } from "../services/api";
import type { User } from "../types";

interface AuthCtx {
  user: User | null;
  authRequired: boolean;
  checking: boolean;                // true until the first /auth/me answer arrives
  login: (username: string, password: string) => Promise<void>;
  logout: () => Promise<void>;
}

const Ctx = createContext<AuthCtx>({ user: null, authRequired: true, checking: true, login: async () => undefined, logout: async () => undefined });
export const useAuth = () => useContext(Ctx);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [authRequired, setAuthRequired] = useState(true);
  const [checking, setChecking] = useState(true);

  useEffect(() => {
    api.me()
      .then((s) => { setUser(s.user); setAuthRequired(s.auth_required); })
      .catch(() => setUser(null))
      .finally(() => setChecking(false));
    // the API client fires this when any request comes back 401 (session expired / ended by an admin)
    const onUnauthorized = () => setUser(null);
    window.addEventListener("solarguard-unauthorized", onUnauthorized);
    return () => window.removeEventListener("solarguard-unauthorized", onUnauthorized);
  }, []);

  const login = useCallback(async (username: string, password: string) => {
    const s = await api.login(username, password);
    setUser(s.user);
    setAuthRequired(s.auth_required);
  }, []);

  const logout = useCallback(async () => {
    try { await api.logout(); } finally { setUser(null); }
  }, []);

  const value = useMemo(() => ({ user, authRequired, checking, login, logout }), [user, authRequired, checking, login, logout]);
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}
