import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { api } from "../services/api";
import type { AppConfig, ModelStatus } from "../types";

interface AppState {
  config: AppConfig | null;
  model: ModelStatus | null;
  backendUp: boolean | null; // null = still checking
  refresh: () => Promise<void>;
  reloadModel: () => Promise<void>;
}

const Ctx = createContext<AppState>({ config: null, model: null, backendUp: null, refresh: async () => undefined, reloadModel: async () => undefined });
export const useApp = () => useContext(Ctx);

export function AppProvider({ children }: { children: ReactNode }) {
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [model, setModel] = useState<ModelStatus | null>(null);
  const [backendUp, setBackendUp] = useState<boolean | null>(null);

  const refresh = useCallback(async () => {
    try {
      const [m, c] = await Promise.all([api.modelStatus(), api.config()]);
      setModel(m);
      setConfig(c);
      setBackendUp(true);
    } catch {
      setBackendUp(false);
    }
  }, []);

  const reloadModel = useCallback(async () => {
    const m = await api.reloadModel();
    setModel(m);
    setBackendUp(true);
  }, []);

  useEffect(() => {
    void refresh();
    const t = setInterval(() => void refresh(), 30000);
    return () => clearInterval(t);
  }, [refresh]);

  const value = useMemo(() => ({ config, model, backendUp, refresh, reloadModel }), [config, model, backendUp, refresh, reloadModel]);
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

/** Small data-loading hook with loading/error/reload. */
export function useAsync<T>(fn: () => Promise<T>, deps: unknown[]) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [tick, setTick] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    fn()
      .then((d) => { if (!cancelled) { setData(d); setError(null); } })
      .catch((e: unknown) => { if (!cancelled) setError(e instanceof Error ? e.message : "Failed to load."); })
      .finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, tick]);

  return { data, error, loading, reload: () => setTick((t) => t + 1), setData };
}
