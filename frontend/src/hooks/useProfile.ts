import { useCallback, useEffect, useState } from "react";

const KEY = "solarguard.profile";
export interface Profile { name: string; role: string; site: string }
const DEFAULT: Profile = { name: "Solar Engineer", role: "Inspection Engineer", site: "" };

function read(): Profile {
  try {
    const raw = localStorage.getItem(KEY);
    return raw ? { ...DEFAULT, ...(JSON.parse(raw) as Partial<Profile>) } : DEFAULT;
  } catch {
    return DEFAULT;
  }
}

/** Per-browser convenience only (never sent to the server). */
export function useProfile() {
  const [profile, setProfile] = useState<Profile>(read);
  useEffect(() => {
    const onStorage = () => setProfile(read());
    window.addEventListener("solarguard-profile", onStorage);
    return () => window.removeEventListener("solarguard-profile", onStorage);
  }, []);
  const save = useCallback((p: Profile) => {
    try { localStorage.setItem(KEY, JSON.stringify(p)); } catch { /* storage unavailable */ }
    setProfile(p);
    window.dispatchEvent(new Event("solarguard-profile"));
  }, []);
  return { profile, save };
}
