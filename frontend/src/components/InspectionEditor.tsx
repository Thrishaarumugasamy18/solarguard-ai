import { useEffect, useState } from "react";
import { Loader2, Save } from "lucide-react";
import type { Inspection, MaintenanceStatus, ReviewStatus } from "../types";
import { api, errorMessage } from "../services/api";
import { MAINTENANCE_LABEL } from "../lib/format";
import { Card, useToast } from "./ui";

/** Engineer review, notes and maintenance workflow for a SAVED inspection. */
export default function InspectionEditor({ r, onSaved }: { r: Inspection; onSaved: (updated: Inspection) => void }) {
  const toast = useToast();
  const [review, setReview] = useState<ReviewStatus>(r.review_status);
  const [maint, setMaint] = useState<MaintenanceStatus>(r.maintenance_status);
  const [date, setDate] = useState(r.planned_date ?? "");
  const [notes, setNotes] = useState(r.notes ?? "");
  const [mNotes, setMNotes] = useState(r.maintenance_notes ?? "");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    setReview(r.review_status); setMaint(r.maintenance_status); setDate(r.planned_date ?? "");
    setNotes(r.notes ?? ""); setMNotes(r.maintenance_notes ?? "");
  }, [r.id, r.updated_at, r.review_status, r.maintenance_status, r.planned_date, r.notes, r.maintenance_notes]);

  const dirty = review !== r.review_status || maint !== r.maintenance_status || date !== (r.planned_date ?? "")
    || notes !== (r.notes ?? "") || mNotes !== (r.maintenance_notes ?? "");

  async function save() {
    setBusy(true);
    try {
      const updated = await api.updateInspection(r.id, { review_status: review, maintenance_status: maint, planned_date: date, notes, maintenance_notes: mNotes });
      onSaved(updated);
      toast("success", "Inspection updated.");
    } catch (e) {
      toast("error", errorMessage(e));
    } finally {
      setBusy(false);
    }
  }

  const id = (s: string) => `${s}-${r.id}`;
  return (
    <Card title="Engineer review and maintenance workflow" subtitle="Recorded locally with this inspection. These are workflow states and recommendations, not automated engineering decisions.">
      <div className="grid gap-4 sm:grid-cols-2">
        <div>
          <label className="label" htmlFor={id("review")}>Engineer review</label>
          <select id={id("review")} className="input" value={review} onChange={(e) => setReview(e.target.value as ReviewStatus)}>
            <option value="unreviewed">Awaiting review</option>
            <option value="reviewed">Reviewed by engineer</option>
          </select>
        </div>
        <div>
          <label className="label" htmlFor={id("maint")}>Maintenance status</label>
          <select id={id("maint")} className="input" value={maint} onChange={(e) => setMaint(e.target.value as MaintenanceStatus)}>
            {(Object.keys(MAINTENANCE_LABEL) as MaintenanceStatus[]).map((k) => <option key={k} value={k}>{MAINTENANCE_LABEL[k]}</option>)}
          </select>
        </div>
        <div>
          <label className="label" htmlFor={id("date")}>Planned inspection date</label>
          <input id={id("date")} type="date" className="input" value={date} onChange={(e) => setDate(e.target.value)} />
        </div>
        <div className="sm:col-span-2">
          <label className="label" htmlFor={id("notes")}>Inspection notes</label>
          <textarea id={id("notes")} className="input min-h-[80px]" maxLength={5000} value={notes} onChange={(e) => setNotes(e.target.value)} placeholder="Observations, location, follow-up..." />
        </div>
        <div className="sm:col-span-2">
          <label className="label" htmlFor={id("mnotes")}>Maintenance notes</label>
          <textarea id={id("mnotes")} className="input min-h-[80px]" maxLength={5000} value={mNotes} onChange={(e) => setMNotes(e.target.value)} placeholder="Work carried out, parts, technician..." />
        </div>
      </div>
      <div className="mt-4 flex items-center gap-3">
        <button className="btn-primary" onClick={save} disabled={!dirty || busy}>
          {busy ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : <Save className="h-4 w-4" aria-hidden />} Save changes
        </button>
        {dirty && !busy && <span className="text-xs text-navy-600">Unsaved changes</span>}
      </div>
    </Card>
  );
}
