import { Link } from "react-router-dom";
import { Notice } from "./ui";
import { useApp } from "../hooks/useApp";

/** Honest status banner: shown whenever predictions cannot be produced or are limited. */
export default function ModelBanner({ compact = false }: { compact?: boolean }) {
  const { model, backendUp } = useApp();

  if (backendUp === false) {
    return (
      <Notice tone="warn" title="Backend not reachable">
        The web app cannot reach the SolarGuard API, so nothing can be analysed or loaded. Start the backend
        (<code>uvicorn app.main:app --port 8000</code> in the <code>backend</code> folder) and refresh.
      </Notice>
    );
  }
  if (!model) return null;
  if (!model.ready) {
    return (
      <Notice tone="warn" title="Model not configured - no predictions available">
        {model.message}{" "}
        <Link className="font-semibold underline" to="/settings">See model status in Settings</Link>. No sample or fake
        predictions are shown.
      </Notice>
    );
  }
  if (compact) return null;
  const notes: string[] = [];
  if (!model.tasks.severity.supported) notes.push("This model has no severity output, so severity is not estimated (defective cells are shown as “Defective - severity not estimated”).");
  if (model.severity_applies_to_defect_classes?.length) notes.push(`Severity is estimated only for ${model.severity_applies_to_defect_classes.join(" / ")} findings (it was trained and validated on those image types); other findings show \u201cseverity not estimated\u201d.`);
  if (!model.gradcam.available) notes.push(`Grad-CAM unavailable: ${model.gradcam.reason ?? "not supported by this model"}.`);
  if (!notes.length) return null;
  return <Notice tone="info" title={`Model: ${model.model_name}`}>{notes.join(" ")}</Notice>;
}
