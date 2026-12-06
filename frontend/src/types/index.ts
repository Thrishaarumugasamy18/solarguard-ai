export type Tier = "normal" | "mild" | "moderate" | "critical" | "unrated";
export type ReviewStatus = "unreviewed" | "reviewed";
export type MaintenanceStatus = "not_required" | "pending" | "under_maintenance" | "resolved";

export interface ProbabilityItem { name: string; probability: number }

export interface HeadResult {
  available: boolean;
  class_name?: string | null;
  confidence?: number | null;
  probabilities?: ProbabilityItem[];
  tier?: string | null;
  is_normal?: boolean | null;
  dataset_label?: string | null;
  source?: string | null;
  message?: string | null;
}

export interface InspectionImages {
  original: string | null;
  heatmap: string | null;
  overlay: string | null;
}

export interface Inspection {
  id: string;
  created_at: string;
  updated_at?: string;
  filename: string;
  batch_id: string | null;
  batch_name: string | null;
  status: string;
  model_name: string | null;
  predicted_class: string | null;
  confidence: number | null;
  defect: HeadResult;
  severity: HeadResult;
  tier: Tier;
  tier_label: string;
  priority: string;
  recommendation: string;
  headline: string;
  explanation: string;
  gradcam: { available: boolean; reason?: string | null; method?: string | null; description?: string | null };
  warnings: string[];
  review_status: ReviewStatus;
  maintenance_status: MaintenanceStatus;
  planned_date: string | null;
  notes: string | null;
  maintenance_notes: string | null;
  disclaimer: string;
  saved: boolean;
  images?: InspectionImages;
  images_stored?: boolean;
}

export interface InspectionList {
  total: number;
  limit: number;
  offset: number;
  items: Inspection[];
  batches: { id: string; name: string; count: number; first_at: string }[];
}

export interface TaskInfo { supported: boolean; classes: { name: string; is_normal: boolean | null; tier: string | null; dataset_label: string | null }[] }

export interface ModelStatus {
  state: string;
  ready: boolean;
  message: string;
  model_name: string | null;
  architecture: string | null;
  multitask: boolean;
  device: string | null;
  torch_installed: boolean;
  torch_version: string | null;
  input_size: number[] | null;
  tasks: { defect: TaskInfo; severity: TaskInfo };
  severity_applies_to_defect_classes?: string[] | null;
  gradcam: { available: boolean; method: string | null; target_layer: string | null; reason: string | null };
  model_quality?: { name: string; accuracy: number }[];
  config_path: string;
  checkpoint_path: string | null;
  notes: string | null;
}

export interface AppConfig {
  app_name: string;
  subtitle: string;
  project_title: string;
  max_upload_mb: number;
  max_batch_files: number;
  allowed_types: string[];
  storage: { database: string; images: string };
}

export interface PriorityItem {
  id: string; filename: string; tier: Tier; tier_label: string; predicted_class: string | null;
  confidence: number | null; maintenance_status: MaintenanceStatus; planned_date: string | null; created_at: string;
}

export interface Analytics {
  total: number; normal: number; defective: number; critical: number; defect_rate: number | null;
  class_distribution: { name: string; count: number }[];
  severity_distribution: { tier: Tier; label: string; count: number }[];
  severity_model_used: boolean;
  trend: { date: string; total: number; defective: number; critical: number }[];
  batches: { batch_id: string | null; name: string; total: number; normal: number; defective: number; critical: number; moderate: number; mild: number; unrated: number; defect_rate: number; last_at: string }[];
  maintenance_status: { status: MaintenanceStatus; count: number }[];
  review_status: { status: ReviewStatus; count: number }[];
  priority_list: PriorityItem[];
  recent: { id: string; filename: string; tier: Tier; tier_label: string; predicted_class: string | null; confidence: number | null; created_at: string; review_status: ReviewStatus }[];
  last_inspection_at: string | null;
  model: ModelStatus | null;
  note: string;
  batch_options: { id: string; name: string; count: number }[];
}

export interface Health { status: string; model_ready: boolean; model_state: string; inspections_saved: number; version: string }

export type Role = "admin" | "employee";
export interface User { id: number; username: string; full_name: string; role: Role; active: boolean; created_at?: string; last_login_at?: string | null }
export interface ManagedUser extends User { signed_in: boolean }
export interface AuthState { auth_required: boolean; user: User | null }
export interface AttendanceRow {
  id: number; user_id: number; username: string; full_name: string;
  login_at: string; logout_at: string | null; logout_reason: string | null;
  ip: string | null; duration_minutes: number; open: boolean;
}
export interface AttendanceList { total: number; limit: number; offset: number; items: AttendanceRow[] }
