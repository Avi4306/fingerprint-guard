// Mirrors the backend response models in backend/app/schemas/schemas.py.

export type Role = "viewer" | "investigator" | "admin";

export interface User {
  id: string;
  username: string;
  role: Role;
  is_active: boolean;
}

export interface LoginResponse {
  access_token: string;
  token_type: string;
  expires_at: string;
  user: User;
}

export interface ImageRecord {
  id: string;
  title: string;
  description: string;
  tags: string[];
  original_filename: string;
  mime_type: string;
  width: number;
  height: number;
  size_bytes: number;
  sha256: string;
  created_at: string;
}

export interface Recipient {
  id: string;
  display_name: string;
  email: string | null;
  reference: string;
  notes: string;
  created_at: string;
  copy_count: number;
}

export interface FingerprintCopy {
  id: string;
  source_id: string;
  source_title: string;
  recipient_id: string;
  recipient_name: string;
  recipient_reference: string;
  status: string;
  scheme: string;
  payload_length: number;
  psnr_db: number | null;
  embedding_visuals: {
    threshold: number;
    amplification: number;
    note: string;
    images: Record<string, string>;
  };
  created_at: string;
}

export interface EmbedResponse {
  source_id: string;
  created_count: number;
  skipped_count: number;
  results: {
    recipient_id: string;
    recipient_name: string;
    created: boolean;
    fingerprint: FingerprintCopy;
    reason: string | null;
  }[];
}

export interface DashboardData {
  stats: {
    total_images: number;
    total_recipients: number;
    total_copies: number;
    total_investigations: number;
    successful_detections: number;
  };
  recent_activity: {
    id: number;
    action: string;
    entity_type: string;
    entity_id: string;
    summary: string;
    created_at: string;
  }[];
}

export interface ModelStatus {
  kind: "untrained" | "local" | "pretrained" | string;
  usable: boolean;
  engine: string;
  checkpoint_path: string;
  message_bits: number | null;
  train_steps: number | null;
  val_ber: number | null;
  provenance: string | null;
  source: string | null;
  sha256_verified: boolean;
  notes: string[];
  device: string | null;
  torch_available: boolean;
}

export interface Attack {
  name: string;
  label: string;
  description: string;
  level_unit: string;
  levels: number[];
  geometry_preserved: boolean;
}

export interface LevelResult {
  level: number;
  label: string;
  trials: number;
  valid_trials: number;
  mean_ber: number | null;
  recovery_rate: number;
  detection_rate: number;
  mean_confidence: number | null;
  direct_valid_trials: number;
  direct_mean_ber: number | null;
  direct_recovery_rate: number | null;
  direct_detection_rate: number | null;
  direct_mean_confidence: number | null;
  mean_psnr_db: number | null;
  mean_runtime_ms: number;
  errors: number;
  direct_errors: number;
  alignment_failures: number;
  extraction_failures: number;
  payload_mismatches: number;
}

export interface AttackResult {
  name: string;
  label: string;
  geometry_preserved: boolean;
  levels: LevelResult[];
}

export interface RobustnessReport {
  copy_id: string;
  source_id: string;
  engine: string;
  payload_bits: number;
  trials: number;
  detection_threshold: number;
  runtime_ms: number;
  estimated_pixel_work: number;
  baseline_ber: number | null;
  baseline_detected: boolean | null;
  baseline_failure_stage: string | null;
  unmarked_original_ber: number | null;
  unmarked_failure_stage: string | null;
  false_positive: boolean | null;
  false_attribution_rate: number | null;
  other_copies_tested: number;
  other_copy_extraction_failures: number;
  valid_attack_trials: number;
  alignment_successes: number;
  alignment_failures: number;
  extraction_failures: number;
  payload_mismatches: number;
  overall_recovery_rate: number;
  overall_detection_rate: number;
  mean_ber: number | null;
  attacks: AttackResult[];
}

export interface CollusionReport {
  source_id: string;
  engine: string;
  mode: string;
  colluder_count: number;
  detected_count: number;
  results: {
    copy_id: string;
    recipient_reference: string;
    ber: number;
    confidence: number;
    detected: boolean;
  }[];
  note: string;
}

export interface InvestigationSummary {
  id: string;
  created_at: string;
  filename: string;
  verdict: string;
  confidence: number;
  source_id: string | null;
  copy_id: string | null;
  sources_evaluated: number;
  engine: string;
}

export interface VisualSourceMatch {
  source_id: string;
  source_title: string;
  similarity: number;
  selected?: boolean;
  inliers?: number;
}

export interface InvestigationDetail extends InvestigationSummary {
  file_sha256: string;
  width: number;
  height: number;
  created_by: string | null;
  result: {
    visual_evidence?: VisualEvidence;
    ai_visual_retrieval?: {
      status: string;
      model?: string;
      primary_method?: string | null;
      methods?: Record<string, VisualSourceMatch[]>;
      thresholds?: Record<string, number>;
      threshold_calibrated?: Record<string, boolean>;
      score_types?: Record<string, string>;
      errors?: Record<string, string>;
      note?: string;
      reason?: string;
      matches?: VisualSourceMatch[];
    };
    disclaimer?: string;
    requires_review?: boolean;
    reason?: string;
    reasons?: string[];
    matched_copy?: {
      copy_id: string;
      source_title: string;
      recipient_name: string;
      recipient_reference: string;
      scheme: string;
      created_at: string;
    } | null;
    sources?: unknown[];
    [key: string]: unknown;
  };
}
export interface VisualEvidence {
  status: string;
  reason?: string;
  images: Record<string, {
    storage_key: string;
  }>;
}
