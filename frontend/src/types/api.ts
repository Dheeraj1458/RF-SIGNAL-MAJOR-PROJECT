// Mirrors backend/app/schemas/*.py

export interface HealthResponse {
  status: string;
  version: string;
  database: boolean;
  tensorflow: boolean;
}

export interface ModulationClass {
  index: number;
  name: string;
  type: "digital" | "analog";
  family: string;
  description: string;
}

export interface PredictionRow {
  id: number;
  created_at: string;
  model_id: number | null;
  model_name: string;
  source: "dataset" | "upload";
  dataset_id: number | null;
  sample_index: number | null;
  split_subset: string | null;
  filename: string | null;
  n_samples: number | null;
  n_windows: number | null;
  snr_db: number | null;
  true_class: string | null;
  correct: boolean | null;
  predicted_class: string;
  confidence: number;
  calibrated_confidence: number | null;
  entropy_normalized: number;
  margin: number;
  mutual_information: number | null;
  mc_passes: number | null;
  reliability_level: "high" | "moderate" | "low" | "unavailable";
  calibration_id: number | null;
  top3: { class: string; probability: number }[];
}

export interface RunDetail {
  run_id: number;
  run_label: string;
  timestamp: string | null;
  model: {
    id: number | null;
    name: string;
    status: string | null;
    stored_test_evaluation: Record<string, number | null> | null;
  };
  input: Record<string, unknown> & {
    source: "dataset" | "upload";
    snr_db: number | null;
    n_samples: number | null;
    filename: string | null;
    sample_index: number | null;
  };
  ground_truth: { true_class: string; correct: boolean | null } | null;
  prediction: {
    predicted_class: string;
    raw_confidence: number;
    calibrated_confidence: number | null;
    top3: { class: string; probability: number }[];
    probabilities: { class: string; probability: number }[] | null;
    calibrated_probabilities: number[] | null;
  };
  reliability: {
    level: ReliabilityLevel;
    warning: string | null;
    calibrated: boolean | null;
    calibration_id: number | null;
    temperature: number | null;
    thresholds: Thresholds | null;
  };
  uncertainty: {
    entropy_normalized: number;
    top2_margin: number;
    mc_dropout: { passes: number; mutual_information: number; predicted_class_std: number } | null;
  };
}

export interface PredictionPage {
  total: number;
  offset: number;
  items: PredictionRow[];
}

export interface PredictionSummary {
  total: number;
  mean_confidence: number | null;
  mean_calibrated_confidence: number | null;
  by_reliability_level: Record<string, number>;
  by_predicted_class: Record<string, number>;
  labelled: number;
  labelled_correct: number;
}

export interface PackageStatus {
  name: string;
  installed: boolean;
  version: string | null;
}

export interface SystemStatus {
  app_name: string;
  version: string;
  environment: string;
  python_version: string;
  database: { connected: boolean; backend: string; tables: string[] };
  dataset_count: number;
  model_count: number;
  trained_model_count: number;
  calibration_count: number;
  prediction_count: number;
  ml_stack: PackageStatus[];
}

// ------------------------------------------------------------------ datasets
export type DatasetStatus = "generating" | "registered" | "ingesting" | "ready" | "error";

export interface DatasetCreate {
  name: string;
  description?: string | null;
  source?: string | null;
  file_path?: string | null;
  file_format?: string | null;
}

export interface Dataset {
  id: number;
  name: string;
  description: string | null;
  source: string | null;
  file_path: string | null;
  file_format: string | null;
  status: DatasetStatus;
  error_message: string | null;
  num_samples: number | null;
  num_classes: number | null;
  sample_length: number | null;
  snr_min_db: number | null;
  snr_max_db: number | null;
  ingested_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface DatasetFile {
  name: string;
  size_bytes: number;
  extension: string;
  registered: boolean;
}

export interface DatasetStatistics {
  structure: {
    container: string;
    num_keys: number;
    key_format: string;
    value_type: string;
    value_shape: (string | number)[];
    value_dtypes: string[];
    axis_1: string[];
    frames_per_key: { min: number; max: number };
    stacked_shape: number[];
  };
  warnings: string[];
  num_frames: number;
  frame_length: number;
  classes: string[];
  class_counts: Record<string, number>;
  snr_values_db: number[];
  snr_step_db: number | null;
  snr_counts: Record<string, number>;
  counts_matrix: number[][];
  mean_power_matrix: (number | null)[][];
  channel_stats: { I: { mean: number; std: number }; Q: { mean: number; std: number } };
  exact_duplicate_frames: number;
  not_in_file: string[];
  file: { name: string; size_bytes: number; sha256: string };
}

export interface SampleRef {
  index: number;
  modulation: string;
  snr_db: number;
}

export interface SampleList {
  total: number;
  offset: number;
  items: SampleRef[];
}

export type SplitStrategy = "stratified_random" | "stratified_contiguous";

export interface SplitCreate {
  name?: string;
  strategy: SplitStrategy;
  seed: number;
  train_ratio: number;
  val_ratio: number;
  test_ratio: number;
}

export interface DataSplit {
  id: number;
  dataset_id: number;
  name: string;
  strategy: SplitStrategy;
  seed: number;
  train_ratio: number;
  val_ratio: number;
  test_ratio: number;
  train_count: number;
  val_count: number;
  test_count: number;
  leakage_report: {
    index_overlap: Record<string, number>;
    duplicate_frames_across_splits: Record<string, number>;
    covers_all_frames: boolean;
    passed: boolean;
  };
  normalization_stats: {
    method: string;
    fitted_on: string;
    n_frames: number;
    mean: { I: number; Q: number };
    std: { I: number; Q: number };
  };
  created_at: string;
}

// ------------------------------------------------------------------ signals
export type Normalization = "none" | "unit_energy" | "max_abs";

export interface SignalAnalysis {
  length: number;
  normalization: Normalization;
  i: number[];
  q: number[];
  amplitude: number[];
  phase: number[];
  psd: { freqs: number[]; power_db: (number | null)[]; nperseg: number };
  spectrogram: { freqs: number[]; times: number[]; power_db: (number | null)[][]; nperseg: number };
  stats: {
    length: number;
    mean_power: number;
    peak_power: number;
    rms_amplitude: number;
    papr_db: number | null;
    i_mean: number;
    q_mean: number;
    i_std: number;
    q_std: number;
  };
}

export interface SampleAnalysis {
  dataset_id: number;
  index: number;
  modulation: string;
  snr_db: number;
  analysis: SignalAnalysis;
}

export interface UploadAnalysis {
  filename: string;
  layout: string;
  analysis: SignalAnalysis;
}

export interface UploadFormat {
  extensions: string[];
  max_bytes: number;
  min_samples: number;
  max_samples: number;
  layouts: Record<string, string[]>;
  notes: string[];
}

// ------------------------------------------------------------------ models
export type ModelStatus = "untrained" | "queued" | "training" | "trained" | "failed" | "cancelled";

export interface TrainConfig {
  epochs: number;
  batch_size: number;
  learning_rate: number;
  patience: number;
  dropout: number;
  seed: number;
  normalization: Normalization;
}

export interface TrainRequest extends Partial<TrainConfig> {
  dataset_id: number;
  split_id: number;
  name?: string;
}

export interface ModelSummary {
  test_accuracy: number;
  test_top3_accuracy: number;
  test_macro_precision: number;
  test_macro_recall: number;
  test_macro_f1: number;
  best_val_loss: number | null;
  best_val_accuracy: number | null;
  epochs_run: number;
  test_samples: number;
}

export interface ModelRecord {
  id: number;
  name: string;
  architecture: string;
  version: string;
  status: ModelStatus;
  file_path: string | null;
  notes: string | null;
  dataset_id: number | null;
  split_id: number | null;
  config: TrainConfig | null;
  progress: { phase: string; epoch?: number; epochs?: number; elapsed_seconds?: number } | null;
  history: Record<string, number[]> | null;
  summary: ModelSummary | null;
  error_message: string | null;
  input_length: number | null;
  num_classes: number | null;
  best_epoch: number | null;
  training_seconds: number | null;
  trained_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface MlRuntime {
  tensorflow_available: boolean;
  tensorflow_version: string | null;
  python_version: string;
  reason: string | null;
  training_in_progress: boolean;
}

export interface EvaluationMetrics {
  num_samples: number;
  classes: string[];
  accuracy: number;
  top3_accuracy: number;
  macro: { precision: number; recall: number; f1: number };
  weighted: { precision: number; recall: number; f1: number };
  per_class: { class: string; precision: number; recall: number; f1: number; support: number }[];
  confusion_matrix: number[][];
  classification_report: Record<string, unknown>;
  snr_values_db: number[];
  snr_accuracy: { snr_db: number; n: number; accuracy: number }[];
  class_snr_accuracy: (number | null)[][];
}

export interface EvaluationRun {
  id: number;
  model_id: number;
  split_id: number | null;
  subset: string;
  metrics: EvaluationMetrics;
  notes: string | null;
  created_at: string;
}

export interface Prediction {
  predicted_class: string;
  predicted_index: number;
  confidence: number;
  top_k: { rank: number; class: string; probability: number }[];
  probabilities: { class: string; probability: number }[];
}

// ------------------------------------------------------------------ reliability
export type ReliabilityLevel = "high" | "moderate" | "low" | "unavailable";

export interface Thresholds {
  confidence_high: number;
  confidence_moderate: number;
  high: ThresholdDetail;
  moderate: ThresholdDetail;
  margin_high: number;
  entropy_low: number;
  mutual_info_low: number;
  selected_on: string;
}

export interface ThresholdDetail {
  threshold: number;
  target_accuracy: number;
  attainable: boolean;
  val_accuracy: number | null;
  val_coverage: number;
}

export interface Reliability {
  raw_confidence: number;
  calibrated_confidence: number | null;
  calibrated_probabilities: number[] | null;
  entropy_normalized: number;
  margin: number;
  calibrated: boolean;
  calibration_id: number | null;
  temperature: number | null;
  level: ReliabilityLevel;
  warning: string | null;
  thresholds: Thresholds | null;
  mc_dropout: {
    passes: number;
    mutual_information: number;
    predictive_entropy: number;
    predicted_class_std: number;
  } | null;
}

export interface ReliabilityBin {
  lower: number;
  upper: number;
  count: number;
  mean_confidence: number | null;
  accuracy: number | null;
}

export interface CalibrationReport {
  n: number;
  accuracy: number;
  mean_confidence: number;
  ece: number;
  mce: number;
  brier: number;
  nll: number;
  bins: ReliabilityBin[];
}

export interface LevelBreakdown {
  count: number;
  fraction: number;
  accuracy: number | null;
}

export interface ConditionGroup {
  n: number;
  accuracy: number | null;
  mean_raw_confidence: number | null;
  mean_calibrated_confidence: number | null;
  mean_entropy: number | null;
  uncertain_fraction: number | null;
  levels: Record<"high" | "moderate" | "low", LevelBreakdown>;
}

export interface Histograms {
  edges: number[];
  correct: number[];
  incorrect: number[];
}

export interface CalibrationRun {
  id: number;
  model_id: number;
  temperature: number;
  config: Record<string, number>;
  thresholds: Thresholds;
  created_at: string;
  metrics: {
    temperature: number;
    temperature_at_bound?: boolean;
    val: { before: CalibrationReport; after: CalibrationReport };
    test: { before: CalibrationReport; after: CalibrationReport };
    analysis: {
      n: number;
      overall: ConditionGroup;
      by_level: Record<"high" | "moderate" | "low", LevelBreakdown>;
      by_snr: (ConditionGroup & { snr_db: number })[];
      by_class: (ConditionGroup & { class: string })[];
      correct_vs_incorrect: Record<
        "correct" | "incorrect",
        { n: number; mean_raw_confidence: number | null; mean_calibrated_confidence: number | null; mean_entropy: number | null; mean_margin: number | null }
      >;
      histograms: {
        edges: number[];
        raw_confidence: Omit<Histograms, "edges">;
        calibrated_confidence: Omit<Histograms, "edges">;
        entropy: Omit<Histograms, "edges">;
      };
    };
    mc_dropout: {
      passes: number;
      n: number;
      mc_accuracy: number;
      deterministic_accuracy: number;
      mean_mutual_information: { correct: number | null; incorrect: number | null };
      mean_predicted_std: { correct: number | null; incorrect: number | null };
      mutual_information_histogram: Histograms;
    } | null;
  };
}

export interface CalibrationRequest {
  n_bins: number;
  target_high_accuracy: number;
  target_moderate_accuracy: number;
  margin_high: number;
  entropy_low: number;
  mutual_info_low: number;
  min_count: number;
  mc_passes: number;
  mc_samples: number;
}

export interface SamplePrediction {
  model_id: number;
  dataset_id: number;
  index: number;
  true_class: string;
  snr_db: number;
  correct: boolean;
  split_subset: "train" | "val" | "test" | null;
  warning: string | null;
  prediction: Prediction;
  reliability: Reliability;
  history_id: number | null;
}

export interface UploadPrediction {
  model_id: number;
  filename: string;
  layout: string;
  n_samples: number;
  n_windows: number;
  discarded_samples: number;
  aggregation: string | null;
  preprocessing: Record<string, unknown>;
  notes: string[];
  prediction: Prediction;
  reliability: Reliability;
  history_id: number | null;
  windows: { window: number; start_sample: number; predicted_class: string; confidence: number }[];
}

// ------------------------------------------------------------------ settings

export type SplitStrategy2 = "stratified_random" | "stratified_contiguous";

export interface AppSettings {
  // core dataset requirements (read-only)
  modulation_classes: string[];
  sample_length: number;
  // dataset & split
  split_strategy: SplitStrategy2;
  split_seed: number;
  train_ratio: number;
  val_ratio: number;
  test_ratio: number;
  // model training
  epochs: number;
  batch_size: number;
  learning_rate: number;
  patience: number;
  dropout: number;
  normalization: Normalization;
  train_seed: number;
  // pipeline: calibration & reliability
  calibration_bins: number;
  target_high_accuracy: number;
  target_moderate_accuracy: number;
  calibration_mc_passes: number;
  calibration_mc_samples: number;
  export_samples_per_cell: number;
  // execution options
  mc_dropout_passes: number;
  segment_long_signals: boolean;
  analysis_normalization: Normalization;
  max_parallel_runs: number;
  // legacy
  confidence_threshold: number;
}

export interface SnrAnalysis {
  model_id: number;
  calibrated: boolean;
  classes: string[] | null;
  class_snr_accuracy: (number | null)[][] | null;
  snr: {
    snr_db: number;
    n: number;
    accuracy: number | null;
    mean_raw_confidence?: number | null;
    mean_calibrated_confidence?: number | null;
    mean_entropy?: number | null;
    uncertain_fraction?: number | null;
    accuracy_by_level?: Record<string, number | null>;
  }[];
}
