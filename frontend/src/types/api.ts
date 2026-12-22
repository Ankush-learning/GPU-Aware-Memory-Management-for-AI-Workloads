export type AllocatorName = 'pytorch_native' | 'gpu_aware_static' | 'gpu_aware_adaptive';
export type ExperimentType = 'allocation' | 'fragmentation' | 'reuse' | 'concurrent' | 'training' | 'adaptive';
export type ExperimentStatus = 'Queued' | 'Running' | 'Completed' | 'Failed' | 'Cancelled';

export interface EnvironmentDetection {
  timestamp_utc: string;
  os_name: string;
  os_release: string;
  python_version: string;
  python_bits: number;
  gpu_manufacturer: string | null;
  gpu_model: string | null;
  vram_total_mib: number | null;
  vram_used_mib: number | null;
  vram_free_mib: number | null;
  gpu_utilization_pct: number | null;
  memory_utilization_pct: number | null;
  temperature_c: number | null;
  driver_version: string | null;
  cuda_runtime_available: boolean;
  pytorch_version: string | null;
  pytorch_cuda_version: string | null;
  cmake_available: boolean;
  cmake_version: string | null;
  allocator_dll_available: boolean;
  allocator_dll_path: string | null;
  package_installed: boolean;
  package_version: string | null;
  readiness: {
    ready_for_pytorch_native: boolean;
    ready_for_all_allocators: boolean;
    missing_requirements: string[];
    status_label: string;
  };
}

export interface GpuInfo {
  gpu_available: boolean;
  manufacturer: string | null;
  model: string | null;
  vram_total_mib: number | null;
  driver_version: string | null;
  driver_max_cuda_version: string | null;
  driver_model: string | null;
  compute_capability: string | null;
  pci_bus_id: string | null;
  multi_processor_count: number | null;
  cuda_runtime_available: boolean;
  pytorch_version: string | null;
  pytorch_cuda_version: string | null;
  unavailable_reason: string | null;
}

export interface GpuMetrics {
  timestamp_utc: string;
  gpu_available: boolean;
  gpu_utilization_pct: number | null;
  memory_utilization_pct: number | null;
  vram_total_mib: number | null;
  vram_used_mib: number | null;
  vram_free_mib: number | null;
  temperature_c: number | null;
  power_draw_w: number | null;
  power_limit_w: number | null;
  metric_source: string;
  unavailable_fields: string[];
}

export interface AllocatorStatus {
  name: AllocatorName;
  display_name: string;
  available: boolean;
  library_path: string | null;
  description: string;
  requires_compiled_dll: boolean;
  limitations: string[];
}

export interface CatalogParameter {
  name: string;
  label: string;
  type: 'multi_select' | 'multi_select_int' | 'int';
  options?: (string | number)[];
  min?: number;
  max?: number;
  default: unknown;
}

export interface ExperimentCatalogItem {
  experiment_type: ExperimentType;
  name: string;
  description: string;
  script: string;
  parameters: CatalogParameter[];
}

export interface ExperimentSummary {
  experiment_id: string;
  experiment_type: ExperimentType;
  allocators: AllocatorName[];
  parameters: Record<string, unknown>;
  status: ExperimentStatus;
  created_at_utc: string;
  started_at_utc: string | null;
  ended_at_utc: string | null;
  duration_seconds: number | null;
  exit_code: number | null;
  error_message: string | null;
  label: string | null;
  result_dir: string;
  has_results: boolean;
}

export interface ExperimentDetail extends ExperimentSummary {
  metadata: Record<string, unknown>;
  stdout_tail: string;
  stderr_tail: string;
  result_files: string[];
}

export interface AnalyticsCategory {
  category: string;
  source_experiment_id: string;
  source_file: string;
  is_baseline: boolean;
  rows: Record<string, unknown>[];
  metadata: Record<string, unknown>;
}

export interface ComparisonData {
  sources: Record<string, string>;
  allocation: Record<string, unknown>[];
  fragmentation: Record<string, unknown>[];
  reuse: Record<string, unknown>[];
  concurrent: Record<string, unknown>[];
  training: Record<string, unknown>[];
  findings: {
    gpu_aware_advantages: string[];
    pytorch_native_advantages: string[];
    naive_cuda_bottlenecks: string[];
    trade_offs: string[];
    limitations: string[];
  };
}
