import axios from 'axios';
import type {
  AllocatorStatus,
  AnalyticsCategory,
  ComparisonData,
  EnvironmentDetection,
  ExperimentCatalogItem,
  ExperimentDetail,
  ExperimentSummary,
  ExperimentType,
  GpuInfo,
  GpuMetrics,
} from '../types/api';

const api = axios.create({
  baseURL: '',
  timeout: 30000,
});

export const fetchHealth = async () => (await api.get('/api/health')).data;
export const fetchEnvironment = async (): Promise<EnvironmentDetection> =>
  (await api.get('/api/system/environment')).data;
export const runValidation = async () => (await api.get('/api/system/validation')).data;

export const fetchGpuInfo = async (): Promise<GpuInfo> => (await api.get('/api/gpu/info')).data;
export const fetchGpuMetrics = async (): Promise<GpuMetrics> => (await api.get('/api/gpu/metrics')).data;
export const fetchGpuMemory = async () => (await api.get('/api/gpu/memory')).data;

export const fetchAllocators = async (): Promise<AllocatorStatus[]> =>
  (await api.get('/api/allocators')).data;

export const fetchExperimentCatalog = async (): Promise<ExperimentCatalogItem[]> =>
  (await api.get('/api/experiments/catalog')).data;

export const fetchExperiments = async (): Promise<ExperimentSummary[]> =>
  (await api.get('/api/experiments')).data;

export const fetchExperimentDetail = async (id: string): Promise<ExperimentDetail> =>
  (await api.get(`/api/experiments/${id}`)).data;

export const fetchExperimentResults = async (id: string) =>
  (await api.get(`/api/experiments/${id}/results`)).data;

export const runExperiment = async (payload: {
  experiment_type: ExperimentType;
  allocators: string[];
  parameters: Record<string, unknown>;
  label?: string;
}): Promise<ExperimentSummary> => (await api.post('/api/experiments/run', payload)).data;

export const cancelExperiment = async (id: string): Promise<ExperimentSummary> =>
  (await api.post(`/api/experiments/${id}/cancel`)).data;

export const fetchAnalyticsCategory = async (
  category: string,
  experimentId?: string,
): Promise<AnalyticsCategory> =>
  (await api.get(`/api/analytics/${category}`, { params: experimentId ? { experiment_id: experimentId } : {} })).data;

export const fetchComparison = async (params?: Record<string, string>): Promise<ComparisonData> =>
  (await api.get('/api/analytics/comparison', { params })).data;

export const fetchReport = async (experimentId: string) =>
  (await api.get(`/api/reports/${experimentId}`)).data;

export const fetchGraphList = async (): Promise<string[]> =>
  (await api.get('/api/reports/graphs/list')).data;

export const fetchAllocatorBlocks = async () => (await api.get('/api/telemetry/blocks')).data;
export const fetchWorkloadIntelligence = async () => (await api.get('/api/telemetry/workload')).data;
export const fetchAdaptivePolicy = async () => (await api.get('/api/telemetry/policy')).data;
export const updateAdaptivePolicy = async (payload: {
  enable_adaptive: boolean;
  enable_predictive_reclamation: boolean;
  enable_lifetime_awareness: boolean;
  enable_telemetry_logs: boolean;
  pressure_threshold: number;
  retention_threshold: number;
  workload_probe?: string;
}) => (await api.post('/api/telemetry/policy', payload)).data;
export const fetchDecisionLogs = async (limit = 50) =>
  (await api.get('/api/telemetry/decisions', { params: { limit } })).data;
export const fetchAblationAnalytics = async () => (await api.get('/api/analytics/ablation')).data;

export function wsUrl(path: string): string {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${window.location.host}${path}`;
}
