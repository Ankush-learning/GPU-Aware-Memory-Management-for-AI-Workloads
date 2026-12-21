import React, { useEffect, useState } from 'react';
import { BrowserRouter, Route, Routes } from 'react-router-dom';
import { Layout } from './components/Layout';
import { fetchEnvironment } from './services/api';
import { GpuOverviewPage } from './pages/GpuOverviewPage';
import { MemoryExplorerPage } from './pages/MemoryExplorerPage';
import { WorkloadIntelligencePage } from './pages/WorkloadIntelligencePage';
import { AdaptivePolicyLabPage } from './pages/AdaptivePolicyLabPage';
import { AllocatorComparisonPage } from './pages/AllocatorComparisonPage';
import { ExperimentLabPage } from './pages/ExperimentLabPage';
import { HistoryReportsPage } from './pages/HistoryReportsPage';

export function App() {
  const [readinessLabel, setReadinessLabel] = useState<string | undefined>(undefined);
  const [gpuModel, setGpuModel] = useState<string | null | undefined>(undefined);

  useEffect(() => {
    fetchEnvironment()
      .then((env) => {
        setReadinessLabel(env.readiness.status_label);
        setGpuModel(env.gpu_model);
      })
      .catch(() => {
        setReadinessLabel('Backend Offline');
      });
  }, []);

  return (
    <BrowserRouter>
      <Layout readinessLabel={readinessLabel} gpuModel={gpuModel}>
        <Routes>
          <Route path="/" element={<GpuOverviewPage />} />
          <Route path="/explorer" element={<MemoryExplorerPage />} />
          <Route path="/workload" element={<WorkloadIntelligencePage />} />
          <Route path="/policy" element={<AdaptivePolicyLabPage />} />
          <Route path="/comparison" element={<AllocatorComparisonPage />} />
          <Route path="/experiments" element={<ExperimentLabPage />} />
          <Route path="/history" element={<HistoryReportsPage />} />
        </Routes>
      </Layout>
    </BrowserRouter>
  );
}

export default App;
