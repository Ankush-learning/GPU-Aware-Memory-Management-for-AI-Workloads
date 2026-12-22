import React, { useEffect, useState } from 'react';
import { BrowserRouter, Route, Routes } from 'react-router-dom';
import { Layout } from './components/Layout';
import { fetchEnvironment } from './services/api';
import { GpuOverviewPage } from './pages/GpuOverviewPage';
import { ExperimentLabPage } from './pages/ExperimentLabPage';
import { MemoryVisualizerPage } from './pages/MemoryVisualizerPage';
import { AllocatorComparisonPage } from './pages/AllocatorComparisonPage';
import { TrainingBenchmarksPage } from './pages/TrainingBenchmarksPage';
import { HistoryReportsPage } from './pages/HistoryReportsPage';
import { AdaptivePredictionPage } from './pages/AdaptivePredictionPage';

export function App() {
  const [readinessLabel, setReadinessLabel] = useState<string | undefined>(undefined);
  const [gpuModel, setGpuModel] = useState<string | null | undefined>(undefined);

  useEffect(() => {
    let active = true;
    const loadEnv = () => {
      fetchEnvironment()
        .then((env) => {
          if (!active) return;
          setReadinessLabel(env.readiness.status_label);
          setGpuModel(env.gpu_model);
        })
        .catch(() => {
          if (!active) return;
          setReadinessLabel('Backend Offline');
          setGpuModel(null);
          setTimeout(loadEnv, 3000);
        });
    };
    loadEnv();
    return () => {
      active = false;
    };
  }, []);

  return (
    <BrowserRouter>
      <Layout readinessLabel={readinessLabel} gpuModel={gpuModel}>
        <Routes>
          <Route path="/" element={<GpuOverviewPage />} />
          <Route path="/experiments" element={<ExperimentLabPage />} />
          <Route path="/visualizer" element={<MemoryVisualizerPage />} />
          <Route path="/adaptive" element={<AdaptivePredictionPage />} />
          <Route path="/comparison" element={<AllocatorComparisonPage />} />
          <Route path="/training" element={<TrainingBenchmarksPage />} />
          <Route path="/history" element={<HistoryReportsPage />} />
        </Routes>
      </Layout>
    </BrowserRouter>
  );
}

export default App;
