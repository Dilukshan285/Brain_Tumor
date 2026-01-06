import React from 'react';
import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import Header from './components/Header';
import HomePage from './pages/HomePage';
import SingleAnalysis from './pages/SingleAnalysis';
import BatchAnalysis from './pages/BatchAnalysis';
import Analytics from './pages/Analytics';
import XAIComparison from './pages/XAIComparison';
import EnsembleAnalysis from './pages/EnsembleAnalysis';
import FederatedLearning from './pages/FederatedLearning';

function App() {
  return (
    <Router>
      <div className="min-h-screen">
        <Header />
        <Routes>
          <Route path="/" element={<HomePage />} />
          <Route path="/single" element={<SingleAnalysis />} />
          <Route path="/batch" element={<BatchAnalysis />} />
          <Route path="/analytics" element={<Analytics />} />
          <Route path="/xai-comparison" element={<XAIComparison />} />
          <Route path="/ensemble" element={<EnsembleAnalysis />} />
          <Route path="/federated" element={<FederatedLearning />} />
        </Routes>
      </div>
    </Router>
  );
}

export default App;
