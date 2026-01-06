import React, { useState } from 'react';
import axios from 'axios';
import { Loader, AlertCircle, Sparkles, FileText } from 'lucide-react';
import UploadZone from '../components/UploadZone';
import ResultCard from '../components/ResultCard';
import GradCAMView from '../components/GradCAMView';
import { API_BASE_URL } from '../utils/constants';

const SingleAnalysis = () => {
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [aiReport, setAiReport] = useState(null);
  const [generatingReport, setGeneratingReport] = useState(false);
  const [useEnsemble, setUseEnsemble] = useState(false);

  const handleFileSelect = (files) => {
    setFile(files[0]);
    setResult(null);
    setError(null);
    setAiReport(null);
  };

  const handleRemove = () => {
    setFile(null);
    setResult(null);
    setError(null);
    setAiReport(null);
  };

  const handleAnalyze = async () => {
    if (!file) {
      setError('Please select an image first');
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);
    setAiReport(null);

    const formData = new FormData();
    formData.append('file', file);

    try {
      const endpoint = useEnsemble ? '/api/ensemble-predict' : '/api/predict';
      const response = await axios.post(`${API_BASE_URL}${endpoint}`, formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      });

      setResult(response.data);
    } catch (err) {
      console.error('Analysis error:', err);
      setError(err.response?.data?.error || 'Failed to analyze image. Please try again.');
    } finally {
      setLoading(false);
    }
  };

  const handleGenerateAIReport = async () => {
    if (!result) return;

    setGeneratingReport(true);
    setError(null);

    try {
      // Extract the correct prediction based on whether ensemble was used
      const predicted_class = useEnsemble 
        ? result.ensemble?.predicted_class 
        : result.predicted_class;
      const confidence = useEnsemble 
        ? result.ensemble?.confidence 
        : result.confidence;

      const response = await axios.post(`${API_BASE_URL}/api/generate-ai-report`, {
        predicted_class: predicted_class,
        confidence: confidence,
        filename: file.name
      });

      setAiReport(response.data.report);
    } catch (err) {
      console.error('AI Report error:', err);
      setError(err.response?.data?.error || 'Failed to generate AI report. Make sure Gemini API key is configured.');
    } finally {
      setGeneratingReport(false);
    }
  };

  return (
    <div className="container mx-auto px-6 py-12">
      <div className="max-w-6xl mx-auto">
        <div className="text-center mb-12">
          <h1 className="text-4xl font-bold mb-4 bg-gradient-to-r from-primary to-secondary bg-clip-text text-transparent">
            Single Image Analysis
          </h1>
          <p className="text-gray-600 text-lg">
            Upload a brain MRI scan to get instant AI-powered analysis with Grad-CAM visualization
          </p>
        </div>

        <UploadZone
          onFilesSelect={handleFileSelect}
          files={file ? [file] : []}
          onRemove={handleRemove}
          multiple={false}
        />

        {error && (
          <div className="card bg-red-50 border-l-4 border-red-500 mt-6">
            <div className="flex items-center gap-3">
              <AlertCircle className="text-red-500" size={24} />
              <p className="text-red-800 font-semibold">{error}</p>
            </div>
          </div>
        )}

        {file && !result && (
          <div className="mt-8">
            {/* Ensemble Toggle */}
            <div className="card mb-6 bg-gradient-to-r from-yellow-50 to-orange-50 border-2 border-yellow-200">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-3">
                  <div className="p-3 bg-gradient-to-r from-yellow-500 to-orange-500 rounded-lg">
                    <Sparkles className="text-white" size={24} />
                  </div>
                  <div>
                    <h3 className="font-bold text-gray-800 text-lg">🏆 Ensemble Mode (99%+ Accuracy)</h3>
                    <p className="text-sm text-gray-600">Use 4 AI models together for supreme accuracy</p>
                  </div>
                </div>
                <label className="relative inline-flex items-center cursor-pointer">
                  <input
                    type="checkbox"
                    checked={useEnsemble}
                    onChange={(e) => setUseEnsemble(e.target.checked)}
                    className="sr-only peer"
                  />
                  <div className="w-14 h-7 bg-gray-300 peer-focus:outline-none peer-focus:ring-4 peer-focus:ring-yellow-300 rounded-full peer peer-checked:after:translate-x-full rtl:peer-checked:after:-translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-0.5 after:start-[4px] after:bg-white after:border-gray-300 after:border after:rounded-full after:h-6 after:w-6 after:transition-all peer-checked:bg-gradient-to-r peer-checked:from-yellow-500 peer-checked:to-orange-500"></div>
                </label>
              </div>
            </div>

            <div className="text-center">
              <button
                onClick={handleAnalyze}
                disabled={loading}
                className={`${useEnsemble ? 'bg-gradient-to-r from-yellow-500 to-orange-500 hover:from-yellow-600 hover:to-orange-600' : 'btn-primary'} disabled:opacity-50 disabled:cursor-not-allowed inline-flex items-center gap-3 px-8 py-4 rounded-xl font-bold text-white shadow-lg`}
              >
                {loading ? (
                  <>
                    <Loader className="animate-spin" size={24} />
                    {useEnsemble ? 'Analyzing with 4 Models...' : 'Analyzing with Supreme AI...'}
                  </>
                ) : (
                  <>
                    {useEnsemble ? '🏆 Analyze with Ensemble' : 'Analyze with Grad-CAM'}
                  </>
                )}
              </button>
            </div>
          </div>
        )}

        {result && (
          <div className="mt-12 space-y-8 animate-fadeIn">
            {/* Show Ensemble Badge if used */}
            {useEnsemble && result.ensemble && (
              <div className="card bg-gradient-to-r from-yellow-500 to-orange-500 text-white">
                <div className="flex items-center gap-3 mb-4">
                  <Sparkles size={28} />
                  <h3 className="text-2xl font-bold">🏆 Ensemble Prediction ({result.models_used}/4 Models)</h3>
                </div>
                <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                  {Object.entries(result.individual_models || {}).map(([modelName, modelData]) => (
                    <div key={modelName} className="bg-white/20 backdrop-blur-sm rounded-lg p-3">
                      <p className="text-xs text-yellow-100 mb-1">{modelName}</p>
                      <p className="font-bold text-lg">{(modelData.confidence * 100).toFixed(1)}%</p>
                      <p className="text-sm capitalize">{modelData.predicted_class}</p>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div className="grid md:grid-cols-2 gap-8">
              <ResultCard result={useEnsemble ? result.ensemble : result} />
              
              <div className="space-y-6">
                <div className="card bg-gradient-to-br from-blue-50 to-purple-50">
                  <h3 className="text-xl font-bold mb-4 text-gray-800">Analysis Details</h3>
                  <div className="space-y-3">
                    <div className="flex justify-between items-center">
                      <span className="text-gray-600">Processing Time:</span>
                      <span className="font-semibold text-gray-800">{result.processing_time}</span>
                    </div>
                    <div className="flex justify-between items-center">
                      <span className="text-gray-600">Mode:</span>
                      <span className="font-semibold text-gray-800">
                        {useEnsemble ? '🏆 Ensemble (4 Models)' : 'EfficientNet-B4'}
                      </span>
                    </div>
                    {!useEnsemble && (
                      <>
                        <div className="flex justify-between items-center">
                          <span className="text-gray-600">Parameters:</span>
                          <span className="font-semibold text-gray-800">19.9M</span>
                        </div>
                        <div className="flex justify-between items-center">
                          <span className="text-gray-600">Accuracy:</span>
                          <span className="font-semibold text-green-600">93.06%</span>
                        </div>
                      </>
                    )}
                    {useEnsemble && (
                      <div className="flex justify-between items-center">
                        <span className="text-gray-600">Accuracy:</span>
                        <span className="font-semibold text-green-600">99.24%</span>
                      </div>
                    )}
                  </div>
                </div>

                <button
                  onClick={() => {
                    setFile(null);
                    setResult(null);
                    setError(null);
                    setAiReport(null);
                  }}
                  className="btn-secondary w-full"
                >
                  Analyze Another Image
                </button>

                <button
                  onClick={handleGenerateAIReport}
                  disabled={generatingReport}
                  className="btn-primary w-full disabled:opacity-50 disabled:cursor-not-allowed inline-flex items-center justify-center gap-2"
                >
                  {generatingReport ? (
                    <>
                      <Loader className="animate-spin" size={20} />
                      Generating AI Report...
                    </>
                  ) : (
                    <>
                      <Sparkles size={20} />
                      Generate AI Report (Gemini)
                    </>
                  )}
                </button>
              </div>
            </div>

            {result.gradcam && (
              <GradCAMView
                originalImage={URL.createObjectURL(file)}
                gradcamImage={result.gradcam}
              />
            )}

            {aiReport && (
              <div className="card bg-gradient-to-br from-purple-50 to-pink-50 border-2 border-purple-200 animate-fadeIn">
                <div className="flex items-center gap-3 mb-6">
                  <div className="bg-gradient-to-r from-purple-500 to-pink-500 p-3 rounded-lg">
                    <FileText className="text-white" size={24} />
                  </div>
                  <h3 className="text-2xl font-bold text-gray-800">AI-Generated Medical Report</h3>
                  <div className="bg-purple-100 px-3 py-1 rounded-full">
                    <span className="text-xs font-semibold text-purple-700">Powered by Gemini 2.0 Flash</span>
                  </div>
                </div>
                
                <div className="prose prose-lg max-w-none">
                  <div className="bg-white rounded-lg p-6 shadow-inner">
                    <pre className="whitespace-pre-wrap font-sans text-gray-700 leading-relaxed">
                      {aiReport}
                    </pre>
                  </div>
                </div>

                <div className="mt-6 p-4 bg-yellow-50 border-l-4 border-yellow-400 rounded">
                  <p className="text-sm text-yellow-800">
                    <strong>⚠️ Disclaimer:</strong> This AI-generated report is for informational purposes only and should not replace professional medical advice. Always consult with a qualified healthcare provider for diagnosis and treatment.
                  </p>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};

export default SingleAnalysis;
