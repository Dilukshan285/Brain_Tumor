import React, { useState } from 'react';
import { ArrowLeft, Upload, Sparkles, Zap, Eye, Grid3X3, TrendingUp, Activity, Trophy } from 'lucide-react';
import { useNavigate } from 'react-router-dom';

const XAIComparison = () => {
  const navigate = useNavigate();
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [selectedMethod, setSelectedMethod] = useState('gradcam');
  const [useEnsemble, setUseEnsemble] = useState(false);

  const xaiMethods = {
    gradcam: {
      name: 'Grad-CAM',
      icon: Eye,
      description: 'Gradient-weighted Class Activation Mapping - Classic method',
      color: 'text-blue-500'
    },
    'gradcam++': {
      name: 'Grad-CAM++',
      icon: TrendingUp,
      description: 'Improved localization and accuracy over Grad-CAM',
      color: 'text-purple-500'
    },
    scorecam: {
      name: 'Score-CAM',
      icon: Zap,
      description: 'Gradient-free, more reliable and accurate',
      color: 'text-green-500'
    },
    eigencam: {
      name: 'Eigen-CAM',
      icon: Activity,
      description: 'Principal Component Analysis based method',
      color: 'text-orange-500'
    },
    layercam: {
      name: 'Layer-CAM',
      icon: Grid3X3,
      description: 'Multi-layer visualization for better details',
      color: 'text-pink-500'
    },
    xgradcam: {
      name: 'XGrad-CAM',
      icon: Sparkles,
      description: 'Axiom-based method with better explanations',
      color: 'text-indigo-500'
    }
  };

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
      setResult(null);
    }
  };

  const handleCompareAll = async () => {
    if (!selectedFile) return;

    setLoading(true);
    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      const endpoint = useEnsemble ? '/api/ensemble-xai' : '/api/compare-xai';
      const response = await fetch(`http://localhost:5000${endpoint}`, {
        method: 'POST',
        body: formData,
      });

      const data = await response.json();
      if (data.success) {
        console.log('XAI Comparison Response:', data);
        console.log('XAI Visualizations:', data.xai_visualizations);
        console.log('Number of visualizations:', Object.keys(data.xai_visualizations || {}).length);
        setResult(data);
      } else {
        alert('Error: ' + data.error);
      }
    } catch (error) {
      console.error('Error:', error);
      alert('Failed to compare XAI methods');
    } finally {
      setLoading(false);
    }
  };

  const getConfidenceColor = (confidence) => {
    if (confidence >= 0.9) return 'text-green-600';
    if (confidence >= 0.7) return 'text-yellow-600';
    return 'text-red-600';
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-purple-50 via-white to-blue-50 py-8 px-4">
      <div className="max-w-7xl mx-auto">
        {/* Header */}
        <div className="mb-8">
          <button
            onClick={() => navigate('/')}
            className="flex items-center gap-2 text-gray-600 hover:text-gray-900 mb-4 transition-colors"
          >
            <ArrowLeft size={20} />
            <span>Back to Home</span>
          </button>

          <div className="bg-white rounded-2xl shadow-lg p-8 border border-purple-100">
            <div className="flex items-center gap-3 mb-4">
              <div className="p-3 bg-gradient-to-br from-purple-500 to-blue-500 rounded-xl">
                <Grid3X3 className="text-white" size={28} />
              </div>
              <div>
                <h1 className="text-3xl font-bold bg-gradient-to-r from-purple-600 to-blue-600 bg-clip-text text-transparent">
                  Advanced XAI Comparison
                </h1>
                <p className="text-gray-600 mt-1">
                  Compare 6 different Explainable AI visualization methods
                </p>
              </div>
            </div>

            {/* Method Info Cards */}
            <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3 mt-6">
              {Object.entries(xaiMethods).map(([key, method]) => {
                const Icon = method.icon;
                return (
                  <div
                    key={key}
                    className={`p-3 rounded-xl border-2 ${
                      selectedMethod === key
                        ? 'border-purple-500 bg-purple-50'
                        : 'border-gray-200 bg-white'
                    } hover:border-purple-300 transition-all cursor-pointer`}
                    onClick={() => setSelectedMethod(key)}
                  >
                    <Icon className={`${method.color} mb-2`} size={20} />
                    <p className="font-semibold text-xs text-gray-800">{method.name}</p>
                  </div>
                );
              })}
            </div>
          </div>
        </div>

        {/* Upload Section */}
        <div className="bg-white rounded-2xl shadow-lg p-8 border border-purple-100 mb-8">
          <h2 className="text-xl font-bold text-gray-800 mb-4">Upload Brain MRI Scan</h2>
          
          {/* Ensemble Toggle */}
          <div className="mb-6 bg-gradient-to-r from-yellow-50 to-orange-50 border-2 border-yellow-200 rounded-xl p-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-3">
                <div className="p-2 bg-gradient-to-r from-yellow-500 to-orange-500 rounded-lg">
                  <Trophy className="text-white" size={20} />
                </div>
                <div>
                  <h3 className="font-bold text-gray-800">🏆 Ensemble Mode</h3>
                  <p className="text-xs text-gray-600">Use 4 AI models for XAI visualization</p>
                </div>
              </div>
              <label className="relative inline-flex items-center cursor-pointer">
                <input
                  type="checkbox"
                  checked={useEnsemble}
                  onChange={(e) => setUseEnsemble(e.target.checked)}
                  className="sr-only peer"
                />
                <div className="w-11 h-6 bg-gray-300 peer-focus:outline-none peer-focus:ring-4 peer-focus:ring-yellow-300 rounded-full peer peer-checked:after:translate-x-full rtl:peer-checked:after:-translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:start-[2px] after:bg-white after:border-gray-300 after:border after:rounded-full after:h-5 after:w-5 after:transition-all peer-checked:bg-gradient-to-r peer-checked:from-yellow-500 peer-checked:to-orange-500"></div>
              </label>
            </div>
          </div>
          
          <div className="flex flex-col md:flex-row gap-6">
            <div className="flex-1">
              <label className="flex flex-col items-center justify-center w-full h-64 border-2 border-dashed border-purple-300 rounded-xl cursor-pointer hover:border-purple-500 transition-all bg-purple-50/50 hover:bg-purple-50">
                <div className="flex flex-col items-center justify-center pt-5 pb-6">
                  <Upload className="w-12 h-12 mb-3 text-purple-500" />
                  <p className="mb-2 text-sm text-gray-700 font-medium">
                    Click to upload MRI scan
                  </p>
                  <p className="text-xs text-gray-500">PNG, JPG (MAX. 10MB)</p>
                </div>
                <input
                  type="file"
                  className="hidden"
                  accept="image/*"
                  onChange={handleFileChange}
                />
              </label>
            </div>

            {previewUrl && (
              <div className="flex-1">
                <div className="relative h-64 rounded-xl overflow-hidden border-2 border-gray-200">
                  <img
                    src={previewUrl}
                    alt="Preview"
                    className="w-full h-full object-contain bg-gray-50"
                  />
                </div>
                <button
                  onClick={handleCompareAll}
                  disabled={loading}
                  className={`w-full mt-4 ${useEnsemble ? 'bg-gradient-to-r from-yellow-600 to-orange-600 hover:from-yellow-700 hover:to-orange-700' : 'bg-gradient-to-r from-purple-600 to-blue-600 hover:from-purple-700 hover:to-blue-700'} text-white py-3 px-6 rounded-xl font-semibold transition-all disabled:opacity-50 disabled:cursor-not-allowed shadow-lg`}
                >
                  {loading ? (
                    <span className="flex items-center justify-center gap-2">
                      <div className="animate-spin rounded-full h-5 w-5 border-b-2 border-white"></div>
                      {useEnsemble ? 'Generating with Ensemble...' : 'Generating Visualizations...'}
                    </span>
                  ) : (
                    <span className="flex items-center justify-center gap-2">
                      {useEnsemble ? <Trophy size={20} /> : <Sparkles size={20} />}
                      {useEnsemble ? 'Compare All (Ensemble)' : 'Compare All Methods'}
                    </span>
                  )}
                </button>
              </div>
            )}
          </div>
        </div>

        {/* Results Section */}
        {result && (
          <div className="space-y-6">
            {/* Ensemble Badge if used */}
            {useEnsemble && result.ensemble && (
              <div className="bg-gradient-to-r from-yellow-500 to-orange-500 rounded-2xl shadow-lg p-6 text-white">
                <div className="flex items-center gap-3 mb-4">
                  <Trophy size={28} />
                  <h3 className="text-2xl font-bold">🏆 Ensemble XAI Analysis ({result.models_used || 4}/4 Models)</h3>
                </div>
                <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                  {result.individual_models && Object.entries(result.individual_models).map(([modelName, modelData]) => (
                    <div key={modelName} className="bg-white/20 backdrop-blur-sm rounded-lg p-3">
                      <p className="text-xs text-yellow-100 mb-1">{modelName}</p>
                      <p className="font-bold text-lg">{(modelData.confidence * 100).toFixed(1)}%</p>
                      <p className="text-sm capitalize">{modelData.predicted_class}</p>
                    </div>
                  ))}
                </div>
              </div>
            )}
            
            {/* Prediction Result */}
            <div className={`${useEnsemble ? 'bg-gradient-to-r from-yellow-500 to-orange-500' : 'bg-gradient-to-r from-purple-500 to-blue-500'} rounded-2xl shadow-lg p-6 text-white`}>
              <h3 className="text-xl font-bold mb-2">
                {useEnsemble ? 'Ensemble Prediction Result' : 'Prediction Result'}
              </h3>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                <div>
                  <p className={`${useEnsemble ? 'text-yellow-100' : 'text-purple-100'} text-sm`}>Diagnosis</p>
                  <p className="text-2xl font-bold">
                    {useEnsemble && result.ensemble ? result.ensemble.predicted_class : result.predicted_class}
                  </p>
                </div>
                <div>
                  <p className={`${useEnsemble ? 'text-yellow-100' : 'text-purple-100'} text-sm`}>Confidence</p>
                  <p className="text-2xl font-bold">
                    {useEnsemble && result.ensemble 
                      ? (result.ensemble.confidence * 100).toFixed(2) 
                      : (result.confidence * 100).toFixed(2)}%
                  </p>
                </div>
                <div>
                  <p className={`${useEnsemble ? 'text-yellow-100' : 'text-purple-100'} text-sm`}>Processing Time</p>
                  <p className="text-2xl font-bold">{result.processing_time}</p>
                </div>
              </div>
            </div>

            {/* XAI Visualizations Grid */}
            <div className="bg-white rounded-2xl shadow-lg p-8 border border-purple-100">
              <h3 className="text-2xl font-bold text-gray-800 mb-6">
                XAI Method Comparison
              </h3>

              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
                {/* Original Image */}
                <div className="bg-gradient-to-br from-gray-50 to-gray-100 rounded-xl p-4 border-2 border-gray-300">
                  <h4 className="font-bold text-gray-800 mb-3 flex items-center gap-2">
                    <Eye size={18} className="text-gray-600" />
                    Original Scan
                  </h4>
                  <div className="relative aspect-square rounded-lg overflow-hidden bg-white">
                    <img
                      src={result.original_image}
                      alt="Original"
                      className="w-full h-full object-contain"
                    />
                  </div>
                  <p className="text-xs text-gray-500 mt-2">{result.filename}</p>
                </div>

                {/* XAI Methods */}
                {Object.entries(result.xai_visualizations).map(([method, imageData]) => {
                  const methodInfo = xaiMethods[method];
                  if (!methodInfo || !imageData) return null;

                  const Icon = methodInfo.icon;

                  return (
                    <div
                      key={method}
                      className="bg-gradient-to-br from-purple-50 to-blue-50 rounded-xl p-4 border-2 border-purple-200 hover:border-purple-400 transition-all"
                    >
                      <h4 className={`font-bold mb-3 flex items-center gap-2 ${methodInfo.color}`}>
                        <Icon size={18} />
                        {methodInfo.name}
                      </h4>
                      <div className="relative aspect-square rounded-lg overflow-hidden bg-white mb-2">
                        <img
                          src={imageData}
                          alt={methodInfo.name}
                          className="w-full h-full object-contain"
                        />
                      </div>
                      <p className="text-xs text-gray-600">{methodInfo.description}</p>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Method Details */}
            <div className="bg-white rounded-2xl shadow-lg p-8 border border-purple-100">
              <h3 className="text-xl font-bold text-gray-800 mb-4">
                Understanding the Methods
              </h3>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {Object.entries(xaiMethods).map(([key, method]) => {
                  const Icon = method.icon;
                  return (
                    <div key={key} className="flex gap-3 p-4 bg-gray-50 rounded-lg">
                      <Icon className={`${method.color} flex-shrink-0`} size={24} />
                      <div>
                        <h4 className="font-bold text-gray-800">{method.name}</h4>
                        <p className="text-sm text-gray-600">{method.description}</p>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

export default XAIComparison;
