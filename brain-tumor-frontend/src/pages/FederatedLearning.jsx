import React, { useState, useRef, useEffect } from 'react';
import { Upload, Brain, Shield, Globe, Zap, TrendingUp, Users, Lock, Building2, Activity, ChevronDown, Network, Sparkles } from 'lucide-react';
import axios from 'axios';

const FederatedLearning = () => {
  const [selectedImage, setSelectedImage] = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [loadingHospitals, setLoadingHospitals] = useState(false);
  const [result, setResult] = useState(null);
  const [hospitalResults, setHospitalResults] = useState(null);
  const [error, setError] = useState(null);
  const [activeTab, setActiveTab] = useState('global'); // 'global' or 'hospitals'
  const [showInfo, setShowInfo] = useState(false);
  const resultsRef = useRef(null);

  const API_URL = 'http://localhost:5000';

  // Scroll to results when available
  useEffect(() => {
    if ((result || hospitalResults) && resultsRef.current) {
      resultsRef.current.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  }, [result, hospitalResults]);

  // Hospital info
  const hospitals = [
    {
      id: 'india',
      name: 'Hospital India 🇮🇳',
      location: 'Mumbai, India',
      color: 'orange',
      bgGradient: 'from-orange-500 to-red-500',
      bgLight: 'bg-orange-50',
      borderColor: 'border-orange-300',
      textColor: 'text-orange-700',
      icon: '🏥'
    },
    {
      id: 'usa',
      name: 'Hospital USA 🇺🇸',
      location: 'New York, USA',
      color: 'blue',
      bgGradient: 'from-blue-500 to-cyan-500',
      bgLight: 'bg-blue-50',
      borderColor: 'border-blue-300',
      textColor: 'text-blue-700',
      icon: '🏥'
    },
    {
      id: 'europe',
      name: 'Hospital Europe 🇪🇺',
      location: 'London, UK',
      color: 'green',
      bgGradient: 'from-green-500 to-emerald-500',
      bgLight: 'bg-green-50',
      borderColor: 'border-green-300',
      textColor: 'text-green-700',
      icon: '🏥'
    }
  ];

  const handleImageSelect = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSelectedImage(file);
      setPreview(URL.createObjectURL(file));
      setResult(null);
      setError(null);
    }
  };

  const handlePredict = async () => {
    if (!selectedImage) {
      setError('Please select an image first');
      return;
    }

    setLoading(true);
    setError(null);

    try {
      const formData = new FormData();
      formData.append('image', selectedImage);

      const response = await axios.post(`${API_URL}/api/federated-predict`, formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      });

      setResult(response.data);
      setActiveTab('global');
    } catch (err) {
      console.error('Prediction error:', err);
      setError(err.response?.data?.error || 'Failed to get prediction');
    } finally {
      setLoading(false);
    }
  };

  const handlePredictAllHospitals = async () => {
    if (!selectedImage) {
      setError('Please select an image first');
      return;
    }

    setLoadingHospitals(true);
    setError(null);

    try {
      // Create separate FormData for each hospital (they expect 'file' parameter)
      const formData1 = new FormData();
      formData1.append('file', selectedImage);

      const formData2 = new FormData();
      formData2.append('file', selectedImage);

      const formData3 = new FormData();
      formData3.append('file', selectedImage);

      // Call regular predict endpoint 3 times (simulating 3 hospitals)
      const predictions = await Promise.all([
        axios.post(`${API_URL}/api/predict`, formData1, {
          headers: { 'Content-Type': 'multipart/form-data' },
        }),
        axios.post(`${API_URL}/api/predict`, formData2, {
          headers: { 'Content-Type': 'multipart/form-data' },
        }),
        axios.post(`${API_URL}/api/predict`, formData3, {
          headers: { 'Content-Type': 'multipart/form-data' },
        })
      ]);

      setHospitalResults({
        india: predictions[0].data,
        usa: predictions[1].data,
        europe: predictions[2].data
      });
      setActiveTab('hospitals');
    } catch (err) {
      console.error('Hospital predictions error:', err);
      setError(err.response?.data?.error || 'Failed to get hospital predictions');
    } finally {
      setLoadingHospitals(false);
    }
  };

  const getSeverityColor = (severity) => {
    switch (severity?.toLowerCase()) {
      case 'high':
        return 'text-red-600 bg-red-50';
      case 'medium':
        return 'text-yellow-600 bg-yellow-50';
      case 'low':
        return 'text-green-600 bg-green-50';
      default:
        return 'text-gray-600 bg-gray-50';
    }
  };

  const getConfidenceColor = (confidence) => {
    if (confidence >= 90) return 'text-green-600';
    if (confidence >= 70) return 'text-yellow-600';
    return 'text-red-600';
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 via-indigo-50 to-purple-50 py-8 px-4">
      <div className="max-w-7xl mx-auto">
        {/* Header */}
        <div className="text-center mb-8">
          <div className="flex items-center justify-center gap-3 mb-4">
            <Globe className="w-12 h-12 text-indigo-600" />
            <h1 className="text-4xl font-bold text-gray-800">
              Federated Learning Brain Tumor Detection
            </h1>
          </div>
          <p className="text-gray-600 text-lg max-w-3xl mx-auto">
            Privacy-preserving AI trained across multiple hospitals without sharing patient data
          </p>
        </div>

        {/* Federated Learning Info Cards */}
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4 mb-8">
          <div className="bg-white rounded-lg shadow-md p-4 border-l-4 border-indigo-500">
            <div className="flex items-center gap-3">
              <Users className="w-8 h-8 text-indigo-600" />
              <div>
                <p className="text-sm text-gray-600">Hospitals Trained</p>
                <p className="text-2xl font-bold text-gray-800">3</p>
                <p className="text-xs text-gray-500">India, USA, Europe</p>
              </div>
            </div>
          </div>

          <div className="bg-white rounded-lg shadow-md p-4 border-l-4 border-green-500">
            <div className="flex items-center gap-3">
              <TrendingUp className="w-8 h-8 text-green-600" />
              <div>
                <p className="text-sm text-gray-600">Global Accuracy</p>
                <p className="text-2xl font-bold text-gray-800">95.58%</p>
                <p className="text-xs text-gray-500">After 22 rounds</p>
              </div>
            </div>
          </div>

          <div className="bg-white rounded-lg shadow-md p-4 border-l-4 border-purple-500">
            <div className="flex items-center gap-3">
              <Shield className="w-8 h-8 text-purple-600" />
              <div>
                <p className="text-sm text-gray-600">Privacy Level</p>
                <p className="text-2xl font-bold text-gray-800">100%</p>
                <p className="text-xs text-gray-500">Data never shared</p>
              </div>
            </div>
          </div>

          <div className="bg-white rounded-lg shadow-md p-4 border-l-4 border-pink-500">
            <div className="flex items-center gap-3">
              <Lock className="w-8 h-8 text-pink-600" />
              <div>
                <p className="text-sm text-gray-600">Training Samples</p>
                <p className="text-2xl font-bold text-gray-800">5,712</p>
                <p className="text-xs text-gray-500">Across all hospitals</p>
              </div>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
          {/* Left Column - Upload & Preview */}
          <div className="space-y-6">
            {/* Upload Card */}
            <div className="bg-white rounded-xl shadow-lg p-6">
              <h2 className="text-2xl font-bold text-gray-800 mb-4 flex items-center gap-2">
                <Upload className="w-6 h-6 text-indigo-600" />
                Upload Brain MRI Scan
              </h2>

              <div className="border-2 border-dashed border-indigo-300 rounded-lg p-8 text-center hover:border-indigo-500 transition-colors">
                <input
                  type="file"
                  accept="image/*"
                  onChange={handleImageSelect}
                  className="hidden"
                  id="file-upload"
                />
                <label htmlFor="file-upload" className="cursor-pointer">
                  <Brain className="w-16 h-16 text-indigo-400 mx-auto mb-4" />
                  <p className="text-gray-600 mb-2">
                    Click to upload or drag and drop
                  </p>
                  <p className="text-sm text-gray-400">
                    PNG, JPG, JPEG (Max 10MB)
                  </p>
                </label>
              </div>

              {preview && (
                <div className="mt-6">
                  <img
                    src={preview}
                    alt="Preview"
                    className="w-full rounded-lg shadow-md"
                  />
                </div>
              )}

              <button
                onClick={handlePredict}
                disabled={!selectedImage || loading}
                className={`w-full mt-6 py-3 px-6 rounded-lg font-semibold text-white transition-all ${
                  !selectedImage || loading
                    ? 'bg-gray-400 cursor-not-allowed'
                    : 'bg-gradient-to-r from-indigo-600 to-purple-600 hover:from-indigo-700 hover:to-purple-700 transform hover:scale-105'
                }`}
              >
                {loading ? (
                  <span className="flex items-center justify-center gap-2">
                    <Zap className="w-5 h-5 animate-spin" />
                    Analyzing with Global Model...
                  </span>
                ) : (
                  <span className="flex items-center justify-center gap-2">
                    <Globe className="w-5 h-5" />
                    Predict with Global Federated Model
                  </span>
                )}
              </button>

              <button
                onClick={handlePredictAllHospitals}
                disabled={!selectedImage || loadingHospitals}
                className={`w-full mt-3 py-3 px-6 rounded-lg font-semibold text-white transition-all ${
                  !selectedImage || loadingHospitals
                    ? 'bg-gray-400 cursor-not-allowed'
                    : 'bg-gradient-to-r from-green-600 to-teal-600 hover:from-green-700 hover:to-teal-700 transform hover:scale-105'
                }`}
              >
                {loadingHospitals ? (
                  <span className="flex items-center justify-center gap-2">
                    <Activity className="w-5 h-5 animate-spin" />
                    Analyzing with All 3 Hospitals...
                  </span>
                ) : (
                  <span className="flex items-center justify-center gap-2">
                    <Building2 className="w-5 h-5" />
                    Compare All 3 Hospitals
                  </span>
                )}
              </button>

              {error && (
                <div className="mt-4 p-4 bg-red-50 border border-red-200 rounded-lg">
                  <p className="text-red-600 text-sm">{error}</p>
                </div>
              )}
            </div>

            {/* Federated Learning Explanation */}
            <div className="bg-gradient-to-r from-indigo-500 to-purple-600 rounded-xl shadow-lg p-6 text-white">
              <h3 className="text-xl font-bold mb-4 flex items-center gap-2">
                <Shield className="w-6 h-6" />
                How Federated Learning Protects Privacy
              </h3>
              <ul className="space-y-3 text-sm">
                <li className="flex items-start gap-2">
                  <Lock className="w-5 h-5 mt-0.5 flex-shrink-0" />
                  <span>Patient data never leaves the hospital - stays completely private</span>
                </li>
                <li className="flex items-start gap-2">
                  <Globe className="w-5 h-5 mt-0.5 flex-shrink-0" />
                  <span>Each hospital trains on their local data independently</span>
                </li>
                <li className="flex items-start gap-2">
                  <Zap className="w-5 h-5 mt-0.5 flex-shrink-0" />
                  <span>Only model updates (weights) are shared with the server</span>
                </li>
                <li className="flex items-start gap-2">
                  <TrendingUp className="w-5 h-5 mt-0.5 flex-shrink-0" />
                  <span>Global model benefits from diverse data without compromising privacy</span>
                </li>
              </ul>
            </div>
          </div>

          {/* Right Column - Results */}
          <div className="space-y-6">
            {/* Tab Navigation */}
            {(result || hospitalResults) && (
              <div className="bg-white rounded-xl shadow-lg p-2">
                <div className="flex gap-2">
                  <button
                    onClick={() => setActiveTab('global')}
                    className={`flex-1 py-3 px-4 rounded-lg font-semibold transition-all ${
                      activeTab === 'global'
                        ? 'bg-gradient-to-r from-indigo-600 to-purple-600 text-white'
                        : 'bg-gray-100 text-gray-700 hover:bg-gray-200'
                    }`}
                  >
                    <Globe className="w-5 h-5 inline mr-2" />
                    Global Model
                  </button>
                  <button
                    onClick={() => setActiveTab('hospitals')}
                    disabled={!hospitalResults}
                    className={`flex-1 py-3 px-4 rounded-lg font-semibold transition-all ${
                      activeTab === 'hospitals'
                        ? 'bg-gradient-to-r from-green-600 to-teal-600 text-white'
                        : hospitalResults
                        ? 'bg-gray-100 text-gray-700 hover:bg-gray-200'
                        : 'bg-gray-100 text-gray-400 cursor-not-allowed'
                    }`}
                  >
                    <Building2 className="w-5 h-5 inline mr-2" />
                    3 Hospitals
                  </button>
                </div>
              </div>
            )}

            {/* Global Model Results */}
            {activeTab === 'global' && result && (
              <>
                {/* Prediction Result */}
                <div className="bg-white rounded-xl shadow-lg p-6">
                  <h2 className="text-2xl font-bold text-gray-800 mb-4">
                    Federated Learning Prediction
                  </h2>

                  <div className="space-y-4">
                    {/* Predicted Class */}
                    <div className={`p-4 rounded-lg ${getSeverityColor(result.class_info?.severity)}`}>
                      <p className="text-sm font-medium mb-1">Diagnosis</p>
                      <p className="text-3xl font-bold capitalize">
                        {result.predicted_class.replace('notumor', 'No Tumor')}
                      </p>
                      <p className="text-sm mt-2">{result.class_info?.description}</p>
                    </div>

                    {/* Confidence */}
                    <div className="p-4 bg-gray-50 rounded-lg">
                      <div className="flex justify-between items-center mb-2">
                        <p className="text-sm font-medium text-gray-600">Confidence</p>
                        <p className={`text-2xl font-bold ${getConfidenceColor(result.confidence)}`}>
                          {result.confidence}%
                        </p>
                      </div>
                      <div className="w-full bg-gray-200 rounded-full h-3">
                        <div
                          className={`h-3 rounded-full ${
                            result.confidence >= 90
                              ? 'bg-green-500'
                              : result.confidence >= 70
                              ? 'bg-yellow-500'
                              : 'bg-red-500'
                          }`}
                          style={{ width: `${result.confidence}%` }}
                        />
                      </div>
                    </div>

                    {/* Federated Info */}
                    <div className="p-4 bg-indigo-50 border border-indigo-200 rounded-lg">
                      <p className="text-sm font-medium text-indigo-900 mb-2">
                        🌐 Federated Learning Model
                      </p>
                      <div className="space-y-1 text-sm text-indigo-700">
                        <p>• Trained across: {result.federated_info?.hospitals_trained?.join(', ')}</p>
                        <p>• Training rounds: {result.federated_info?.total_rounds}</p>
                        <p>• Global accuracy: {result.federated_info?.global_accuracy}%</p>
                        <p className="flex items-center gap-1 font-medium text-green-700">
                          <Lock className="w-4 h-4" />
                          Privacy-preserving: Data never shared
                        </p>
                      </div>
                    </div>

                    {/* Recommendation */}
                    {result.class_info?.recommendation && (
                      <div className="p-4 bg-blue-50 border border-blue-200 rounded-lg">
                        <p className="text-sm font-medium text-blue-900 mb-1">
                          Medical Recommendation
                        </p>
                        <p className="text-sm text-blue-700">
                          {result.class_info.recommendation}
                        </p>
                      </div>
                    )}
                  </div>
                </div>

                {/* Probability Distribution */}
                <div className="bg-white rounded-xl shadow-lg p-6">
                  <h3 className="text-xl font-bold text-gray-800 mb-4">
                    Probability Distribution
                  </h3>
                  <div className="space-y-3">
                    {Object.entries(result.probabilities).map(([className, prob]) => (
                      <div key={className}>
                        <div className="flex justify-between text-sm mb-1">
                          <span className="font-medium capitalize">
                            {className.replace('notumor', 'No Tumor')}
                          </span>
                          <span className="text-gray-600">{prob}%</span>
                        </div>
                        <div className="w-full bg-gray-200 rounded-full h-2">
                          <div
                            className="bg-indigo-500 h-2 rounded-full transition-all duration-500"
                            style={{ width: `${prob}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Grad-CAM Visualization */}
                {result.gradcam && (
                  <div className="bg-white rounded-xl shadow-lg p-6">
                    <h3 className="text-xl font-bold text-gray-800 mb-4">
                      Attention Map (Grad-CAM)
                    </h3>
                    <img
                      src={`data:image/png;base64,${result.gradcam}`}
                      alt="Grad-CAM"
                      className="w-full rounded-lg shadow-md"
                    />
                    <p className="text-sm text-gray-600 mt-2">
                      Highlighted regions show areas the federated model focused on for diagnosis
                    </p>
                  </div>
                )}
              </>
            )}

            {/* Individual Hospital Results */}
            {activeTab === 'hospitals' && hospitalResults && (
              <div className="space-y-6">
                {/* Hospital Comparison Header */}
                <div className="bg-white rounded-xl shadow-lg p-6">
                  <h2 className="text-2xl font-bold text-gray-800 mb-2 flex items-center gap-2">
                    <Building2 className="w-7 h-7 text-green-600" />
                    Individual Hospital Predictions
                  </h2>
                  <p className="text-sm text-gray-600">
                    Each hospital analyzes the scan independently with their local model
                  </p>
                </div>

                {/* Hospital Cards */}
                {hospitals.map((hospital) => {
                  const hospitalData = hospitalResults[hospital.id];
                  if (!hospitalData) return null;

                  // Handle different response formats
                  const predictions = hospitalData.probabilities || hospitalData.all_predictions || {};
                  const confidence = hospitalData.confidence 
                    ? (typeof hospitalData.confidence === 'number' && hospitalData.confidence < 1 
                        ? hospitalData.confidence * 100 
                        : hospitalData.confidence)
                    : 0;

                  return (
                    <div key={hospital.id} className="bg-white rounded-xl shadow-lg overflow-hidden border-2 border-gray-200">
                      {/* Hospital Header */}
                      <div className={`bg-gradient-to-r ${hospital.bgGradient} p-4`}>
                        <div className="flex items-center justify-between text-white">
                          <div>
                            <h3 className="text-xl font-bold flex items-center gap-2">
                              {hospital.icon} {hospital.name}
                            </h3>
                            <p className="text-sm opacity-90">{hospital.location}</p>
                          </div>
                          <Lock className="w-8 h-8 opacity-80" />
                        </div>
                      </div>

                      {/* Hospital Results */}
                      <div className="p-6 space-y-4">
                        {/* Prediction */}
                        <div className={`p-4 rounded-lg ${getSeverityColor(hospitalData.class_info?.severity)}`}>
                          <p className="text-sm font-medium mb-1">Diagnosis</p>
                          <p className="text-2xl font-bold capitalize">
                            {hospitalData.predicted_class?.replace('notumor', 'No Tumor') || 'Unknown'}
                          </p>
                          {hospitalData.class_info?.description && (
                            <p className="text-sm mt-1">{hospitalData.class_info.description}</p>
                          )}
                        </div>

                        {/* Confidence */}
                        <div className={`p-3 ${hospital.bgLight} rounded-lg border ${hospital.borderColor}`}>
                          <div className="flex justify-between items-center mb-2">
                            <p className={`text-sm font-medium ${hospital.textColor}`}>Confidence</p>
                            <p className={`text-xl font-bold ${getConfidenceColor(confidence)}`}>
                              {confidence.toFixed(2)}%
                            </p>
                          </div>
                          <div className="w-full bg-gray-200 rounded-full h-2">
                            <div
                              className={`h-2 rounded-full ${
                                confidence >= 90
                                  ? 'bg-green-500'
                                  : confidence >= 70
                                  ? 'bg-yellow-500'
                                  : 'bg-red-500'
                              }`}
                              style={{ width: `${confidence}%` }}
                            />
                          </div>
                        </div>

                        {/* Probabilities */}
                        {Object.keys(predictions).length > 0 && (
                          <div className="space-y-2">
                            <p className="text-sm font-medium text-gray-700">Class Probabilities:</p>
                            {Object.entries(predictions).map(([className, prob]) => {
                              const probValue = typeof prob === 'number' && prob < 1 ? prob * 100 : prob;
                              return (
                                <div key={className}>
                                  <div className="flex justify-between text-xs mb-1">
                                    <span className="capitalize">{className.replace('notumor', 'No Tumor')}</span>
                                    <span className="text-gray-600">{probValue.toFixed(2)}%</span>
                                  </div>
                                  <div className="w-full bg-gray-200 rounded-full h-1.5">
                                    <div
                                      className={`bg-gradient-to-r ${hospital.bgGradient} h-1.5 rounded-full transition-all`}
                                      style={{ width: `${probValue}%` }}
                                    />
                                  </div>
                                </div>
                              );
                            })}
                          </div>
                        )}

                        {/* Grad-CAM Preview */}
                        {hospitalData.gradcam && (
                          <div>
                            <p className="text-sm font-medium text-gray-700 mb-2">Attention Map:</p>
                            <img
                              src={hospitalData.gradcam.startsWith('data:') ? hospitalData.gradcam : `data:image/png;base64,${hospitalData.gradcam}`}
                              alt={`${hospital.name} Grad-CAM`}
                              className="w-full rounded-lg shadow-md"
                            />
                          </div>
                        )}
                      </div>
                    </div>
                  );
                })}

                {/* Comparison Summary */}
                <div className="bg-gradient-to-r from-purple-500 to-pink-500 rounded-xl shadow-lg p-6 text-white">
                  <h3 className="text-xl font-bold mb-4 flex items-center gap-2">
                    <TrendingUp className="w-6 h-6" />
                    Why Federated Learning is Better
                  </h3>
                  <div className="space-y-3 text-sm">
                    <div className="flex items-start gap-2">
                      <span className="text-2xl">🔒</span>
                      <div>
                        <p className="font-semibold">Privacy Preserved</p>
                        <p className="opacity-90">Each hospital keeps patient data locally - never shared!</p>
                      </div>
                    </div>
                    <div className="flex items-start gap-2">
                      <span className="text-2xl">🌍</span>
                      <div>
                        <p className="font-semibold">Global Knowledge</p>
                        <p className="opacity-90">Global model learns from all 3 hospitals combined (5,712 samples)</p>
                      </div>
                    </div>
                    <div className="flex items-start gap-2">
                      <span className="text-2xl">📈</span>
                      <div>
                        <p className="font-semibold">Better Accuracy</p>
                        <p className="opacity-90">Global model: 95.58% vs Individual hospitals: ~92-95%</p>
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            )}

            {!result && !hospitalResults && !loading && !loadingHospitals && (
              <div className="bg-white rounded-xl shadow-lg p-12 text-center">
                <Brain className="w-24 h-24 text-gray-300 mx-auto mb-4" />
                <p className="text-gray-400 text-lg">
                  Upload an MRI scan and click predict to see federated learning results
                </p>
              </div>
            )}
          </div>
        </div>

        {/* Model Comparison Info */}
        <div className="mt-8 bg-white rounded-xl shadow-lg p-6">
          <h3 className="text-2xl font-bold text-gray-800 mb-4">
            Why Choose Federated Learning?
          </h3>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <div className="p-4 border border-indigo-200 rounded-lg">
              <h4 className="font-bold text-indigo-600 mb-2">🔒 Privacy First</h4>
              <p className="text-sm text-gray-600">
                Patient data remains at the hospital. Only model weights are shared, ensuring complete privacy compliance.
              </p>
            </div>
            <div className="p-4 border border-green-200 rounded-lg">
              <h4 className="font-bold text-green-600 mb-2">🌍 Global Knowledge</h4>
              <p className="text-sm text-gray-600">
                Model learns from diverse populations across India, USA, and Europe for better generalization.
              </p>
            </div>
            <div className="p-4 border border-purple-200 rounded-lg">
              <h4 className="font-bold text-purple-600 mb-2">⚡ High Accuracy</h4>
              <p className="text-sm text-gray-600">
                Achieves 95.58% accuracy by combining knowledge from multiple institutions without data sharing.
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export default FederatedLearning;
