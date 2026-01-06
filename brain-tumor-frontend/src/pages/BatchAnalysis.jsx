import React, { useState } from 'react';
import axios from 'axios';
import { Loader, AlertCircle, Download, BarChart3, Image as ImageIcon, Sparkles, FileText } from 'lucide-react';
import { PieChart, Pie, Cell, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';
import UploadZone from '../components/UploadZone';
import StatsCard from '../components/StatsCard';
import { API_BASE_URL, COLORS, CLASS_LABELS } from '../utils/constants';

const BatchAnalysis = () => {
  const [files, setFiles] = useState([]);
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState(null);
  const [error, setError] = useState(null);
  const [pdfGenerating, setPdfGenerating] = useState(false);
  const [aiReports, setAiReports] = useState({});
  const [generatingReports, setGeneratingReports] = useState({});
  const [useEnsemble, setUseEnsemble] = useState(false);

  const handleFilesSelect = (selectedFiles) => {
    setFiles([...files, ...selectedFiles]);
    setResults(null);
    setError(null);
  };

  const handleRemove = (index) => {
    setFiles(files.filter((_, i) => i !== index));
    setResults(null);
    setError(null);
  };

  const handleBatchAnalyze = async () => {
    if (files.length === 0) {
      setError('Please select at least one image');
      return;
    }

    setLoading(true);
    setError(null);
    setResults(null);

    const formData = new FormData();
    files.forEach((file) => {
      formData.append('files', file);
    });

    try {
      // If ensemble mode is enabled, process files individually
      if (useEnsemble) {
        const ensembleResults = [];
        let totalConfidence = 0;
        const classDistribution = { '0': 0, '1': 0, '2': 0, '3': 0 };
        
        for (let i = 0; i < files.length; i++) {
          const singleFormData = new FormData();
          singleFormData.append('file', files[i]);
          
          const response = await axios.post(`${API_BASE_URL}/api/ensemble-predict`, singleFormData, {
            headers: {
              'Content-Type': 'multipart/form-data',
            },
          });
          
          const ensembleData = response.data.ensemble;
          
          ensembleResults.push({
            filename: files[i].name,
            prediction: ensembleData.prediction,
            confidence: ensembleData.confidence,
            all_predictions: ensembleData.probabilities,
            processing_time: response.data.processing_time,
            individual_models: response.data.individual_models,
            models_used: response.data.models_used
          });
          
          // Aggregate statistics
          totalConfidence += ensembleData.confidence * 100;
          classDistribution[String(ensembleData.prediction)] += 1;
        }
        
        const totalTime = ensembleResults.reduce((sum, r) => {
          const time = parseFloat(r.processing_time);
          return sum + (isNaN(time) ? 0 : time);
        }, 0);
        
        // Format results similar to batch-predict response
        const formattedResults = {
          success: true,
          results: ensembleResults,
          summary: {
            total_images: ensembleResults.length,
            average_confidence: totalConfidence / ensembleResults.length,
            total_processing_time: `${totalTime.toFixed(2)}s`,
            class_distribution: classDistribution
          }
        };
        
        setResults(formattedResults);
      } else {
        const response = await axios.post(`${API_BASE_URL}/api/batch-predict`, formData, {
          headers: {
            'Content-Type': 'multipart/form-data',
          },
        });

        setResults(response.data);
      }
    } catch (err) {
      console.error('Batch analysis error:', err);
      setError(err.response?.data?.error || 'Failed to analyze images. Please try again.');
    } finally {
      setLoading(false);
    }
  };

  const handleGeneratePDF = async () => {
    if (!results) return;

    setPdfGenerating(true);
    try {
      const response = await axios.post(`${API_BASE_URL}/api/generate-pdf`, results, {
        responseType: 'blob',
      });

      const url = window.URL.createObjectURL(new Blob([response.data]));
      const link = document.createElement('a');
      link.href = url;
      link.setAttribute('download', `brain_tumor_report_${Date.now()}.pdf`);
      document.body.appendChild(link);
      link.click();
      link.remove();
    } catch (err) {
      console.error('PDF generation error:', err);
      setError('Failed to generate PDF report. Please try again.');
    } finally {
      setPdfGenerating(false);
    }
  };

  const handleGenerateAIReport = async (result, index) => {
    setGeneratingReports(prev => ({ ...prev, [index]: true }));
    setError(null);

    try {
      const className = CLASS_LABELS[result.prediction] || 'unknown';
      
      const response = await axios.post(`${API_BASE_URL}/api/generate-ai-report`, {
        predicted_class: className,
        confidence: result.confidence,
        filename: result.filename
      });

      setAiReports(prev => ({ ...prev, [index]: response.data.report }));
    } catch (err) {
      console.error('AI Report error:', err);
      setError(err.response?.data?.error || 'Failed to generate AI report. Make sure Gemini API key is configured.');
    } finally {
      setGeneratingReports(prev => ({ ...prev, [index]: false }));
    }
  };

  const preparePieData = () => {
    if (!results?.summary?.class_distribution) return [];
    
    return Object.entries(results.summary.class_distribution).map(([key, value]) => {
      const label = CLASS_LABELS[key] || key;
      const colorKey = typeof label === 'string' ? label.toLowerCase().replace(/\s+/g, '') : 'notumor';
      return {
        name: label,
        value: value,
        color: COLORS[colorKey] || '#ccc'
      };
    });
  };

  const prepareBarData = () => {
    if (!results?.summary?.class_distribution) return [];
    
    return Object.entries(results.summary.class_distribution).map(([key, value]) => {
      const label = CLASS_LABELS[key] || key;
      const colorKey = typeof label === 'string' ? label.toLowerCase().replace(/\s+/g, '') : 'notumor';
      return {
        name: label,
        count: value,
        color: COLORS[colorKey] || '#ccc'
      };
    });
  };

  return (
    <div className="container mx-auto px-6 py-12">
      <div className="max-w-7xl mx-auto">
        <div className="text-center mb-12">
          <h1 className="text-4xl font-bold mb-4 bg-gradient-to-r from-primary to-secondary bg-clip-text text-transparent">
            Batch Image Analysis
          </h1>
          <p className="text-gray-600 text-lg">
            Upload multiple brain MRI scans for comprehensive batch analysis and PDF report generation
          </p>
        </div>

        <UploadZone
          onFilesSelect={handleFilesSelect}
          files={files}
          onRemove={handleRemove}
          multiple={true}
        />

        {error && (
          <div className="card bg-red-50 border-l-4 border-red-500 mt-6">
            <div className="flex items-center gap-3">
              <AlertCircle className="text-red-500" size={24} />
              <p className="text-red-800 font-semibold">{error}</p>
            </div>
          </div>
        )}

        {files.length > 0 && !results && (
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
                    <p className="text-sm text-gray-600">Process each image with 4 AI models for supreme accuracy</p>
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
                onClick={handleBatchAnalyze}
                disabled={loading}
                className={`${useEnsemble ? 'bg-gradient-to-r from-yellow-500 to-orange-500 hover:from-yellow-600 hover:to-orange-600' : 'btn-primary'} disabled:opacity-50 disabled:cursor-not-allowed inline-flex items-center gap-3 px-8 py-4 rounded-xl font-bold text-white shadow-lg`}
              >
                {loading ? (
                  <>
                    <Loader className="animate-spin" size={24} />
                    {useEnsemble ? `Analyzing ${files.length} images with Ensemble...` : `Analyzing ${files.length} images...`}
                  </>
                ) : (
                  useEnsemble ? `🏆 Analyze ${files.length} with Ensemble` : `Analyze ${files.length} Images with Supreme AI`
                )}
              </button>
            </div>
          </div>
        )}

        {results && results.summary && (
          <div className="mt-12 space-y-8">
            {/* Ensemble Mode Indicator */}
            {useEnsemble && (
              <div className="card bg-gradient-to-r from-yellow-500 to-orange-500 text-white">
                <div className="flex items-center gap-3">
                  <Sparkles size={28} />
                  <div>
                    <h3 className="text-2xl font-bold">🏆 Ensemble Mode Active</h3>
                    <p className="text-yellow-100">All images analyzed with 4 AI models for supreme accuracy (99.24%)</p>
                  </div>
                </div>
              </div>
            )}

            {/* Stats Cards */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              <StatsCard
                title="Total Images"
                value={results.summary.total_images || 0}
                icon={ImageIcon}
                color="text-blue-600"
              />
              <StatsCard
                title="Average Confidence"
                value={`${(results.summary.average_confidence || 0).toFixed(1)}%`}
                icon={BarChart3}
                color="text-green-600"
              />
              <StatsCard
                title="Processing Time"
                value={results.summary.total_processing_time || 'N/A'}
                icon={Loader}
                color="text-purple-600"
                subtitle="Total duration"
              />
            </div>

            {/* Charts */}
            <div className="grid md:grid-cols-2 gap-8">
              <div className="card">
                <h3 className="text-xl font-bold mb-6 text-gray-800">Distribution by Type</h3>
                <ResponsiveContainer width="100%" height={300}>
                  <PieChart>
                    <Pie
                      data={preparePieData()}
                      cx="50%"
                      cy="50%"
                      labelLine={false}
                      label={({ name, percent }) => `${name} (${(percent * 100).toFixed(0)}%)`}
                      outerRadius={100}
                      fill="#8884d8"
                      dataKey="value"
                    >
                      {preparePieData().map((entry, index) => (
                        <Cell key={`cell-${index}`} fill={entry.color} />
                      ))}
                    </Pie>
                    <Tooltip />
                  </PieChart>
                </ResponsiveContainer>
              </div>

              <div className="card">
                <h3 className="text-xl font-bold mb-6 text-gray-800">Count by Type</h3>
                <ResponsiveContainer width="100%" height={300}>
                  <BarChart data={prepareBarData()}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="name" />
                    <YAxis />
                    <Tooltip />
                    <Legend />
                    <Bar dataKey="count" fill="#667eea">
                      {prepareBarData().map((entry, index) => (
                        <Cell key={`cell-${index}`} fill={entry.color} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Individual Results */}
            <div className="card">
              <div className="flex items-center justify-between mb-6">
                <h3 className="text-xl font-bold text-gray-800">Individual Results</h3>
                <button
                  onClick={handleGeneratePDF}
                  disabled={pdfGenerating}
                  className="btn-primary inline-flex items-center gap-2 disabled:opacity-50"
                >
                  {pdfGenerating ? (
                    <>
                      <Loader className="animate-spin" size={20} />
                      Generating PDF...
                    </>
                  ) : (
                    <>
                      <Download size={20} />
                      Download PDF Report
                    </>
                  )}
                </button>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full">
                  <thead>
                    <tr className="bg-gray-50 border-b-2 border-gray-200">
                      <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                        Image
                      </th>
                      <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                        Prediction
                      </th>
                      <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                        Confidence
                      </th>
                      {useEnsemble && (
                        <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                          Models
                        </th>
                      )}
                      <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                        Time
                      </th>
                      <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                        AI Report
                      </th>
                    </tr>
                  </thead>
                  <tbody className="bg-white divide-y divide-gray-200">
                    {results.results && results.results.map((result, index) => {
                      const prediction = CLASS_LABELS[result.prediction];
                      const tumorKey = prediction ? prediction.toLowerCase().replace(/\s+/g, '') : 'notumor';
                      return (
                        <React.Fragment key={index}>
                          <tr className="hover:bg-gray-50 transition-colors">
                            <td className="px-6 py-4 whitespace-nowrap">
                              <div className="flex items-center">
                                <img
                                  src={URL.createObjectURL(files[index])}
                                  alt={result.filename}
                                  className="w-16 h-16 rounded-lg object-cover shadow-md"
                                />
                                <span className="ml-4 text-sm text-gray-900 font-medium truncate max-w-xs">
                                  {result.filename}
                                </span>
                              </div>
                            </td>
                            <td className="px-6 py-4 whitespace-nowrap">
                              <span
                                className="px-3 py-1 inline-flex text-sm leading-5 font-semibold rounded-full text-white"
                                style={{ backgroundColor: COLORS[tumorKey] || '#ccc' }}
                              >
                                {prediction}
                              </span>
                            </td>
                            <td className="px-6 py-4 whitespace-nowrap">
                              <div className="flex items-center">
                                <div className="flex-1 bg-gray-200 rounded-full h-2 mr-3 max-w-xs">
                                  <div
                                    className="h-2 rounded-full transition-all duration-500"
                                    style={{
                                      width: `${result.confidence * 100}%`,
                                      backgroundColor: COLORS[tumorKey] || '#ccc'
                                    }}
                                  />
                                </div>
                                <span className="text-sm font-semibold text-gray-700">
                                  {(result.confidence * 100).toFixed(1)}%
                                </span>
                              </div>
                            </td>
                            {useEnsemble && (
                              <td className="px-6 py-4 whitespace-nowrap">
                                <span className="px-2 py-1 text-xs font-semibold bg-gradient-to-r from-yellow-500 to-orange-500 text-white rounded-full">
                                  🏆 {result.models_used || 4}/4
                                </span>
                              </td>
                            )}
                            <td className="px-6 py-4 whitespace-nowrap text-sm text-gray-500">
                              {result.processing_time}
                            </td>
                            <td className="px-6 py-4 whitespace-nowrap text-sm">
                              <button
                                onClick={() => handleGenerateAIReport(result, index)}
                                disabled={generatingReports[index]}
                                className="inline-flex items-center gap-2 px-4 py-2 bg-gradient-to-r from-purple-500 to-pink-500 text-white rounded-lg hover:from-purple-600 hover:to-pink-600 transition-all disabled:opacity-50 disabled:cursor-not-allowed"
                              >
                                {generatingReports[index] ? (
                                  <>
                                    <Loader className="animate-spin" size={16} />
                                    Generating...
                                  </>
                                ) : (
                                  <>
                                    <Sparkles size={16} />
                                    AI Report
                                  </>
                                )}
                              </button>
                            </td>
                          </tr>
                          {aiReports[index] && (
                            <tr>
                              <td colSpan={useEnsemble ? 6 : 5} className="px-6 py-4 bg-gradient-to-br from-purple-50 to-pink-50">
                                <div className="flex items-start gap-3">
                                  <FileText className="text-purple-600 mt-1 flex-shrink-0" size={20} />
                                  <div className="flex-1">
                                    <h4 className="font-bold text-purple-900 mb-2">AI-Generated Medical Report</h4>
                                    <div className="text-sm text-gray-700 whitespace-pre-wrap leading-relaxed">
                                      {aiReports[index]}
                                    </div>
                                  </div>
                                </div>
                              </td>
                            </tr>
                          )}
                        </React.Fragment>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

export default BatchAnalysis;
