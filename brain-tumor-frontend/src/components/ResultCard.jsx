import React from 'react';
import { AlertCircle, CheckCircle, Activity } from 'lucide-react';
import { TUMOR_INFO, CLASS_LABELS } from '../utils/constants';

const ResultCard = ({ result }) => {
  if (!result || result.prediction === undefined) {
    return null;
  }
  
  const prediction = CLASS_LABELS[result.prediction];
  const tumorKey = prediction ? prediction.toLowerCase().replace(/\s+/g, '') : 'notumor';
  const info = TUMOR_INFO[tumorKey];
  const confidence = (result.confidence * 100).toFixed(2);

  const getConfidenceColor = (conf) => {
    if (conf >= 90) return 'text-green-600';
    if (conf >= 70) return 'text-yellow-600';
    return 'text-orange-600';
  };

  const getSeverityIcon = (severity) => {
    switch (severity) {
      case 'High':
        return <AlertCircle className="text-red-500" size={24} />;
      case 'Medium':
        return <Activity className="text-yellow-500" size={24} />;
      case 'Low':
        return <CheckCircle className="text-green-500" size={24} />;
      default:
        return <Activity className="text-gray-500" size={24} />;
    }
  };

  return (
    <div className="card border-l-4" style={{ borderLeftColor: info?.color || '#ccc' }}>
      <div className="flex items-start justify-between mb-4">
        <div>
          <h3 className="text-2xl font-bold mb-1" style={{ color: info?.color }}>
            {prediction}
          </h3>
          <p className={`text-3xl font-bold ${getConfidenceColor(confidence)}`}>
            {confidence}% Confidence
          </p>
        </div>
        {info && getSeverityIcon(info.severity)}
      </div>

      {info && (
        <>
          <div className="bg-gray-50 rounded-lg p-4 mb-4">
            <p className="text-gray-700 leading-relaxed">{info.description}</p>
          </div>

          <div className="bg-blue-50 border-l-4 border-blue-500 rounded-lg p-4 mb-4">
            <p className="text-sm font-semibold text-blue-800 mb-1">Severity Level</p>
            <p className="text-blue-900">{info.severity}</p>
          </div>

          <div className="bg-purple-50 border-l-4 border-purple-500 rounded-lg p-4">
            <p className="text-sm font-semibold text-purple-800 mb-1">Recommendation</p>
            <p className="text-purple-900">{info.recommendation}</p>
          </div>
        </>
      )}

      {result.all_predictions && (
        <div className="mt-6">
          <h4 className="font-semibold text-gray-700 mb-3">All Predictions:</h4>
          <div className="space-y-2">
            {Object.entries(result.all_predictions).map(([cls, prob]) => (
              <div key={cls} className="flex items-center justify-between">
                <span className="text-gray-700 capitalize">{cls.replace('_', ' ')}</span>
                <div className="flex items-center gap-3 flex-1 ml-4">
                  <div className="flex-1 bg-gray-200 rounded-full h-3 overflow-hidden">
                    <div
                      className="h-full rounded-full transition-all duration-500"
                      style={{
                        width: `${prob}%`,
                        backgroundColor: TUMOR_INFO[cls]?.color || '#ccc'
                      }}
                    />
                  </div>
                  <span className="text-sm font-semibold text-gray-600 w-12 text-right">
                    {prob.toFixed(1)}%
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};

export default ResultCard;
