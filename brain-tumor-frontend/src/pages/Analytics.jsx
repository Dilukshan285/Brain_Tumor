import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { BarChart, Bar, LineChart, Line, PieChart, Pie, Cell, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';
import { TrendingUp, Activity, Brain, Clock, Calendar, FileText } from 'lucide-react';
import StatsCard from '../components/StatsCard';
import { API_BASE_URL, COLORS, CLASS_LABELS } from '../utils/constants';

const Analytics = () => {
  const [analytics, setAnalytics] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetchAnalytics();
    // Refresh every 30 seconds
    const interval = setInterval(fetchAnalytics, 30000);
    return () => clearInterval(interval);
  }, []);

  const fetchAnalytics = async () => {
    try {
      const response = await axios.get(`${API_BASE_URL}/api/analytics/dashboard`);
      setAnalytics(response.data);
      setLoading(false);
    } catch (err) {
      console.error('Analytics error:', err);
      setError(err.response?.data?.error || 'Failed to fetch analytics');
      setLoading(false);
    }
  };

  const preparePieData = () => {
    if (!analytics?.class_distribution) return [];
    
    return Object.entries(analytics.class_distribution).map(([className, count]) => ({
      name: className.charAt(0).toUpperCase() + className.slice(1),
      value: count,
      color: COLORS[className.toLowerCase()] || '#ccc'
    }));
  };

  const prepareDailyData = () => {
    if (!analytics?.daily_predictions) return [];
    
    return analytics.daily_predictions.map(item => ({
      date: new Date(item.date).toLocaleDateString('en-US', { month: 'short', day: 'numeric' }),
      predictions: item.count
    }));
  };

  if (loading) {
    return (
      <div className="container mx-auto px-6 py-12">
        <div className="flex items-center justify-center min-h-screen">
          <div className="animate-spin rounded-full h-16 w-16 border-t-2 border-b-2 border-primary"></div>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="container mx-auto px-6 py-12">
        <div className="card bg-red-50 border-l-4 border-red-500">
          <p className="text-red-800">{error}</p>
        </div>
      </div>
    );
  }

  return (
    <div className="container mx-auto px-6 py-12">
      <div className="max-w-7xl mx-auto">
        {/* Header */}
        <div className="mb-12">
          <h1 className="text-4xl font-bold mb-4 bg-gradient-to-r from-primary to-secondary bg-clip-text text-transparent">
            Analytics Dashboard
          </h1>
          <p className="text-gray-600 text-lg">
            Real-time insights and statistics from MongoDB database
          </p>
        </div>

        {/* Stats Cards */}
        <div className="grid grid-cols-1 md:grid-cols-4 gap-6 mb-8">
          <StatsCard
            title="Total Predictions"
            value={analytics?.total_predictions || 0}
            icon={Brain}
            color="text-blue-600"
            subtitle="Last 30 days"
          />
          <StatsCard
            title="Average Confidence"
            value={`${analytics?.average_confidence || 0}%`}
            icon={TrendingUp}
            color="text-green-600"
            subtitle="Model accuracy"
          />
          <StatsCard
            title="Tumor Cases"
            value={
              (analytics?.class_distribution?.glioma || 0) +
              (analytics?.class_distribution?.meningioma || 0) +
              (analytics?.class_distribution?.pituitary || 0)
            }
            icon={Activity}
            color="text-red-600"
            subtitle="Detected tumors"
          />
          <StatsCard
            title="Healthy Scans"
            value={analytics?.class_distribution?.notumor || 0}
            icon={FileText}
            color="text-purple-600"
            subtitle="No tumor found"
          />
        </div>

        {/* Charts Row 1 */}
        <div className="grid md:grid-cols-2 gap-8 mb-8">
          {/* Class Distribution Pie Chart */}
          <div className="card">
            <h3 className="text-xl font-bold mb-6 text-gray-800">Diagnosis Distribution</h3>
            <ResponsiveContainer width="100%" height={300}>
              <PieChart>
                <Pie
                  data={preparePieData()}
                  cx="50%"
                  cy="50%"
                  labelLine={false}
                  label={({ name, percent }) => `${name}: ${(percent * 100).toFixed(0)}%`}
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

          {/* Daily Predictions Line Chart */}
          <div className="card">
            <h3 className="text-xl font-bold mb-6 text-gray-800">Predictions Trend (Last 7 Days)</h3>
            <ResponsiveContainer width="100%" height={300}>
              <LineChart data={prepareDailyData()}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="date" />
                <YAxis />
                <Tooltip />
                <Legend />
                <Line 
                  type="monotone" 
                  dataKey="predictions" 
                  stroke="#667eea" 
                  strokeWidth={2}
                  dot={{ r: 4 }}
                  activeDot={{ r: 8 }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Recent Predictions Table */}
        <div className="card">
          <div className="flex items-center gap-2 mb-6">
            <Clock className="text-primary" size={24} />
            <h3 className="text-xl font-bold text-gray-800">Recent Predictions</h3>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full">
              <thead>
                <tr className="bg-gray-50 border-b-2 border-gray-200">
                  <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                    Date & Time
                  </th>
                  <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                    Filename
                  </th>
                  <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                    Diagnosis
                  </th>
                  <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                    Confidence
                  </th>
                </tr>
              </thead>
              <tbody className="bg-white divide-y divide-gray-200">
                {analytics?.recent_predictions?.map((pred, index) => {
                  const tumorKey = pred.predicted_class.toLowerCase();
                  return (
                    <tr key={index} className="hover:bg-gray-50">
                      <td className="px-6 py-4 whitespace-nowrap text-sm text-gray-500">
                        <div className="flex items-center gap-2">
                          <Calendar size={16} className="text-gray-400" />
                          {new Date(pred.timestamp).toLocaleString()}
                        </div>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap text-sm font-medium text-gray-900">
                        {pred.filename}
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span
                          className="px-3 py-1 inline-flex text-sm leading-5 font-semibold rounded-full text-white"
                          style={{ backgroundColor: COLORS[tumorKey] || '#ccc' }}
                        >
                          {pred.predicted_class.charAt(0).toUpperCase() + pred.predicted_class.slice(1)}
                        </span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <div className="flex items-center">
                          <div className="flex-1 bg-gray-200 rounded-full h-2 mr-3 max-w-xs">
                            <div
                              className="h-2 rounded-full transition-all duration-500"
                              style={{
                                width: `${pred.confidence * 100}%`,
                                backgroundColor: COLORS[tumorKey] || '#ccc'
                              }}
                            />
                          </div>
                          <span className="text-sm font-semibold text-gray-700">
                            {(pred.confidence * 100).toFixed(1)}%
                          </span>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
};

export default Analytics;
