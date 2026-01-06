import React from 'react';
import { Brain, Zap, Shield, TrendingUp, CheckCircle, Grid3X3, Trophy } from 'lucide-react';
import { Link } from 'react-router-dom';

const HomePage = () => {
  const features = [
    {
      icon: Trophy,
      title: '🏆 Ensemble AI (99%+)',
      description: '4 supreme models working together - ResNet152, DenseNet201, ConvNeXt, EfficientNet',
      color: 'text-yellow-600'
    },
    {
      icon: Brain,
      title: 'Supreme AI Model',
      description: 'EfficientNet-B4 with 93.06% accuracy, trained on 5,712 brain MRI scans',
      color: 'text-purple-600'
    },
    {
      icon: Zap,
      title: 'Grad-CAM Visualization',
      description: 'See exactly where the AI looks to make its prediction with explainable AI',
      color: 'text-yellow-600'
    },
    {
      icon: Grid3X3,
      title: '6 XAI Methods',
      description: 'Compare Grad-CAM, Grad-CAM++, Score-CAM, Eigen-CAM, Layer-CAM, and XGrad-CAM',
      color: 'text-pink-600'
    },
    {
      icon: Shield,
      title: '4 Tumor Types',
      description: 'Detects Glioma, Meningioma, Pituitary tumors, and healthy scans',
      color: 'text-blue-600'
    },
    {
      icon: TrendingUp,
      title: 'Batch Processing',
      description: 'Analyze multiple scans at once and generate comprehensive PDF reports',
      color: 'text-green-600'
    }
  ];

  const stats = [
    { label: 'Ensemble Accuracy', value: '99.24%' },
    { label: 'Training Images', value: '5,712' },
    { label: 'Test Images', value: '1,312' },
    { label: 'AI Models', value: '4' }
  ];

  return (
    <div className="min-h-screen">
      {/* Hero Section */}
      <div className="bg-gradient-to-r from-primary to-secondary text-white py-20">
        <div className="container mx-auto px-6">
          <div className="max-w-4xl mx-auto text-center">
            <h1 className="text-5xl md:text-6xl font-bold mb-6">
              Supreme Brain Tumor Detection
            </h1>
            <p className="text-xl md:text-2xl mb-8 opacity-90">
              State-of-the-art AI with Grad-CAM explainability for accurate brain tumor classification
            </p>
            <div className="flex flex-wrap gap-4 justify-center">
              <Link to="/ensemble" className="bg-gradient-to-r from-yellow-500 to-orange-500 text-white font-bold py-4 px-8 rounded-xl shadow-lg hover:shadow-2xl transform hover:scale-105 transition-all duration-200 flex items-center gap-2">
                <Trophy size={24} />
                🏆 Ensemble (99%+)
              </Link>
              <Link to="/single" className="bg-white text-primary font-bold py-4 px-8 rounded-xl shadow-lg hover:shadow-2xl transform hover:scale-105 transition-all duration-200">
                Single Analysis
              </Link>
              <Link to="/xai-comparison" className="bg-gradient-to-r from-pink-500 to-purple-500 text-white font-bold py-4 px-8 rounded-xl shadow-lg hover:shadow-2xl transform hover:scale-105 transition-all duration-200">
                🔬 Compare XAI
              </Link>
              <Link to="/batch" className="bg-transparent border-2 border-white text-white font-bold py-4 px-8 rounded-xl hover:bg-white hover:text-primary transition-all duration-200">
                Batch Analysis
              </Link>
            </div>
          </div>
        </div>
      </div>

      {/* Stats Section */}
      <div className="bg-white py-12 shadow-md">
        <div className="container mx-auto px-6">
          <div className="grid grid-cols-2 md:grid-cols-4 gap-8">
            {stats.map((stat, index) => (
              <div key={index} className="text-center">
                <p className="text-4xl font-bold bg-gradient-to-r from-primary to-secondary bg-clip-text text-transparent mb-2">
                  {stat.value}
                </p>
                <p className="text-gray-600">{stat.label}</p>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Features Section */}
      <div className="container mx-auto px-6 py-20">
        <h2 className="text-4xl font-bold text-center mb-12 bg-gradient-to-r from-primary to-secondary bg-clip-text text-transparent">
          Powerful Features
        </h2>
        <div className="grid md:grid-cols-2 gap-8">
          {features.map((feature, index) => (
            <div key={index} className="card group hover:shadow-2xl transition-all duration-300">
              <div className="flex items-start gap-4">
                <div className={`p-4 rounded-full ${feature.color.replace('text-', 'bg-').replace('-600', '-100')}`}>
                  <feature.icon className={feature.color} size={32} />
                </div>
                <div className="flex-1">
                  <h3 className="text-xl font-bold mb-2 text-gray-800">{feature.title}</h3>
                  <p className="text-gray-600">{feature.description}</p>
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* How It Works */}
      <div className="bg-gradient-to-br from-purple-50 to-blue-50 py-20">
        <div className="container mx-auto px-6">
          <h2 className="text-4xl font-bold text-center mb-12 bg-gradient-to-r from-primary to-secondary bg-clip-text text-transparent">
            How It Works
          </h2>
          <div className="grid md:grid-cols-3 gap-8 max-w-5xl mx-auto">
            <div className="text-center">
              <div className="bg-gradient-to-r from-primary to-secondary text-white w-16 h-16 rounded-full flex items-center justify-center text-2xl font-bold mx-auto mb-4">
                1
              </div>
              <h3 className="text-xl font-bold mb-3">Upload MRI Scan</h3>
              <p className="text-gray-600">Upload brain MRI images in JPG, PNG, or JPEG format</p>
            </div>
            <div className="text-center">
              <div className="bg-gradient-to-r from-primary to-secondary text-white w-16 h-16 rounded-full flex items-center justify-center text-2xl font-bold mx-auto mb-4">
                2
              </div>
              <h3 className="text-xl font-bold mb-3">AI Analysis</h3>
              <p className="text-gray-600">Supreme model analyzes with EfficientNet-B4 architecture</p>
            </div>
            <div className="text-center">
              <div className="bg-gradient-to-r from-primary to-secondary text-white w-16 h-16 rounded-full flex items-center justify-center text-2xl font-bold mx-auto mb-4">
                3
              </div>
              <h3 className="text-xl font-bold mb-3">Get Results</h3>
              <p className="text-gray-600">View predictions with Grad-CAM visualization and recommendations</p>
            </div>
          </div>
        </div>
      </div>

      {/* Disclaimer */}
      <div className="container mx-auto px-6 py-12">
        <div className="card bg-yellow-50 border-l-4 border-yellow-500">
          <div className="flex items-start gap-4">
            <CheckCircle className="text-yellow-600 flex-shrink-0" size={24} />
            <div>
              <h3 className="font-bold text-yellow-900 mb-2">Medical Disclaimer</h3>
              <p className="text-yellow-800">
                This tool is designed for research and educational purposes only. It should not be used as a 
                substitute for professional medical diagnosis. Always consult with qualified healthcare 
                professionals for medical advice and diagnosis.
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export default HomePage;
