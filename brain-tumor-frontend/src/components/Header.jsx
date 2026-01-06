import React from 'react';
import { Brain } from 'lucide-react';
import { Link, useLocation } from 'react-router-dom';

const Header = () => {
  const location = useLocation();
  
  const isActive = (path) => location.pathname === path;
  
  return (
    <header className="bg-white shadow-lg sticky top-0 z-50">
      <div className="container mx-auto px-6 py-4">
        <div className="flex items-center justify-between">
          <Link to="/" className="flex items-center space-x-3 group">
            <div className="bg-gradient-to-r from-primary to-secondary p-3 rounded-xl shadow-lg group-hover:shadow-xl transition-all duration-300">
              <Brain className="text-white" size={32} />
            </div>
            <div>
              <h1 className="text-2xl font-bold bg-gradient-to-r from-primary to-secondary bg-clip-text text-transparent">
                Brain Tumor Detector
              </h1>
              <p className="text-sm text-gray-500">Supreme AI Analysis with Grad-CAM</p>
            </div>
          </Link>
          
          <nav className="flex gap-4">
            <Link 
              to="/" 
              className={`px-6 py-2 rounded-lg font-semibold transition-all duration-200 ${
                isActive('/') 
                  ? 'bg-gradient-to-r from-primary to-secondary text-white shadow-lg' 
                  : 'bg-gray-100 text-gray-700 hover:bg-gray-200'
              }`}
            >
              Home
            </Link>
            <Link 
              to="/ensemble" 
              className={`px-6 py-2 rounded-lg font-semibold transition-all duration-200 ${
                isActive('/ensemble') 
                  ? 'bg-gradient-to-r from-yellow-500 to-orange-500 text-white shadow-lg' 
                  : 'bg-yellow-50 text-yellow-700 hover:bg-yellow-100 border border-yellow-200'
              }`}
            >
              🏆 Ensemble
            </Link>
            <Link 
              to="/federated" 
              className={`px-6 py-2 rounded-lg font-semibold transition-all duration-200 ${
                isActive('/federated') 
                  ? 'bg-gradient-to-r from-indigo-500 to-purple-500 text-white shadow-lg' 
                  : 'bg-indigo-50 text-indigo-700 hover:bg-indigo-100 border border-indigo-200'
              }`}
            >
              🌐 Federated
            </Link>
            <Link 
              to="/single" 
              className={`px-6 py-2 rounded-lg font-semibold transition-all duration-200 ${
                isActive('/single') 
                  ? 'bg-gradient-to-r from-primary to-secondary text-white shadow-lg' 
                  : 'bg-gray-100 text-gray-700 hover:bg-gray-200'
              }`}
            >
              Single
            </Link>
            <Link 
              to="/batch" 
              className={`px-6 py-2 rounded-lg font-semibold transition-all duration-200 ${
                isActive('/batch') 
                  ? 'bg-gradient-to-r from-primary to-secondary text-white shadow-lg' 
                  : 'bg-gray-100 text-gray-700 hover:bg-gray-200'
              }`}
            >
              Batch
            </Link>
            <Link 
              to="/xai-comparison" 
              className={`px-6 py-2 rounded-lg font-semibold transition-all duration-200 ${
                isActive('/xai-comparison') 
                  ? 'bg-gradient-to-r from-pink-500 to-purple-500 text-white shadow-lg' 
                  : 'bg-pink-50 text-pink-700 hover:bg-pink-100 border border-pink-200'
              }`}
            >
              🔬 XAI
            </Link>
            <Link 
              to="/analytics" 
              className={`px-6 py-2 rounded-lg font-semibold transition-all duration-200 ${
                isActive('/analytics') 
                  ? 'bg-gradient-to-r from-primary to-secondary text-white shadow-lg' 
                  : 'bg-gray-100 text-gray-700 hover:bg-gray-200'
              }`}
            >
              Analytics
            </Link>
          </nav>
        </div>
      </div>
    </header>
  );
};

export default Header;
