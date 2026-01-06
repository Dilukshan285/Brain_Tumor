import React from 'react';
import { Eye } from 'lucide-react';

const GradCAMView = ({ originalImage, gradcamImage }) => {
  return (
    <div className="card">
      <div className="flex items-center gap-2 mb-4">
        <Eye className="text-primary" size={24} />
        <h3 className="text-xl font-bold text-gray-800">Grad-CAM Visualization</h3>
      </div>
      <p className="text-gray-600 mb-6">
        Grad-CAM highlights the regions the AI model focused on for its prediction. 
        Red areas indicate high attention.
      </p>

      <div className="grid md:grid-cols-2 gap-6">
        <div>
          <h4 className="font-semibold text-gray-700 mb-3 text-center">Original Image</h4>
          <div className="relative group overflow-hidden rounded-xl shadow-lg">
            <img
              src={originalImage}
              alt="Original"
              className="w-full h-auto transform group-hover:scale-105 transition-transform duration-300"
            />
          </div>
        </div>
        
        <div>
          <h4 className="font-semibold text-gray-700 mb-3 text-center">Grad-CAM Heatmap</h4>
          <div className="relative group overflow-hidden rounded-xl shadow-lg">
            <img
              src={gradcamImage}
              alt="Grad-CAM"
              className="w-full h-auto transform group-hover:scale-105 transition-transform duration-300"
            />
          </div>
        </div>
      </div>

      <div className="mt-6 bg-gradient-to-r from-red-50 to-yellow-50 rounded-lg p-4 border-l-4 border-red-500">
        <p className="text-sm text-gray-700">
          <span className="font-semibold">Note:</span> The heatmap overlay shows where the neural network 
          "looked" when making its prediction. Warmer colors (red/yellow) indicate areas of higher importance.
        </p>
      </div>
    </div>
  );
};

export default GradCAMView;
