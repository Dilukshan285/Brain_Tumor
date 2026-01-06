import React, { useCallback } from 'react';
import { Upload, X } from 'lucide-react';

const UploadZone = ({ onFilesSelect, files, onRemove, multiple = false }) => {
  const handleDrop = useCallback((e) => {
    e.preventDefault();
    const droppedFiles = Array.from(e.dataTransfer.files).filter(
      file => file.type.startsWith('image/')
    );
    onFilesSelect(droppedFiles);
  }, [onFilesSelect]);

  const handleDragOver = useCallback((e) => {
    e.preventDefault();
  }, []);

  const handleFileInput = useCallback((e) => {
    const selectedFiles = Array.from(e.target.files);
    onFilesSelect(selectedFiles);
  }, [onFilesSelect]);

  return (
    <div className="card">
      <div
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        className="border-4 border-dashed border-gray-300 rounded-xl p-12 text-center hover:border-primary transition-all duration-300 cursor-pointer bg-gradient-to-br from-gray-50 to-white"
      >
        <input
          type="file"
          id="fileInput"
          className="hidden"
          accept="image/*"
          multiple={multiple}
          onChange={handleFileInput}
        />
        <label htmlFor="fileInput" className="cursor-pointer flex flex-col items-center">
          <Upload className="text-primary mb-4" size={64} />
          <p className="text-xl font-semibold text-gray-700 mb-2">
            {multiple ? 'Drop images here or click to browse' : 'Drop image here or click to browse'}
          </p>
          <p className="text-gray-500">Supports: JPG, PNG, JPEG</p>
        </label>
      </div>

      {files && files.length > 0 && (
        <div className="mt-6 space-y-3">
          <h3 className="font-semibold text-gray-700">
            Selected {multiple ? 'Images' : 'Image'}: {files.length}
          </h3>
          <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-4">
            {files.map((file, index) => (
              <div key={index} className="relative group">
                <img
                  src={URL.createObjectURL(file)}
                  alt={file.name}
                  className="w-full h-32 object-cover rounded-lg shadow-md"
                />
                <button
                  onClick={() => onRemove(index)}
                  className="absolute -top-2 -right-2 bg-red-500 text-white rounded-full p-1 opacity-0 group-hover:opacity-100 transition-opacity duration-200 shadow-lg hover:bg-red-600"
                >
                  <X size={16} />
                </button>
                <p className="text-xs text-gray-600 mt-1 truncate">{file.name}</p>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};

export default UploadZone;
