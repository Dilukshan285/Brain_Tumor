import React from 'react';

const StatsCard = ({ title, value, icon: Icon, color, subtitle }) => {
  return (
    <div className="card hover:shadow-2xl transition-all duration-300">
      <div className="flex items-center justify-between">
        <div>
          <p className="text-gray-500 text-sm font-medium mb-1">{title}</p>
          <p className={`text-3xl font-bold ${color}`}>{value}</p>
          {subtitle && <p className="text-gray-600 text-sm mt-1">{subtitle}</p>}
        </div>
        <div className={`p-4 rounded-full ${color.replace('text-', 'bg-').replace('-600', '-100')}`}>
          <Icon className={color} size={32} />
        </div>
      </div>
    </div>
  );
};

export default StatsCard;
