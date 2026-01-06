export const API_BASE_URL = 'http://localhost:5000';

export const CLASS_LABELS = {
  0: 'Glioma',
  1: 'Meningioma',
  2: 'No Tumor',
  3: 'Pituitary'
};

export const COLORS = {
  glioma: '#ff6b6b',
  meningioma: '#4ecdc4',
  notumor: '#51cf66',
  pituitary: '#ffd93d'
};

export const TUMOR_INFO = {
  glioma: {
    name: 'Glioma',
    color: '#ff6b6b',
    description: 'A tumor that originates from glial cells in the brain or spine.',
    severity: 'High',
    recommendation: 'Immediate consultation with a neuro-oncologist is recommended.'
  },
  meningioma: {
    name: 'Meningioma',
    color: '#4ecdc4',
    description: 'A tumor that arises from the meninges, the membranes surrounding the brain and spinal cord.',
    severity: 'Medium',
    recommendation: 'Schedule an appointment with a neurosurgeon for evaluation.'
  },
  notumor: {
    name: 'No Tumor',
    color: '#51cf66',
    description: 'No tumor detected in the scan.',
    severity: 'Low',
    recommendation: 'Continue regular health check-ups as recommended by your physician.'
  },
  pituitary: {
    name: 'Pituitary Tumor',
    color: '#ffd93d',
    description: 'A tumor that develops in the pituitary gland.',
    severity: 'Medium',
    recommendation: 'Consult with an endocrinologist and neurosurgeon for treatment options.'
  }
};
