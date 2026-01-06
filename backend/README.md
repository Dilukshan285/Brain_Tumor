# Brain Tumor Detection - Backend API

Supreme AI-powered brain tumor detection system with 99%+ accuracy using ensemble deep learning.

## 🏗️ Architecture

```
backend/
├── api/                    # API route handlers (Future: Split routes)
├── models/                 # Trained AI models
│   ├── ensemble_models/   # 4 ensemble models (EfficientNet, ResNet, DenseNet, ConvNeXt)
│   └── supreme_brain_tumor_model.pth  # Main EfficientNet-B4 model
├── services/              # Business logic
│   └── ensemble_predictor.py  # Ensemble prediction service
├── utils/                 # Utility functions (Future: XAI, image processing)
├── config/                # Configuration files
│   ├── .env              # Environment variables (DO NOT COMMIT)
│   └── .env.example      # Example environment variables
├── data/                  # Data storage
│   ├── uploads/          # Uploaded MRI scans
│   └── reports/          # Generated PDF reports
├── scripts/               # Training and utility scripts
│   ├── supreme_trainer.py        # Main model training
│   └── train_ensemble_models.py  # Ensemble training
├── tests/                 # Test files
└── app.py                # Main Flask application

```

## 🚀 Features

- **Single Image Analysis**: Upload and analyze individual MRI scans
- **Batch Processing**: Analyze multiple scans simultaneously
- **Ensemble Prediction**: 99%+ accuracy with 4 AI models
- **6 XAI Methods**: GradCAM, GradCAM++, ScoreCAM, EigenCAM, LayerCAM, XGradCAM
- **AI Medical Reports**: Gemini 2.0 Flash powered clinical reports
- **MongoDB Integration**: Persistent storage and analytics
- **PDF Generation**: Comprehensive medical reports

## 📋 Requirements

- Python 3.11+
- CUDA-capable GPU (recommended)
- 8GB+ VRAM
- MongoDB Atlas account
- Google Gemini API key

## 🔧 Installation

1. **Install dependencies:**
```bash
cd backend
pip install -r requirements.txt
```

2. **Configure environment:**
```bash
cp config/.env.example config/.env
# Edit config/.env with your credentials
```

3. **Run the server:**
```bash
python app.py
```

## 🌐 API Endpoints

### Prediction
- `POST /api/predict` - Single image prediction with XAI
- `POST /api/batch-predict` - Batch image processing
- `POST /api/ensemble-predict` - Ensemble prediction (99%+ accuracy)

### XAI Analysis
- `POST /api/compare-xai` - Compare all 6 XAI methods
- `POST /api/ensemble-xai` - Ensemble XAI visualization

### Reports
- `POST /api/generate-ai-report` - Generate AI medical report
- `POST /api/generate-pdf` - Generate PDF report

### Analytics
- `GET /api/analytics/dashboard` - Analytics dashboard data
- `GET /api/health` - Health check

## 🤖 AI Models

### Ensemble Models (99.39% Accuracy)
1. **EfficientNet-B4** - 92.45% accuracy
2. **ResNet152** - 98.70% accuracy
3. **DenseNet201** - 99.16% accuracy
4. **ConvNeXt-Base** - 99.24% accuracy

### Tumor Types Detected
- Glioma
- Meningioma
- Pituitary Tumor
- No Tumor

## 🔬 XAI Methods

1. **Grad-CAM** - Classic gradient-based visualization
2. **Grad-CAM++** - Improved localization
3. **Score-CAM** - Gradient-free method
4. **Eigen-CAM** - PCA-based visualization
5. **Layer-CAM** - Multi-layer analysis
6. **XGrad-CAM** - Axiom-based explanation

## 📊 Technology Stack

- **Framework**: Flask
- **Deep Learning**: PyTorch
- **XAI**: pytorch-grad-cam
- **Database**: MongoDB Atlas
- **AI**: Google Gemini 2.0 Flash
- **Image Processing**: Pillow, OpenCV
- **PDF Generation**: ReportLab

## 🛡️ Security

- CORS enabled for frontend
- Environment variables for sensitive data
- Input validation on all endpoints
- File upload restrictions

## 📈 Performance

- Average prediction time: 2.3s
- Batch processing: ~2s per image
- GPU acceleration: CUDA
- Model optimization: Mixed precision

## 🔄 Development

### Training New Models
```bash
cd scripts
python supreme_trainer.py  # Train main model
python train_ensemble_models.py  # Train ensemble
```

### Running Tests
```bash
cd tests
python test_ai_report_api.py
python test_gemini.py
```

## 📝 License

Proprietary - All Rights Reserved

## 👨‍💻 Author

Brain Tumor Detection Team

## 🆘 Support

For issues and questions, please contact the development team.
