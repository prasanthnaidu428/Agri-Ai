# 🌱 AI-Powered Farming Assistant

An intelligent agricultural application for dragon fruit and guava disease detection using deep learning and AI-powered chatbot assistance.

## 🎯 Features

### 1. Disease Detection
- **9 Disease Categories:**
  - Dragon Fruit: Anthracnose, Brown Spot, Fruit Rot, Soft Rot, White Spot
  - Guava: Anthracnose, Fruit Fly
  - Healthy: Healthy Dragon Fruit, Healthy Guava
- **Deep Learning Model:** MobileNetV2-based CNN with 90%+ accuracy
- **Real-time Prediction:** Upload image and get instant disease diagnosis

### 2. Multilingual AI Chatbot
- **10 Languages Supported:**
  - English, Hindi (हिन्दी), Tamil (தமிழ்), Telugu (తెలుగు)
  - Kannada (ಕನ್ನಡ), Marathi (मराठी), Bengali (বাংলা)
  - Gujarati (ગુજરાતી), Malayalam (മലയാളം), Punjabi (ਪੰਜਾਬੀ)
- **Voice Input/Output:** Speak your questions and listen to responses
- **Comprehensive Knowledge Base:**
  - Disease treatment recommendations
  - Fertilizer schedules (NPK ratios, organic options)
  - Government schemes (PM-KISAN, NHM, PMFBY, KCC)
  - Pest management strategies

### 3. Smart Features
- **Auto-consultation:** Automatically opens chatbot with disease-specific advice after prediction
- **Export Chat:** Download conversation history
- **Responsive Design:** Works on desktop and mobile devices

## 🚀 Installation

### Prerequisites
- Python 3.8+
- pip package manager

### Setup

1. **Clone the repository:**
```bash
git clone https://github.com/yourusername/agri-ai-app.git
cd agri-ai-app
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Configure API Key:**
Create a `.env` file in the root directory:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```
Get your API key from: https://makersuite.google.com/app/apikey

4. **Train the Model (Optional):**
```bash
python train_model.py
```
Note: Pre-trained model is included. Training requires dataset in `Training_Data/` folder.

5. **Run the Application:**
```bash
python "Agri AI App.py"
```

6. **Open in Browser:**
Navigate to: `http://localhost:5000`

## 📁 Project Structure

```
agri-ai-app/
├── Agri AI App.py          # Main Flask application
├── chatbot.py              # AI chatbot with multilingual support
├── train_model.py          # Model training script
├── templates/
│   └── Frontend.html       # Web interface
├── static/
│   └── images/            # Background images
├── Training_Data/         # Dataset (not included in repo)
├── enhanced_fruit_disease_model.h5  # Trained model (not included)
├── requirements.txt       # Python dependencies
├── .env.example          # Environment variables template
└── README.md             # This file
```

## 🎓 Model Architecture

- **Base Model:** MobileNetV2 (pre-trained on ImageNet)
- **Custom Layers:**
  - GlobalAveragePooling2D
  - Dense (128 neurons) + BatchNormalization + Dropout (0.5)
  - Dense (64 neurons) + Dropout (0.4)
  - Output Layer (9 classes, softmax)
- **Training Strategy:**
  - Initial training with frozen base
  - Fine-tuning with unfrozen last 30 layers
  - Data augmentation (rotation, zoom, flip, brightness)
  - Early stopping and learning rate reduction
- **Regularization:** L2 regularization (0.01) to prevent overfitting

## 💬 Chatbot Capabilities

### Disease Information
- Symptoms identification
- Treatment recommendations
- Fungicide applications (copper-based, mancozeb, sulfur)
- Cultural practices (pruning, sanitation)

### Fertilizer Recommendations
- **Dragon Fruit:** NPK 10:20:20 during fruiting
- **Guava:** NPK 15:15:15 for balanced growth
- Organic options: Vermicompost, neem cake, FYM
- Application schedules and quantities

### Government Schemes
- **PM-KISAN:** ₹6,000/year direct benefit
- **National Horticulture Mission:** 40-50% subsidy
- **PMFBY:** Crop insurance at 2% premium
- **Kisan Credit Card:** Low-interest loans at 4%
- **MIDH, Soil Health Card, PKVY**

## 🌐 API Integration

- **Google Gemini API:** Powers the multilingual chatbot
- **Fallback System:** Offline translations for common queries
- **Rate Limiting:** Handles API quota gracefully

## 📊 Dataset

The model is trained on a balanced dataset of:
- Dragon Fruit diseases (5 categories)
- Guava diseases (2 categories)
- Healthy fruits (2 categories)

**Note:** Dataset not included in repository due to size. Contact for dataset access.

## 🛠️ Technologies Used

- **Backend:** Flask, Python
- **ML/DL:** TensorFlow, Keras, MobileNetV2
- **AI:** Google Gemini API
- **Frontend:** HTML, CSS, JavaScript
- **Image Processing:** PIL, NumPy
- **Voice:** Web Speech API

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👥 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

For questions or support, please open an issue on GitHub.

## 🙏 Acknowledgments

- Google Gemini API for AI capabilities
- TensorFlow team for the framework
- Agricultural experts for domain knowledge
- Indian farmers for inspiration

---

**Made with ❤️ for Indian Farmers**
