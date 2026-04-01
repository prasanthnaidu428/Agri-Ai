import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # Suppress TensorFlow oneDNN info messages
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"  # Disable oneDNN optimizations to reduce memory

# Load environment variables FIRST
from dotenv import load_dotenv
load_dotenv()

from flask import Flask, render_template, request, jsonify
import numpy as np
from PIL import Image
from chatbot import get_chat_response
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Load trained fruit disease model (optional - app runs without it; /predict will ask to train first)
# Try project root and script directory (same order as Model_train.ipynb saves)
MODEL_FILENAME = "enhanced_fruit_disease_model.h5"
_model_paths = [
    MODEL_FILENAME,
    os.path.join(os.path.dirname(os.path.abspath(__file__)), MODEL_FILENAME),
]
model = None
for path in _model_paths:
    if os.path.exists(path):
        try:
            import tensorflow as tf
            model = tf.keras.models.load_model(path)
        except Exception as e:
            print(f"Warning: Could not load model from {path}: {e}")
        break

# Class labels must match training data folder names (flow_from_directory alphabetical order)
class_names = [
    'Dragon Fruit Anthracnose',
    'Dragon Fruit Brown Spot', 
    'Dragon Fruit Fruit Rot',
    'Dragon Fruit Soft Rot',
    'Dragon Fruit White Spot',
    'Guava Anthracnose',
    'Guava Fruit Fly',
    'Healthy Dragon Fruit',
    'Healthy Guava'
]

@app.route("/")
def home():
    return render_template("Frontend.html")

@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({
            "error": "Model not loaded. Train the model first by running Model_train.ipynb and saving as enhanced_fruit_disease_model.h5"
        }), 503

    if "file" not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    file = request.files["file"]
    if not file:
        return jsonify({"error": "Empty file"}), 400

    try:
        img = Image.open(file).convert("RGB")
        img = img.resize((224, 224))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        preds = model.predict(img_array, verbose=0)[0]
        idx = int(np.argmax(preds))
        predicted_class = class_names[idx]
        confidence = float(preds[idx])

        return jsonify({
            "prediction": predicted_class,
            "confidence": round(confidence * 100, 1),
        })
    except Exception as e:
        return jsonify({"error": f"Error processing image: {str(e)}"}), 500

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    if not data or "message" not in data:
        return jsonify({"error": "Invalid input"}), 400
    try:
        user_message = data["message"]
        language = data.get("language", "en-US")  # Get language preference
        response = get_chat_response(user_message, language)
        return jsonify({"response": response})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)