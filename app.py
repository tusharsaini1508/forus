import os
import io
import base64
import logging
import numpy as np
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

app = Flask(__name__)

# Load Model
MODEL_PATH = "models/eye_disease_model.h5"
logging.info(f"Loading model from {MODEL_PATH}...")
model = load_model(MODEL_PATH)
logging.info("Model loaded successfully!")
CATEGORIES = ["Cataract", "Diabetic Retinopathy", "Glaucoma", "Normal"]
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


def prepare_image_from_data_url(data_url):
    header, encoded = data_url.split(",", 1) if "," in data_url else (None, data_url)
    if header and "base64" in header:
        decoded = base64.b64decode(encoded)
    else:
        decoded = base64.b64decode(data_url)

    img = image.load_img(io.BytesIO(decoded), target_size=(224, 224))
    img_array = image.img_to_array(img)
    return np.expand_dims(img_array, axis=0) / 255.0


@app.route("/predict_capture", methods=["POST"])
def predict_capture():
    payload = request.get_json(silent=True)
    if not payload or "image_data" not in payload:
        return jsonify({"error": "Missing image_data"}), 400

    try:
        img_array = prepare_image_from_data_url(payload["image_data"])
        prediction = model.predict(img_array, verbose=0)
        confidence = float(np.max(prediction))
        result = CATEGORIES[np.argmax(prediction)]

        logging.info(f"Live capture prediction: {result} ({confidence:.4f})")

        return jsonify({
            "result": result,
            "confidence": round(confidence * 100, 2),
            "img_data": payload["image_data"]
        })
    except Exception as exc:
        logging.exception("Live capture prediction failed")
        return jsonify({"error": str(exc)}), 500


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["file"]
        if file:
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(filepath)

            # Process Image
            img = image.load_img(filepath, target_size=(224, 224))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0) / 255.0

            # Make Prediction
            prediction = model.predict(img_array)
            result = CATEGORIES[np.argmax(prediction)]

            logging.info(f"Prediction: {result}")

            return render_template("result.html", result=result, img_path=filepath)

    return render_template("index.html")

if __name__ == "__main__":
    logging.info("Starting Flask app...")
    app.run(debug=True)
