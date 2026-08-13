# app.py
import os
import numpy as np
import tensorflow as tf
from flask import Flask, request, render_template, redirect
from werkzeug.utils import secure_filename
from PIL import Image
from config import MODEL_PATH, CLASS_NAMES, CLASS_LABELS, IMAGE_SIZE

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads/'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ Model loaded successfully.")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(path):
    img = Image.open(path).convert('RGB')
    img = img.resize(IMAGE_SIZE)
    arr = np.array(img) / 255.0
    return np.expand_dims(arr, 0)

@app.route('/', methods=['GET', 'POST'])
def upload_and_predict():
    if model is None:
        return "Model not loaded.", 500

    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)

        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)

        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            img = preprocess_image(filepath)
            preds = model.predict(img)
            idx = np.argmax(preds[0])
            label_key = CLASS_NAMES[idx]
            label_name = CLASS_LABELS[label_key]
            confidence = np.max(preds[0]) * 100

            return render_template('index.html',
                                   prediction_text=f'Prediction: {label_name}',
                                   confidence_text=f'Confidence: {confidence:.2f}%',
                                   image_path=filepath)

    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
