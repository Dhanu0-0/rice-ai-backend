from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image

app = Flask(__name__)
CORS(app)

model = tf.keras.models.load_model("rice_model.h5")
classes = ["blast","healthy","tungro"]

def get_recommendation(result):
    if result == "blast":
        return "Fungal disease. Use fungicide and reduce nitrogen."
    elif result == "tungro":
        return "Viral disease. Control insects and use resistant seeds."
    else:
        return "Healthy crop. No action needed."
@app.route("/")
def home():
    return "Rice AI Backend is Running 🚀"

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["file"]
    img = Image.open(file).resize((224,224))

    img_array = np.array(img)/255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = model.predict(img_array)
    result = classes[np.argmax(pred)]

    return jsonify({
        "prediction": result,
        "advice": get_recommendation(result)
    })

if __name__ == "__main__":
    app.run(debug=True)