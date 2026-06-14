from flask import Flask, request, render_template
import joblib
import numpy as np
from PIL import Image
import io

app = Flask(__name__)
model = joblib.load("savedmodel.pth")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["image"]
    img = Image.open(io.BytesIO(file.read())).convert("L").resize((64, 64))
    img_array = np.array(img).flatten().reshape(1, -1) / 255.0
    prediction = model.predict(img_array)[0]
    return render_template("index.html", prediction=int(prediction))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)