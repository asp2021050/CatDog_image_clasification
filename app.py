from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)

model = load_model("animal_model.keras")

with open("labels.txt", "r") as f:
    classes = [line.strip() for line in f.readlines()]

print("Loaded classes:", classes)


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():

    file = request.files['image']

    filepath = "static/" + file.filename
    file.save(filepath)

    img = image.load_img(filepath, target_size=(224, 224))
    img = image.img_to_array(img)

    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)

    print("Raw prediction:", prediction)

    # ✅ BETTER accuracy calculation
    predicted_class = np.argmax(prediction)
    confidence = prediction[0][predicted_class] * 100

    result = classes[predicted_class]

    return render_template(
        "index.html",
        prediction=result,
        confidence=round(confidence, 2),
        image=filepath
    )


if __name__ == "__main__":
   app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))