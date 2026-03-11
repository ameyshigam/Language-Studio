from flask import Flask, render_template, request, jsonify
import pickle
import re
from deep_translator import GoogleTranslator

# Load ML model
model = pickle.load(open("LgModel.pkl","rb"))
cv = pickle.load(open("CV.pkl","rb"))

app = Flask(__name__)

def clean_function(text):
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'http\S+|www\S+|@\S+', ' ', text)
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


@app.route("/")
def home():
    return render_template("home.html")


# REAL TIME TRANSLATION API
@app.route("/translate", methods=["POST"])
def translate():
    data = request.json
    text = data["text"]
    source = data["source"]
    target = data["target"]

    translated = GoogleTranslator(source=source, target=target).translate(text)

    return jsonify({"translated": translated})


# LANGUAGE DETECTION
@app.route("/detect", methods=["POST"])
def detect():
    text = request.json["text"]

    clean = clean_function(text)
    vector = cv.transform([clean]).toarray()
    prediction = model.predict(vector)

    return jsonify({"language": prediction[0]})


if __name__ == "__main__":
    app.run(debug=True)