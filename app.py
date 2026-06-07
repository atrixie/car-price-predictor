from flask import Flask, render_template, request
import pandas as pd
import joblib
from datetime import datetime

app = Flask(__name__)

model = joblib.load("models/best_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    name = request.form["name"]
    company = request.form["company"]
    year = int(request.form["year"])
    kms = int(request.form["kms"])
    fuel = request.form["fuel"]

    current_year = datetime.now().year

    data = pd.DataFrame({
        "name":[name],
        "company":[company],
        "year":[year],
        "kms_driven":[kms],
        "fuel_type":[fuel],
        "car_age":[current_year-year]
    })

    prediction = model.predict(data)[0]

    return render_template(
        "index.html",
        prediction=round(prediction)
    )

if __name__ == "__main__":
    app.run(debug=True)