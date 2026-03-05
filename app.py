from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("viral_model.pkl")
columns = joblib.load("model_columns.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    input_df = pd.DataFrame([data])
    input_df = pd.get_dummies(input_df)

    input_df = input_df.reindex(columns=columns, fill_value=0)

    prediction = model.predict(input_df)[0]

    result_map = {0: "Low", 1: "Medium", 2: "High"}

    return jsonify({
        "Predicted_Engagement": result_map[prediction]
    })

if __name__ == "__main__":
    app.run(debug=True)