import os
from flask import Flask, request, jsonify
import joblib
import pandas as pd
from google.cloud import firestore
import shap
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Load your model, scaler, and label encoders
model = joblib.load('lapse_model.joblib')
scaler = joblib.load('scaler.joblib')
label_encoders = joblib.load('label_encoders.joblib')

# Initialize Firestore client
db = firestore.Client()

# Initialize SHAP explainer
explainer = shap.TreeExplainer(model)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    input_df = pd.DataFrame([data])

    # Ensure all expected features are present
    expected_features = scaler.feature_names_in_ if hasattr(scaler, 'feature_names_in_') else input_df.columns
    for col in expected_features:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[expected_features]

    # Apply label encoding for categorical features
    for col, le in label_encoders.items():
        if col in input_df.columns:
            try:
                input_df[col] = le.transform(input_df[col])
            except Exception:
                # If unseen category, assign first known category encoding
                input_df[col] = le.transform([le.classes_[0]])[0]

    # Scale the data
    input_scaled = scaler.transform(input_df)

    # Make prediction and probability score
    pred = model.predict(input_scaled)
    pred_prob = model.predict_proba(input_scaled)[0, 1]

    # Generate SHAP values for explainability
    shap_values = explainer.shap_values(input_scaled)
    explanation = dict(zip(expected_features, shap_values[0].tolist()))

    # Save prediction and input to Firestore with timestamp
    db.collection('predictions').add({
        'input': data,
        'prediction': int(pred[0]),
        'risk_score': float(pred_prob),
        'explanation': explanation,
        'timestamp': firestore.SERVER_TIMESTAMP
    })

    return jsonify({
        'prediction': int(pred[0]),
        'risk_score': float(pred_prob),
        'explanation': explanation
    })

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8080))
    app.run(host='0.0.0.0', port=port)
