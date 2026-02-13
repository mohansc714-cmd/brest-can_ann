from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, LabelEncoder
import os

app = Flask(__name__)

# Load and prepare scaler (since we didn't save it)
df = pd.read_csv('data.csv')
df = df.drop(columns=['id'])
if 'Unnamed: 32' in df.columns:
    df = df.drop(columns=['Unnamed: 32'])

le = LabelEncoder()
df['diagnosis'] = le.fit_transform(df['diagnosis'])
X = df.drop('diagnosis', axis=1)
scaler = StandardScaler()
scaler.fit(X)

# Load the trained model
model = tf.keras.models.load_model('breast_cancer_ann_model.h5')

@app.route('/')
def index():
    # Pass column names to the frontend for the form
    columns = X.columns.tolist()
    return render_template('index.html', columns=columns)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from form
        data = [float(request.form.get(col)) for col in X.columns]
        features = np.array([data])
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Predict
        prediction = model.predict(features_scaled)
        probability = float(prediction[0][0])
        result = "Malignant" if probability > 0.5 else "Benign"
        
        return jsonify({
            'result': result,
            'probability': f"{probability:.4f}",
            'confidence': f"{probability*100 if result == 'Malignant' else (1-probability)*100:.2f}%"
        })
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=7860)
