from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load Models and Scaler
# defined at module level
pass_model = None
gpa_model = None
cgpa_model = None
scaler = None

def load_models():
    global pass_model, gpa_model, cgpa_model, scaler
    try:
        pass_model = joblib.load('model_pass.pkl')
        gpa_model = joblib.load('model_gpa.pkl')
        cgpa_model = joblib.load('model_cgpa.pkl')
        scaler = joblib.load('scaler.pkl')
        print("All models and scaler loaded successfully.")
        return True
    except Exception as e:
        print(f"Error loading models: {e}")
        return False

# Initial load
load_models()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # access globals
    global pass_model, gpa_model, cgpa_model, scaler

    # detailed check
    if pass_model is None or gpa_model is None or cgpa_model is None or scaler is None:
        if not load_models():
             return jsonify({'error': 'Models not loaded. Please contact administrator.'}), 500

    try:
        if request.is_json:
            data = request.get_json()
            cgpa = float(data.get('cgpa'))
            prev_gpa = float(data.get('prev_gpa'))
        else:
            cgpa = float(request.form.get('cgpa'))
            prev_gpa = float(request.form.get('prev_gpa'))

        if not (0 <= cgpa <= 10) or not (0 <= prev_gpa <= 10):
             return jsonify({'error': 'Grades must be between 0.0 and 10.0'}), 400

        # Preprocess input
        input_data = np.array([[cgpa, prev_gpa]])
        input_scaled = scaler.transform(input_data)

        # 1. Predict Pass Probability
        probability = pass_model.predict_proba(input_scaled)[0][1]
        percentage = round(probability * 100, 2)
        
        # 2. Predict Next GPA
        pred_gpa = gpa_model.predict(input_scaled)[0]
        pred_gpa = round(float(np.clip(pred_gpa, 0.0, 10.0)), 2)

        # 3. Predict Next CGPA
        pred_cgpa = cgpa_model.predict(input_scaled)[0]
        pred_cgpa = round(float(np.clip(pred_cgpa, 0.0, 10.0)), 2)

        # Determine Status
        status = "High Chance of Passing" if probability > 0.6 else "At Risk" if probability < 0.4 else "Moderate Chance"

        # Generate Explanation
        explanation = []
        if cgpa > 7.5:
            explanation.append("Your strong CGPA is a significant positive factor.")
        elif cgpa < 5.0:
            explanation.append("Your current CGPA suggests you may need to put in extra effort.")
        
        if prev_gpa > cgpa:
            explanation.append("Your recent performance is improving your trend.")
        
        explanation.append(f"We project a semester GPA of {pred_gpa} associated with this performance.")

        return jsonify({
            'probability': percentage,
            'status': status,
            'explanation': " ".join(explanation),
            'predicted_gpa': pred_gpa,
            'predicted_cgpa': pred_cgpa
        })

    except ValueError:
        return jsonify({'error': 'Invalid input values. Please enter numbers.'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
