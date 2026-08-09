import os
import json
import joblib
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, render_template, send_from_directory

# Initialize Flask App
app = Flask(__name__)

# Define Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'model')
DATASET_PATH = os.path.join(BASE_DIR, 'dataset', 'customer_churn.csv')
METRICS_PATH = os.path.join(MODEL_DIR, 'metrics.json')
META_PATH = os.path.join(MODEL_DIR, 'model_meta.txt')

# Global variables for loaded models
preprocessor = None
churn_model = None
metrics_data = {}
selected_model_name = "Logistic Regression"
dataset_stats = {}

def load_resources():
    global preprocessor, churn_model, metrics_data, selected_model_name, dataset_stats
    
    # 1. Load preprocessor and model
    preprocessor_path = os.path.join(MODEL_DIR, 'preprocessor.pkl')
    model_path = os.path.join(MODEL_DIR, 'churn_model.pkl')
    
    if not os.path.exists(preprocessor_path) or not os.path.exists(model_path):
        print("WARNING: Model files not found. Please train models first using training/train_model.py.")
        preprocessor = None
        churn_model = None
    else:
        preprocessor = joblib.load(preprocessor_path)
        churn_model = joblib.load(model_path)
        print("Model and preprocessor loaded successfully.")
        
    # 2. Load model metadata
    if os.path.exists(META_PATH):
        with open(META_PATH, 'r') as f:
            for line in f:
                if ':' in line:
                    k, v = line.strip().split(':')
                    if k == 'best_model':
                        selected_model_name = v
                        
    # 3. Load calculated metrics
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, 'r') as f:
            metrics_data = json.load(f)
    else:
        metrics_data = {}
        
    # 4. Load basic stats from the dataset
    if os.path.exists(DATASET_PATH):
        try:
            df = pd.read_csv(DATASET_PATH)
            df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].replace(' ', np.nan), errors='coerce')
            df = df.dropna(subset=['TotalCharges'])
            
            total_customers = len(df)
            churned = len(df[df['Churn'] == 'Yes'])
            churn_rate = (churned / total_customers) * 100
            
            dataset_stats = {
                "total_customers": total_customers,
                "churned_customers": churned,
                "churn_rate": round(churn_rate, 2),
                "avg_monthly_charges": round(float(df['MonthlyCharges'].mean()), 2),
                "avg_tenure": round(float(df['tenure'].mean()), 1)
            }
        except Exception as e:
            print(f"Error loading dataset stats: {e}")
            dataset_stats = {}
    else:
        dataset_stats = {}

# Initial load of resources
load_resources()

def map_input_to_df(data):
    """Maps custom snake_case or CamelCase JSON/form inputs to pandas DataFrame with appropriate types."""
    key_mapping = {
        'gender': 'gender',
        'SeniorCitizen': 'SeniorCitizen', 'senior_citizen': 'SeniorCitizen',
        'Partner': 'Partner', 'partner': 'Partner',
        'Dependents': 'Dependents', 'dependents': 'Dependents',
        'tenure': 'tenure',
        'PhoneService': 'PhoneService', 'phone_service': 'PhoneService',
        'MultipleLines': 'MultipleLines', 'multiple_lines': 'MultipleLines',
        'InternetService': 'InternetService', 'internet_service': 'InternetService',
        'OnlineSecurity': 'OnlineSecurity', 'online_security': 'OnlineSecurity',
        'OnlineBackup': 'OnlineBackup', 'online_backup': 'OnlineBackup',
        'DeviceProtection': 'DeviceProtection', 'device_protection': 'DeviceProtection',
        'TechSupport': 'TechSupport', 'tech_support': 'TechSupport',
        'StreamingTV': 'StreamingTV', 'streaming_tv': 'StreamingTV',
        'StreamingMovies': 'StreamingMovies', 'streaming_movies': 'StreamingMovies',
        'Contract': 'Contract', 'contract': 'Contract',
        'PaperlessBilling': 'PaperlessBilling', 'paperless_billing': 'PaperlessBilling',
        'PaymentMethod': 'PaymentMethod', 'payment_method': 'PaymentMethod',
        'MonthlyCharges': 'MonthlyCharges', 'monthly_charges': 'MonthlyCharges',
        'TotalCharges': 'TotalCharges', 'total_charges': 'TotalCharges'
    }
    
    mapped_data = {}
    for user_key, value in data.items():
        if user_key in key_mapping:
            mapped_data[key_mapping[user_key]] = value
            
    # Set default values for missing columns
    required_cols = [
        'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure', 
        'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity', 
        'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 
        'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod', 
        'MonthlyCharges', 'TotalCharges'
    ]
    
    for col in required_cols:
        if col not in mapped_data:
            if col in ['tenure', 'MonthlyCharges', 'TotalCharges']:
                mapped_data[col] = 0.0
            elif col == 'SeniorCitizen':
                mapped_data[col] = '0'
            elif col == 'MultipleLines' and mapped_data.get('PhoneService') == 'No':
                mapped_data[col] = 'No phone service'
            elif col in ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies'] and mapped_data.get('InternetService') == 'No':
                mapped_data[col] = 'No internet service'
            else:
                mapped_data[col] = 'No'
                
    df = pd.DataFrame([mapped_data])
    
    # Cast variables to matching training formats
    df['SeniorCitizen'] = df['SeniorCitizen'].astype(str)
    df['tenure'] = pd.to_numeric(df['tenure'], errors='coerce').fillna(0).astype(int)
    df['MonthlyCharges'] = pd.to_numeric(df['MonthlyCharges'], errors='coerce').fillna(0.0).astype(float)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0.0).astype(float)
    
    return df

@app.route('/')
def home():
    """Renders the prediction homepage."""
    # Ensure resources are loaded (useful if trained after app startup)
    if churn_model is None or preprocessor is None:
        load_resources()
    
    model_loaded = (churn_model is not None and preprocessor is not None)
    return render_template('index.html', model_loaded=model_loaded, model_name=selected_model_name)

@app.route('/dashboard')
def dashboard():
    """Renders the analytics dashboard."""
    if churn_model is None or preprocessor is None:
        load_resources()
        
    model_loaded = (churn_model is not None and preprocessor is not None)
    
    # Extract selected model metrics
    selected_metrics = {}
    if model_loaded and selected_model_name in metrics_data:
        selected_metrics = metrics_data[selected_model_name]
        
    return render_template(
        'dashboard.html', 
        model_loaded=model_loaded,
        model_name=selected_model_name,
        metrics=metrics_data,
        selected_metrics=selected_metrics,
        stats=dataset_stats
    )

@app.route('/predict', methods=['POST'])
def predict():
    """Predict API endpoint that accepts customer details and returns prediction/probability."""
    if churn_model is None or preprocessor is None:
        load_resources()
        if churn_model is None or preprocessor is None:
            return jsonify({"error": "Machine learning model files are missing on the server. Please run training/train_model.py first."}), 500
            
    try:
        # Determine request content type (JSON or Form)
        if request.is_json:
            input_data = request.get_json()
        else:
            input_data = request.form.to_dict()
            
        if not input_data:
            return jsonify({"error": "No input data provided."}), 400
            
        # Parse inputs into a pandas DataFrame
        df = map_input_to_df(input_data)
        
        # Verify inputs: MonthlyCharges and TotalCharges must be positive numeric values
        if df['tenure'].iloc[0] < 0:
            return jsonify({"error": "Tenure cannot be negative."}), 400
        if df['MonthlyCharges'].iloc[0] < 0:
            return jsonify({"error": "Monthly charges cannot be negative."}), 400
        if df['TotalCharges'].iloc[0] < 0:
            return jsonify({"error": "Total charges cannot be negative."}), 400
            
        # Run preprocessing and prediction
        features_processed = preprocessor.transform(df)
        prediction_class = int(churn_model.predict(features_processed)[0])
        churn_prob = float(churn_model.predict_proba(features_processed)[0][1])
        
        prediction_label = "Churn" if prediction_class == 1 else "No Churn"
        
        # Add prediction insights based on coefficient impact for explaining prediction
        explanation = ""
        contract = df['Contract'].iloc[0]
        tenure = df['tenure'].iloc[0]
        internet = df['InternetService'].iloc[0]
        tech_support = df['TechSupport'].iloc[0]
        
        # Build explanation
        factors = []
        if contract == 'Month-to-month':
            factors.append("having a flexible Month-to-month contract")
        if tenure < 12:
            factors.append(f"a short tenure of only {tenure} months")
        if internet == 'Fiber optic':
            factors.append("using Fiber Optic internet service")
        if tech_support == 'No':
            factors.append("not having Technical Support enabled")
            
        if prediction_class == 1:
            explanation = "Customer exhibits higher risk factors for churn, particularly " + ", ".join(factors[:3]) + "."
        else:
            # Positive factors
            positives = []
            if contract in ['One year', 'Two year']:
                positives.append("a long-term contract")
            if tenure > 24:
                positives.append("established tenure")
            if tech_support == 'Yes':
                positives.append("technical support active")
            
            if positives:
                explanation = "Customer shows strong engagement signals, such as " + ", ".join(positives) + "."
            else:
                explanation = "Customer indicators are stable and within standard parameters."
        
        response = {
            "prediction": prediction_label,
            "churn_probability": round(churn_prob, 2),
            "model_used": selected_model_name,
            "explanation": explanation
        }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({"error": f"An error occurred during prediction: {str(e)}"}), 500

@app.route('/visualizations/<path:filename>')
def send_visualization(filename):
    return send_from_directory(os.path.join(BASE_DIR, 'visualizations'), filename)

if __name__ == "__main__":
    # Start the Flask development server
    app.run(debug=True, host='0.0.0.0', port=5000)
