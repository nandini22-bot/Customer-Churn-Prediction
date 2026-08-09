# Customer Churn Prediction Machine Learning Web Application

A complete, beginner-friendly machine learning web application built using **Python, Flask, and Scikit-Learn** that predicts whether a telecom customer is likely to **churn (leave the service)** or **stay** based on their demographic profile, subscription contracts, activated services, and billing details.

---

## 1. Project Title
**Customer Churn Predictor & Analytics Portal**

## 2. Project Overview
This application serves as an end-to-end data science and machine learning project. It includes a backend ML pipeline (for dataset loading, cleaning, preprocessing, model training, and comparison), an interactive web front-end form for entering customer records, and an analytics dashboard showcasing exploratory data visualizations and classification metrics.

## 3. Problem Statement
Customer churn occurs when subscribers stop doing business with a company. For subscription-based business models (like telecom, SaaS, or utilities), acquiring new customers is significantly more expensive than retaining existing ones. Predicting high-risk customers before they leave allows businesses to deploy targeted retention campaigns (discounts, contract negotiations, service updates) to preserve revenue.

## 4. Objectives
* Build a machine learning classification pipeline to predict customer churn.
* Compare two classic models (**Logistic Regression** and **Decision Tree Classifier**) and automatically deploy the best performing one.
* Build a responsive, user-friendly Flask web interface for predictions.
* Visualize dataset patterns and key model coefficients in an analytics dashboard.
* Expose a JSON REST API endpoint `/predict` for programmatic CRM integration.

## 5. Features
* **Interactive Prediction Form**: Enter 18 customer features to receive instant predictions.
* **Smart Autocomplete**: Assistive features in JavaScript to predict Total Charges based on monthly charges and tenure.
* **Risk Score Visualization**: Displays predictions categorized as **⚠️ Customer is likely to churn** or **✅ Customer is likely to stay** with corresponding confidence percentages.
* **Insights and Explanations**: Uses predictive coefficients to provide a text description explaining *why* the customer is marked at risk.
* **KPI Analytics Dashboard**: Renders real-time dataset statistics (churn rates, averages) and evaluation tables.
* **Advanced Chart Grid**: Displays high-fidelity plots of EDA and model performance (Confusion Matrix, ROC curves, Feature Importance).

## 6. Technologies Used
* **Backend Framework**: Flask 3.1.3
* **Data Processing**: Pandas, NumPy
* **Machine Learning**: Scikit-Learn 1.7.2
* **Data Serialization**: Joblib
* **Visualizations**: Matplotlib, Seaborn
* **Frontend**: HTML5, Vanilla CSS3, JavaScript (ES6)

---

## 7. Dataset Information
The application is trained on the publicly available **IBM Telco Customer Churn dataset** (containing 7,043 customer entries).

| Feature Column | Type | Description |
| :--- | :--- | :--- |
| **gender** | Categorical | Male or Female |
| **SeniorCitizen** | Categorical | Whether the customer is a senior citizen (1, 0) |
| **Partner** | Categorical | Whether the customer has a partner (Yes, No) |
| **Dependents** | Categorical | Whether the customer has dependents (Yes, No) |
| **tenure** | Numeric | Number of months the customer has stayed with the company |
| **PhoneService** | Categorical | Whether the customer has a phone service (Yes, No) |
| **MultipleLines** | Categorical | Whether the customer has multiple lines (Yes, No, No phone service) |
| **InternetService** | Categorical | Customer's internet service provider (DSL, Fiber optic, No) |
| **OnlineSecurity** | Categorical | Whether the customer has online security (Yes, No, No internet service) |
| **OnlineBackup** | Categorical | Whether the customer has online backup (Yes, No, No internet service) |
| **DeviceProtection** | Categorical | Whether the customer has device protection (Yes, No, No internet service) |
| **TechSupport** | Categorical | Whether the customer has tech support (Yes, No, No internet service) |
| **StreamingTV** | Categorical | Whether the customer has streaming TV (Yes, No, No internet service) |
| **StreamingMovies** | Categorical | Whether the customer has streaming movies (Yes, No, No internet service) |
| **Contract** | Categorical | The contract term of the customer (Month-to-month, One year, Two year) |
| **PaperlessBilling** | Categorical | Whether the customer has paperless billing (Yes, No) |
| **PaymentMethod** | Categorical | The customer's payment method |
| **MonthlyCharges** | Numeric | The amount charged to the customer monthly |
| **TotalCharges** | Numeric | The total amount charged to the customer |
| **Churn (Target)** | Categorical | Yes (customer churned), No (customer stayed) |

---

## 8. Machine Learning Algorithms
1. **Logistic Regression (Primary Model)**
   * A linear model that estimates the probability of binary classes using a logistic function.
   * *Strengths*: Highly interpretable, runs quickly, fits linear decision boundaries perfectly.
   * *Hyperparameters*: `max_iter=1000`, `random_state=42`.
2. **Decision Tree Classifier (Comparison Model)**
   * A non-linear model that partitions the data using a tree structure based on features that minimize information entropy or Gini impurity.
   * *Strengths*: Detects complex interactions between variables automatically.
   * *Hyperparameters*: `max_depth=5`, `random_state=42`.

---

## 9. Data Preprocessing
To prevent **data leakage**, the pipeline splits the dataset *before* performing any transformations, fitting the scaler and encoder *only* on the training set:
* **Missing Value Handling**: Converts spaces in `TotalCharges` to `NaN`, then drops the missing records (11 rows out of 7,043).
* **Feature Removal**: Excludes `customerID` since it is a random string identifier.
* **Numerical Scaling**: Uses `StandardScaler` on `tenure`, `MonthlyCharges`, and `TotalCharges` to standardize numerical variables to mean 0 and variance 1.
* **Categorical Encoding**: Uses `OneHotEncoder(drop='first')` to convert categorical variables into binary dummy columns.

---

## 10. Exploratory Data Analysis (EDA)
Running the EDA script downloads the dataset and saves plots to `visualizations/`:
* **Churn Rate**: ~26.58% of customers left. This shows the target variable is imbalanced.
* **Contracts**: Month-to-month contracts have a **42.71% churn rate**, compared to just **2.85%** for two-year contracts.
* **Tenure**: Newly acquired customers (low tenure) represent the highest risk for churn.

---

## 11. Model Training
Run the training script to split the dataset, fit the preprocessor, train both estimators, compare their metrics, and serialize the preprocessor and the best-performing model using `joblib`.

## 12. Model Evaluation
The models are evaluated on a held-out test split (20% of the dataset) using:
* **Accuracy**: The ratio of correct predictions.
* **Precision**: Out of all predicted churners, what percentage actually churned.
* **Recall (Sensitivity)**: Out of all actual churners, what percentage did the model capture.
* **F1-Score**: Harmonic mean of Precision and Recall.
* **ROC-AUC**: Receiver Operating Characteristic Area Under the Curve (quantifies model class-separation capabilities).

### 💡 Why Accuracy Alone is Insufficient for Churn Prediction
In imbalanced datasets, accuracy can be a deceptive metric. In our dataset, the overall churn rate is **26.58%**, which means **73.42%** of customers stayed. 

If a naive model simply predicts "No Churn" (customer will stay) for every single record, it will achieve **73.42% accuracy**. However, this model is completely useless because its **Recall is 0%**—it fails to identify a single customer who is about to leave. 

For a business, the cost of a **False Negative** (failing to identify a customer about to churn) is high, because you lose that customer forever. The cost of a **False Positive** (offering a discount to a loyal customer who wasn't going to leave anyway) is much lower. Therefore, we optimize for a model that maximizes the **F1-Score** and **Recall**, while maintaining high **Precision** and a strong **ROC-AUC** score.

---

## 13. Feature Importance (Predictive Associations)
* **Logistic Regression Coefficients**: Features with positive coefficients (e.g. Fiber Optic Internet service, Month-to-month contract) are associated with *increased* churn probability. Features with negative coefficients (e.g. Long tenure, Two-year contract) are associated with *decreased* churn risk.
* **Decision Tree Feature Importance**: Measures Gini split reductions.
* Visualized inside `visualizations/feature_importance.png`.

---

## 14. Project Architecture
The project is split into clean modules separating data cleaning, model training, web routing, and frontend design:

```mermaid
graph TD
    A[IBM Telco Churn CSV] -->|analysis/eda.py| B[EDA Visualizations]
    A -->|training/train_model.py| C[Data Splitting & Preprocessing]
    C -->|Fits| D[Standard Scaler / OHE Pipeline]
    C -->|Trains| E[Logistic Regression & Decision Tree]
    E -->|Selects Best| F[Saved Models & Pipeline .pkl]
    F -->|training/evaluate_model.py| G[Evaluation Charts & metrics.json]
    F & G -->|app.py| H[Flask Web App & POST /predict API]
    H -->|templates/index.html| I[Prediction UI]
    H -->|templates/dashboard.html| J[Analytical Dashboard]
```

---

## 15. Folder Structure
```
customer-churn-prediction/
├── app.py                     # Flask application entry point
├── requirements.txt           # Python package dependencies
├── README.md                  # Detailed project documentation
│
├── dataset/
│   └── customer_churn.csv     # Local downloaded dataset
│
├── model/
│   ├── churn_model.pkl         # Production ML model (best selected)
│   ├── logistic_regression.pkl # Serialized Logistic Regression
│   ├── decision_tree.pkl       # Serialized Decision Tree Classifier
│   ├── preprocessor.pkl       # Preprocessing ColumnTransformer pipeline
│   ├── test_dataset.pkl       # Serialized test split (reproducible evaluations)
│   ├── feature_names.pkl      # Preprocessed feature column names
│   └── metrics.json           # Calculated evaluation metrics
│
├── training/
│   ├── train_model.py         # Trains models and serialized pickles
│   └── evaluate_model.py      # Evaluates models and generates curves
│
├── analysis/
│   └── eda.py                 # Downloads dataset and exports initial charts
│
├── templates/
│   ├── index.html             # Customer form page
│   └── dashboard.html         # Performance and EDA metrics dashboard
│
├── static/
│   ├── css/
│   │   └── style.css          # Customized styles
│   └── js/
│       └── script.js          # Forms verification and AJAX calls
│
└── visualizations/            # Folder storing generated visualization charts
    ├── churn_distribution.png
    ├── churn_by_contract.png
    ├── churn_by_tenure.png
    ├── confusion_matrix.png
    ├── roc_curve.png
    └── feature_importance.png
```

---

## 16. Installation Instructions
Ensure you have Python 3 installed. Install the dependencies using `pip`:

```bash
# Clone or navigate to the project directory
cd "Customer Churn Prediction"

# Install requirements
pip install -r requirements.txt
```

---

## 17. How to Train the Model
The data download, cleaning, training, and evaluation are split into simple python commands:

```bash
# 1. Download dataset and generate Exploratory Data Analysis (EDA) charts
python analysis/eda.py

# 2. Train Logistic Regression and Decision Tree models
python training/train_model.py

# 3. Evaluate models on the test set, output comparison metrics, and save evaluation charts
python training/evaluate_model.py
```

---

## 18. How to Run the Flask Application
Run the Flask server:

```bash
python app.py
```
Open a browser and navigate to: **`http://localhost:5000`**

---

## 19. API Documentation

### POST `/predict`
Accepts a JSON payload containing customer details and returns the predicted churn classification (`Churn` / `No Churn`) along with the prediction probability.

* **URL**: `/predict`
* **Method**: `POST`
* **Content-Type**: `application/json`

#### Example Request:
```json
{
  "gender": "Female",
  "senior_citizen": 0,
  "partner": "Yes",
  "dependents": "No",
  "tenure": 5,
  "phone_service": "Yes",
  "internet_service": "Fiber optic",
  "online_security": "No",
  "online_backup": "No",
  "device_protection": "No",
  "tech_support": "No",
  "streaming_tv": "Yes",
  "streaming_movies": "Yes",
  "contract": "Month-to-month",
  "paperless_billing": "Yes",
  "payment_method": "Electronic check",
  "monthly_charges": 85.5,
  "total_charges": 427.5
}
```

#### Example Response:
```json
{
  "prediction": "Churn",
  "churn_probability": 0.78,
  "model_used": "Logistic Regression",
  "explanation": "Customer exhibits higher risk factors for churn, particularly having a flexible Month-to-month contract, a short tenure of only 5 months, using Fiber Optic internet service."
}
```

---

## 20. Example Prediction Profiles
* **High Churn Risk Customer Profile**:
  - Tenure: `3` months, Monthly Charges: `95.5`, Contract: `Month-to-month`, Internet Service: `Fiber optic`, Tech Support: `No`.
  - Predicted Result: **⚠️ Customer is likely to churn** (~78% - 85% probability).
* **Low Churn Risk Customer Profile**:
  - Tenure: `65` months, Monthly Charges: `20.5`, Contract: `Two year`, Internet Service: `No`, Tech Support: `No internet service`.
  - Predicted Result: **✅ Customer is likely to stay** (~1% - 3% probability).

---

## 21. Screenshots
Once trained, the application serves:
1. `index.html` at `http://localhost:5000/` containing the customer information form and prediction panel.
2. `dashboard.html` at `http://localhost:5000/dashboard` containing the business KPIs, model comparison table, and charts.

---

## 22. Limitations
* **Imbalanced Data**: Although F1-score optimization was used, the dataset remains imbalanced.
* **Static Features**: The model represents customer status at a static point in time and does not capture dynamic service events or usage drops.
* **No Linear Relationships Assumption**: Logistic regression assumes linear relationships in log-odds, which might miss multi-variable interactions.

## 23. Future Improvements
* **Advanced Algorithms**: Test boosting methods (XGBoost, LightGBM, Random Forest) for higher recall rates.
* **Feature Engineering**: Create features representing customer cost-to-charge ratios or contract tenure fractions.
* **Dynamic Time Series Integration**: Use sequential usage metrics (data/calls usage trend over last 3 months) to detect sudden customer drops.
