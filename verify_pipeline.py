import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

# 1. Load data
df = pd.read_csv('credit_risk_dataset.csv')
print(f"Dataset shape: {df.shape}")

# 2. Feature Engineering
df['debt_to_income_ratio'] = df['loan_amnt'] / df['person_income']
df['emp_to_age_ratio'] = df['person_emp_length'] / df['person_age']

# 3. Define features
num_features = ['person_age', 'person_income', 'person_emp_length', 'loan_amnt', 
                'loan_int_rate', 'loan_percent_income', 'cb_person_cred_hist_length',
                'debt_to_income_ratio', 'emp_to_age_ratio']

cat_features = ['person_home_ownership', 'loan_intent', 'loan_grade', 'cb_person_default_on_file']

X = df[num_features + cat_features]
y = df['loan_status']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# 4. Preprocessing
num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', drop='first'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_transformer, num_features),
        ('cat', cat_transformer, cat_features)
    ]
)

# 5. Model Training
models = {
    'Logistic Regression': LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(class_weight='balanced', n_estimators=150, max_depth=10, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, max_depth=5, random_state=42)
}

pipelines = {}
for name, model in models.items():
    pipelines[name] = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', model)
    ])
    pipelines[name].fit(X_train, y_train)
    print(f"{name} trained successfully.")

# 6. Evaluation
for name, pipeline in pipelines.items():
    y_pred = pipeline.predict(X_test)
    print(f"\n=== {name} Evaluation ===")
    print(classification_report(y_test, y_pred))

# 7. Risk Scoring
best_model = pipelines['Gradient Boosting']
df['default_probability'] = best_model.predict_proba(df[num_features + cat_features])[:, 1]
df['credit_risk_score'] = 300 + (1 - df['default_probability']) * 550
df['credit_risk_score'] = df['credit_risk_score'].astype(int)

print("\nSample credit risk scores:")
print(df[['person_income', 'loan_amnt', 'default_probability', 'credit_risk_score']].head())
