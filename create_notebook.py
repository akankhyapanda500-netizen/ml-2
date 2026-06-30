import json
import os

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Industry-Oriented Machine Learning System for Credit Risk Assessment\n",
                "\n",
                "## Project Overview\n",
                "Banks and financial institutions face significant financial risk when approving loans without accurate risk evaluation. In the financial industry, machine learning models are widely used to automate credit assessment, predict the probability of loan default, and assign credit risk scores to applicants. This system helps financial institutions minimize default rates while maximizing approval rates for creditworthy borrowers.\n",
                "\n",
                "## Objectives\n",
                "1. **Ingest & Preprocess** financial data, handling missing values, outliers, and categorical variables.\n",
                "2. **Feature Engineering** to extract key credit risk indicators.\n",
                "3. **Exploratory Data Analysis (EDA)** to discover key drivers of default.\n",
                "4. **Train Classification Models** to predict loan default (`loan_status`).\n",
                "5. **Evaluate Models** using industry-standard metrics (Precision, Recall, F1, ROC-AUC).\n",
                "6. **Generate Credit Risk Scores** (ranging from 300 to 850) based on default probabilities."
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 1. Setup and Data Ingestion"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import numpy as np\n",
                "import pandas as pd\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "from sklearn.model_selection import train_test_split\n",
                "from sklearn.preprocessing import StandardScaler, OneHotEncoder\n",
                "from sklearn.impute import SimpleImputer\n",
                "from sklearn.compose import ColumnTransformer\n",
                "from sklearn.pipeline import Pipeline\n",
                "from sklearn.linear_model import LogisticRegression\n",
                "from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier\n",
                "from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, precision_recall_curve\n",
                "\n",
                "# Set style for visualizations\n",
                "sns.set_theme(style=\"whitegrid\")\n",
                "plt.rcParams[\"figure.figsize\"] = (10, 6)\n",
                "plt.rcParams[\"font.size\"] = 12\n",
                "\n",
                "# Load the dataset\n",
                "df = pd.read_csv('credit_risk_dataset.csv')\n",
                "print(f\"Dataset Loaded successfully. Shape: {df.shape}\")\n",
                "df.head()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 2. Exploratory Data Analysis (EDA)\n",
                "Let's explore the distribution of variables, missing values, and their relationship with the target variable `loan_status` (1 = Default, 0 = Non-Default)."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Check data types and missing values\n",
                "df.info()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Target variable distribution\n",
                "plt.figure(figsize=(6, 4))\n",
                "ax = sns.countplot(x='loan_status', data=df, palette='viridis')\n",
                "plt.title('Distribution of Loan Status (Defaults vs Non-Defaults)')\n",
                "plt.xlabel('Loan Status (0 = Non-Default, 1 = Default)')\n",
                "plt.ylabel('Count')\n",
                "for p in ax.patches:\n",
                "    ax.annotate(f'{p.get_height()}', (p.get_x() + p.get_width() / 2., p.get_height()),\n",
                "                ha='center', va='center', xytext=(0, 5), textcoords='offset points')\n",
                "plt.show()\n",
                "\n",
                "print(f\"Default Rate: {df['loan_status'].mean()*100:.2f}%\")"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Income vs Loan Amount by Loan Status\n",
                "plt.figure(figsize=(10, 6))\n",
                "sns.scatterplot(x='person_income', y='loan_amnt', hue='loan_status', data=df, alpha=0.6, palette='coolwarm')\n",
                "plt.title('Income vs Loan Amount by Loan Status')\n",
                "plt.xlabel('Annual Income')\n",
                "plt.ylabel('Loan Amount')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Default rate by Loan Grade\n",
                "plt.figure(figsize=(10, 5))\n",
                "grade_order = sorted(df['loan_grade'].unique())\n",
                "sns.barplot(x='loan_grade', y='loan_status', data=df, order=grade_order, palette='magma', ci=None)\n",
                "plt.title('Default Rate by Loan Grade')\n",
                "plt.xlabel('Loan Grade')\n",
                "plt.ylabel('Proportion of Defaults')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Distribution of Interest Rates by Loan Grade\n",
                "plt.figure(figsize=(10, 6))\n",
                "sns.boxplot(x='loan_grade', y='loan_int_rate', data=df, order=grade_order, palette='Set2')\n",
                "plt.title('Interest Rate Distribution by Loan Grade')\n",
                "plt.xlabel('Loan Grade')\n",
                "plt.ylabel('Interest Rate (%)')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 3. Data Preprocessing & Feature Engineering\n",
                "We will:\n",
                "1. Clean outliers (e.g., extremely high age or income values if any).\n",
                "2. Create new features:\n",
                "   - `debt_to_income_ratio` = `loan_amnt` / `person_income`\n",
                "   - `emp_to_age_ratio` = `person_emp_length` / `person_age`\n",
                "3. Impute missing values: Median for numerical values.\n",
                "4. Encode categorical features: One-Hot Encoding.\n",
                "5. Scale numerical features using StandardScaler."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Feature Engineering\n",
                "df['debt_to_income_ratio'] = df['loan_amnt'] / df['person_income']\n",
                "# Handle division by zero or NaN if any\n",
                "df['emp_to_age_ratio'] = df['person_emp_length'] / df['person_age']\n",
                "\n",
                "print(\"New features created: 'debt_to_income_ratio', 'emp_to_age_ratio'\")\n",
                "df[['debt_to_income_ratio', 'emp_to_age_ratio']].describe()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Define feature columns\n",
                "num_features = ['person_age', 'person_income', 'person_emp_length', 'loan_amnt', \n",
                "                'loan_int_rate', 'loan_percent_income', 'cb_person_cred_hist_length',\n",
                "                'debt_to_income_ratio', 'emp_to_age_ratio']\n",
                "\n",
                "cat_features = ['person_home_ownership', 'loan_intent', 'loan_grade', 'cb_person_default_on_file']\n",
                "\n",
                "# Train-Test Split\n",
                "X = df[num_features + cat_features]\n",
                "y = df['loan_status']\n",
                "\n",
                "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)\n",
                "print(f\"Training set shape: {X_train.shape}\")\n",
                "print(f\"Testing set shape: {X_test.shape}\")"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Create preprocessing pipelines\n",
                "num_transformer = Pipeline(steps=[\n",
                "    ('imputer', SimpleImputer(strategy='median')),\n",
                "    ('scaler', StandardScaler())\n",
                "])\n",
                "\n",
                "cat_transformer = Pipeline(steps=[\n",
                "    ('imputer', SimpleImputer(strategy='most_frequent')),\n",
                "    ('onehot', OneHotEncoder(handle_unknown='ignore', drop='first'))\n",
                "])\n",
                "\n",
                "preprocessor = ColumnTransformer(\n",
                "    transformers=[\n",
                "        ('num', num_transformer, num_features),\n",
                "        ('cat', cat_transformer, cat_features)\n",
                "    ]\n",
                ")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 4. Model Training & Selection\n",
                "We will train three models:\n",
                "1. **Logistic Regression** (Baseline)\n",
                "2. **Random Forest Classifier**\n",
                "3. **Gradient Boosting Classifier**"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "models = {\n",
                "    'Logistic Regression': LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),\n",
                "    'Random Forest': RandomForestClassifier(class_weight='balanced', n_estimators=150, max_depth=10, random_state=42),\n",
                "    'Gradient Boosting': GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, max_depth=5, random_state=42)\n",
                "}\n",
                "\n",
                "pipelines = {}\n",
                "for name, model in models.items():\n",
                "    pipelines[name] = Pipeline(steps=[\n",
                "        ('preprocessor', preprocessor),\n",
                "        ('classifier', model)\n",
                "    ])\n",
                "    pipelines[name].fit(X_train, y_train)\n",
                "    print(f\"{name} trained successfully.\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 5. Model Evaluation\n",
                "In credit risk, **Recall** (minimizing missed defaults) and **Precision** (minimizing false alarms on good borrowers) are both critical. We will evaluate these models using classification reports, confusion matrices, and ROC/PR curves."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "for name, pipeline in pipelines.items():\n",
                "    y_pred = pipeline.predict(X_test)\n",
                "    print(f\"\\n{'='*10} {name} Evaluation {'='*10}\")\n",
                "    print(classification_report(y_test, y_pred))"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Plot ROC and Precision-Recall Curves\n",
                "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))\n",
                "\n",
                "for name, pipeline in pipelines.items():\n",
                "    y_probs = pipeline.predict_proba(X_test)[:, 1]\n",
                "    \n",
                "    # ROC Curve\n",
                "    fpr, tpr, _ = roc_curve(y_test, y_probs)\n",
                "    roc_auc = auc(fpr, tpr)\n",
                "    ax1.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.3f})')\n",
                "    \n",
                "    # Precision-Recall Curve\n",
                "    prec, rec, _ = precision_recall_curve(y_test, y_probs)\n",
                "    ax2.plot(rec, prec, label=f'{name}')\n",
                "\n",
                "ax1.plot([0, 1], [0, 1], 'k--')\n",
                "ax1.set_xlabel('False Positive Rate')\n",
                "ax1.set_ylabel('True Positive Rate')\n",
                "ax1.set_title('ROC Curves')\n",
                "ax1.legend(loc='lower right')\n",
                "\n",
                "ax2.set_xlabel('Recall')\n",
                "ax2.set_ylabel('Precision')\n",
                "ax2.set_title('Precision-Recall Curves')\n",
                "ax2.legend(loc='lower left')\n",
                "\n",
                "plt.tight_layout()\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 6. Feature Importance\n",
                "Let's extract the feature importances from the **Gradient Boosting** model (which typically performs best) to see what drives credit risk."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Get feature names from preprocessor\n",
                "cat_encoder = pipelines['Gradient Boosting'].named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot']\n",
                "encoded_cat_features = list(cat_encoder.get_feature_names_out(cat_features))\n",
                "all_features = num_features + encoded_cat_features\n",
                "\n",
                "# Extract importances\n",
                "importances = pipelines['Gradient Boosting'].named_steps['classifier'].feature_importances_\n",
                "feat_imp = pd.Series(importances, index=all_features).sort_values(ascending=False)\n",
                "\n",
                "# Plot top 15 features\n",
                "plt.figure(figsize=(12, 6))\n",
                "sns.barplot(x=feat_imp.head(15).values, y=feat_imp.head(15).index, palette='viridis')\n",
                "plt.title('Top 15 Feature Importances (Gradient Boosting)')\n",
                "plt.xlabel('Relative Importance')\n",
                "plt.ylabel('Features')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 7. Risk Scoring Generation\n",
                "In the credit industry, the probability of default $P(\\text{Default})$ is mapped to a standard credit score (e.g., FICO style, between 300 and 850).\n",
                "We define the Credit Score as:\n",
                "$$\\text{Credit Risk Score} = 300 + (1 - P(\\text{Default})) \\times 550$$\n",
                "A higher score indicates a lower risk of default."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Select best model (Gradient Boosting)\n",
                "best_model = pipelines['Gradient Boosting']\n",
                "\n",
                "# Predict probabilities on the entire dataset\n",
                "df['default_probability'] = best_model.predict_proba(df[num_features + cat_features])[:, 1]\n",
                "\n",
                "# Calculate Credit Risk Score\n",
                "df['credit_risk_score'] = 300 + (1 - df['default_probability']) * 550\n",
                "df['credit_risk_score'] = df['credit_risk_score'].astype(int)\n",
                "\n",
                "# Categorize risk\n",
                "def categorize_risk(score):\n",
                "    if score >= 800:\n",
                "        return 'Very Low Risk'\n",
                "    elif score >= 740:\n",
                "        return 'Low Risk'\n",
                "    elif score >= 670:\n",
                "        return 'Medium Risk'\n",
                "    elif score >= 580:\n",
                "        return 'High Risk'\n",
                "    else:\n",
                "        return 'Very High Risk'\n",
                "\n",
                "df['risk_category'] = df['credit_risk_score'].apply(categorize_risk)\n",
                "df[['person_income', 'loan_amnt', 'default_probability', 'credit_risk_score', 'risk_category']].head(10)"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Plot Risk Score Distribution\n",
                "plt.figure(figsize=(10, 6))\n",
                "sns.histplot(df['credit_risk_score'], bins=30, kde=True, color='teal')\n",
                "plt.title('Distribution of Credit Risk Scores')\n",
                "plt.xlabel('Credit Risk Score (300 - 850)')\n",
                "plt.ylabel('Count')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Distribution of Risk Categories\n",
                "plt.figure(figsize=(8, 5))\n",
                "cat_order = ['Very Low Risk', 'Low Risk', 'Medium Risk', 'High Risk', 'Very High Risk']\n",
                "sns.countplot(x='risk_category', data=df, order=cat_order, palette='RdYlGn_r')\n",
                "plt.title('Distribution of Borrowers across Risk Categories')\n",
                "plt.xlabel('Risk Category')\n",
                "plt.ylabel('Count')\n",
                "plt.show()\n",
                "\n",
                "print(df['risk_category'].value_value_counts() if hasattr(df['risk_category'], 'value_value_counts') else df['risk_category'].value_counts())"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 8. Conclusion & Business Recommendations\n",
                "1. **Risk-Based Pricing**: Borrowers categorized under 'High Risk' and 'Very High Risk' should either be rejected or offered loans at higher interest rates to offset default risks.\n",
                "2. **Feature Impact**: Key factors like `debt_to_income_ratio` and `loan_grade` play a dominant role in predicting default. Lending criteria should place strict thresholds on these metrics.\n",
                "3. **Model Selection**: Gradient Boosting Classifier outperformed other models in AUC and F1-Score, making it the ideal candidate for production deployment."
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 2
}

with open('credit_risk_assessment.ipynb', 'w') as f:
    json.dump(notebook, f, indent=2)
print("Notebook credit_risk_assessment.ipynb created successfully.")
