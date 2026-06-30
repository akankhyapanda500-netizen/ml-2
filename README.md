# Industry-Oriented Machine Learning System for Credit Risk Assessment

This repository contains a complete, end-to-end Machine Learning system designed to evaluate credit risk and predict the probability of loan default for financial institutions. 

## 📌 Business Problem & Objective
Lending is one of the most critical revenue sources for banks, but it comes with the inherent risk of borrower default. Manual credit underwriting is slow, subjective, and prone to human error. 

**Objective:** Build a robust machine learning pipeline to:
1. Predict the probability of loan default (`loan_status`).
2. Generate an industry-standard **Credit Risk Score** (ranging from 300 to 850) for each applicant.
3. Categorize applicants into risk tiers (Very Low, Low, Medium, High, Very High Risk) to enable automated decision-making and risk-based pricing.

---

## 📊 Dataset Features
The system utilizes a financial credit dataset (`credit_risk_dataset.csv`) containing 12,000 applicant profiles with the following features:

| Feature Name | Description | Type |
| :--- | :--- | :--- |
| `person_age` | Age of the borrower | Numerical |
| `person_income` | Annual income of the borrower | Numerical |
| `person_home_ownership` | Home ownership status (RENT, MORTGAGE, OWN, OTHER) | Categorical |
| `person_emp_length` | Employment length in years | Numerical |
| `loan_intent` | Purpose of the loan (PERSONAL, EDUCATION, MEDICAL, etc.) | Categorical |
| `loan_grade` | Credit grade assigned to the loan (A to G) | Categorical |
| `loan_amnt` | Total loan amount requested | Numerical |
| `loan_int_rate` | Interest rate of the loan | Numerical |
| `loan_percent_income` | Loan amount as a percentage of annual income | Numerical |
| `cb_person_default_on_file` | Historical default on file (Y/N) | Categorical |
| `cb_person_cred_hist_length` | Length of credit history in years | Numerical |
| **`loan_status` (Target)** | Default status (0 = Non-Default, 1 = Default) | Binary |

---

## 🛠️ Pipeline Architecture & Methodology

### 1. Data Preprocessing & Feature Engineering
* **Imputation**: Median imputation for missing numerical features (`person_emp_length`, `loan_int_rate`) to handle missing data robustly without introducing bias.
* **Feature Scaling**: `StandardScaler` applied to all numerical features.
* **Categorical Encoding**: `OneHotEncoder` (with `drop='first'`) applied to categorical features.
* **Feature Engineering**:
  * `debt_to_income_ratio`: `loan_amnt` / `person_income`
  * `emp_to_age_ratio`: `person_emp_length` / `person_age`

### 2. Model Training & Selection
We trained and compared three classification algorithms:
1. **Logistic Regression** (Baseline with class weight balancing)
2. **Random Forest Classifier** (Ensemble method with depth tuning)
3. **Gradient Boosting Classifier** (Advanced boosting method)

### 3. Credit Risk Scoring
Default probabilities $P(\text{Default})$ output by the best-performing model are mapped to a credit score using:
$$\text{Credit Risk Score} = 300 + (1 - P(\text{Default})) \times 550$$

Borrowers are then classified into risk tiers:
* **Very Low Risk**: 800 - 850
* **Low Risk**: 740 - 799
* **Medium Risk**: 670 - 739
* **High Risk**: 580 - 669
* **Very High Risk**: 300 - 579

---

## 🚀 How to Run the Project

### Prerequisites
Ensure you have Python installed along with the required libraries:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### Execution Steps
1. **Generate the Dataset**:
   Run the data generator script to create the synthetic credit risk dataset:
   ```bash
   python generate_data.py
   ```
2. **Run the Notebook**:
   Open and run the Jupyter Notebook to train the models and generate the risk scores:
   ```bash
   jupyter notebook credit_risk_assessment.ipynb
   ```
