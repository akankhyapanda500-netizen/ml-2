import numpy as np
import pandas as pd
import os

def generate_credit_data(n_samples=12000, random_state=42):
    np.random.seed(random_state)
    
    # 1. Age (20 to 80, skewed towards younger/middle aged)
    person_age = np.random.gamma(shape=5, scale=6, size=n_samples).astype(int) + 18
    person_age = np.clip(person_age, 20, 80)
    
    # 2. Income (log-normal distribution to be realistic)
    person_income = np.random.lognormal(mean=10.8, sigma=0.5, size=n_samples).astype(int)
    person_income = np.clip(person_income, 10000, 300000)
    
    # 3. Home Ownership
    home_options = ['RENT', 'MORTGAGE', 'OWN', 'OTHER']
    home_probs = [0.50, 0.40, 0.09, 0.01]
    person_home_ownership = np.random.choice(home_options, size=n_samples, p=home_probs)
    
    # 4. Employment Length (correlated with age, capped at age - 18)
    person_emp_length = []
    for age in person_age:
        max_emp = max(0, age - 18)
        if max_emp == 0:
            emp = 0
        else:
            emp = int(np.random.beta(1.5, 5) * max_emp)
        person_emp_length.append(emp)
    person_emp_length = np.array(person_emp_length)
    
    # Introduce some missing values in employment length (realistic for credit data)
    missing_emp_idx = np.random.choice(n_samples, size=int(n_samples * 0.05), replace=False)
    person_emp_length_float = person_emp_length.astype(float)
    person_emp_length_float[missing_emp_idx] = np.nan
    
    # 5. Loan Intent
    intents = ['PERSONAL', 'EDUCATION', 'MEDICAL', 'VENTURE', 'HOMEIMPROVEMENT', 'DEBTCONSOLIDATION']
    intent_probs = [0.18, 0.22, 0.20, 0.17, 0.11, 0.12]
    loan_intent = np.random.choice(intents, size=n_samples, p=intent_probs)
    
    # 6. Loan Grade (A to G, A is best)
    grades = ['A', 'B', 'C', 'D', 'E', 'F', 'G']
    grade_probs = [0.35, 0.30, 0.18, 0.10, 0.04, 0.02, 0.01]
    loan_grade = np.random.choice(grades, size=n_samples, p=grade_probs)
    
    # 7. Loan Amount (correlated with income, capped at 35000)
    loan_amnt = []
    for inc in person_income:
        # Loan amount is typically a fraction of income, say 5% to 40%
        pct = np.random.uniform(0.05, 0.40)
        amt = int(inc * pct)
        amt = np.clip(amt, 500, 35000)
        loan_amnt.append(amt)
    loan_amnt = np.array(loan_amnt)
    
    # 8. Interest Rate (highly correlated with Loan Grade)
    # A: 5-8%, B: 8-11%, C: 11-14%, D: 14-17%, E: 17-20%, F: 20-22%, G: 22-25%
    grade_to_int_range = {
        'A': (5.0, 8.5),
        'B': (8.5, 12.0),
        'C': (12.0, 15.5),
        'D': (15.5, 19.0),
        'E': (19.0, 22.0),
        'F': (22.0, 24.0),
        'G': (24.0, 27.5)
    }
    loan_int_rate = []
    for g in loan_grade:
        low, high = grade_to_int_range[g]
        loan_int_rate.append(round(np.random.uniform(low, high), 2))
    loan_int_rate = np.array(loan_int_rate)
    
    # Introduce some missing values in interest rate (realistic)
    missing_int_idx = np.random.choice(n_samples, size=int(n_samples * 0.08), replace=False)
    loan_int_rate[missing_int_idx] = np.nan
    
    # 9. Historical Default on File (correlated with loan grade)
    # Higher grades (D-G) are more likely to have a prior default
    cb_person_default_on_file = []
    for g in loan_grade:
        if g in ['A', 'B']:
            prob = 0.05
        elif g == 'C':
            prob = 0.15
        else:
            prob = 0.40
        cb_person_default_on_file.append(np.random.choice(['N', 'Y'], p=[1-prob, prob]))
    cb_person_default_on_file = np.array(cb_person_default_on_file)
    
    # 10. Credit History Length (correlated with age)
    cb_person_cred_hist_length = []
    for age in person_age:
        max_hist = max(2, age - 18)
        hist = int(np.random.uniform(2, max_hist))
        cb_person_cred_hist_length.append(hist)
    cb_person_cred_hist_length = np.array(cb_person_cred_hist_length)
    
    # Calculate Loan Percent Income
    loan_percent_income = np.round(loan_amnt / person_income, 4)
    
    # 11. Loan Status (0: Non-default, 1: Default)
    # We will compute a probability of default based on features, then sample
    prob_default = np.zeros(n_samples)
    
    for i in range(n_samples):
        p = 0.05  # baseline probability
        
        # Home ownership impact
        if person_home_ownership[i] == 'RENT':
            p += 0.08
        elif person_home_ownership[i] == 'MORTGAGE':
            p += 0.02
            
        # Income impact (lower income -> higher risk)
        if person_income[i] < 30000:
            p += 0.15
        elif person_income[i] < 60000:
            p += 0.07
            
        # Loan percent income impact
        p += loan_percent_income[i] * 0.35
        
        # Loan Grade impact
        grade_risk = {'A': 0.0, 'B': 0.05, 'C': 0.12, 'D': 0.25, 'E': 0.40, 'F': 0.55, 'G': 0.70}
        p += grade_risk[loan_grade[i]]
        
        # Prior default impact
        if cb_person_default_on_file[i] == 'Y':
            p += 0.20
            
        # Employment length impact (longer employment -> lower risk)
        emp = person_emp_length[i]
        if emp < 2:
            p += 0.05
        elif emp > 10:
            p -= 0.03
            
        # Interest rate impact
        rate = loan_int_rate[i]
        if not np.isnan(rate) and rate > 15:
            p += 0.10
            
        # Clip probability to [0.01, 0.99]
        prob_default[i] = np.clip(p, 0.01, 0.99)
        
    # Sample loan status based on computed probability
    loan_status = np.random.binomial(1, prob_default)
    
    # Create DataFrame
    df = pd.DataFrame({
        'person_age': person_age,
        'person_income': person_income,
        'person_home_ownership': person_home_ownership,
        'person_emp_length': person_emp_length_float,
        'loan_intent': loan_intent,
        'loan_grade': loan_grade,
        'loan_amnt': loan_amnt,
        'loan_int_rate': loan_int_rate,
        'loan_status': loan_status,
        'loan_percent_income': loan_percent_income,
        'cb_person_default_on_file': cb_person_default_on_file,
        'cb_person_cred_hist_length': cb_person_cred_hist_length
    })
    
    return df

if __name__ == '__main__':
    print("Generating synthetic credit risk dataset...")
    df = generate_credit_data(n_samples=12000)
    output_path = os.path.join(os.path.dirname(__file__), 'credit_risk_dataset.csv')
    df.to_csv(output_path, index=False)
    print(f"Dataset saved to {output_path}")
    print(f"Shape: {df.shape}")
    print(f"Defaults: {df['loan_status'].sum()} ({df['loan_status'].mean()*100:.2f}%)")
