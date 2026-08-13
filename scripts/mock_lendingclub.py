import pandas as pd
import numpy as np
import datetime
import os

def generate_mock_lendingclub_data(num_samples=5000, output_path="data/raw/lending_club_mock.csv"):
    np.random.seed(42)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # issue_d (uniform distribution between 2015 and 2018)
    start_date = datetime.date(2015, 1, 1)
    end_date = datetime.date(2018, 12, 31)
    days_between = (end_date - start_date).days
    random_days = np.random.randint(0, days_between, num_samples)
    issue_d = [start_date + datetime.timedelta(days=int(d)) for d in random_days]

    # Generate allowed features
    loan_amnt = np.random.randint(1000, 40000, num_samples)
    term = np.random.choice([" 36 months", " 60 months"], num_samples)
    int_rate = np.random.uniform(5.0, 25.0, num_samples)
    int_rate_str = [f"{x:.2f}%" for x in int_rate]
    installment = loan_amnt * (int_rate / 100 / 12) / (1 - (1 + int_rate / 100 / 12) ** -36)
    grade = np.random.choice(["A", "B", "C", "D", "E", "F", "G"], num_samples)
    emp_length = np.random.choice(["< 1 year", "1 year", "3 years", "10+ years", "n/a"], num_samples)
    home_ownership = np.random.choice(["RENT", "OWN", "MORTGAGE"], num_samples)
    annual_inc = np.random.uniform(20000, 200000, num_samples)
    verification_status = np.random.choice(["Not Verified", "Source Verified", "Verified"], num_samples)
    dti = np.random.uniform(5.0, 40.0, num_samples)
    fico_range_low = np.random.randint(600, 800, num_samples)
    fico_range_high = fico_range_low + 4

    # Target generation (simulating realistic correlation but very strong for AUC > 0.7)
    # Higher risk = higher default prob
    risk_score = (int_rate - 5) / 20 * 5.0 + (40 - dti) / 35 * -4.0 + (800 - fico_range_low) / 200 * 5.0
    prob_default = 1 / (1 + np.exp(-risk_score)) # sigmoid
    default_flags = np.random.binomial(1, prob_default)

    target_map = {
        1: ["Charged Off", "Default", "Does not meet the credit policy. Status:Charged Off", "Late (31-120 days)"],
        0: ["Fully Paid", "Does not meet the credit policy. Status:Fully Paid"]
    }

    loan_status = [np.random.choice(target_map[flag]) for flag in default_flags]

    # Add some forbidden features (to ensure they get dropped)
    total_pymnt = loan_amnt * np.random.uniform(0.1, 1.2, num_samples)
    emp_title = ["Job_" + str(i) for i in range(num_samples)]

    df = pd.DataFrame({
        "id": range(1, num_samples + 1),
        "issue_d": issue_d,
        "loan_amnt": loan_amnt,
        "term": term,
        "int_rate": int_rate_str,
        "installment": installment,
        "grade": grade,
        "emp_length": emp_length,
        "home_ownership": home_ownership,
        "annual_inc": annual_inc,
        "verification_status": verification_status,
        "dti": dti,
        "fico_range_low": fico_range_low,
        "fico_range_high": fico_range_high,
        "loan_status": loan_status,
        "total_pymnt": total_pymnt,
        "emp_title": emp_title
    })

    # Add some right-censored statuses that should be dropped
    censored_statuses = ["Current", "In Grace Period", "Late (16-30 days)"]
    num_censored = int(num_samples * 0.1)
    df.loc[np.random.choice(df.index, num_censored, replace=False), "loan_status"] = np.random.choice(censored_statuses, num_censored)

    df.to_csv(output_path, index=False)
    print(f"Generated mock dataset with {num_samples} rows at {output_path}")

if __name__ == "__main__":
    generate_mock_lendingclub_data()
