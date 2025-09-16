import numpy as np
import pandas as pd
from scipy import stats

# -----------------------------
# Example Data Creation
# -----------------------------
np.random.seed(42)  # reproducibility

# Simulate 100 patients
num_patients = 100

# Simulate heart disease presence: 50 yes, 50 no
heart_disease = np.array(['yes']*50 + ['no']*50)

# Simulate cholesterol levels (mg/dl)
# Patients with heart disease tend to have higher cholesterol
chol_hd = np.random.normal(loc=250, scale=30, size=50)  # yes_hd
chol_no_hd = np.random.normal(loc=230, scale=25, size=50)  # no_hd

# Simulate fasting blood sugar: 1 if >120 mg/dl, else 0
# Patients with heart disease slightly more likely to have high fbs
fbs_hd = np.random.binomial(1, 0.15, 50)
fbs_no_hd = np.random.binomial(1, 0.05, 50)

# Combine into a single DataFrame
heart = pd.DataFrame({
    'heart_disease': heart_disease,
    'chol': np.concatenate([chol_hd, chol_no_hd]),
    'fbs': np.concatenate([fbs_hd, fbs_no_hd])
})

# Split into yes_hd and no_hd
yes_hd = heart[heart['heart_disease'] == 'yes']
no_hd = heart[heart['heart_disease'] == 'no']

# -----------------------------
# Cholesterol Analysis
# -----------------------------
# 1. Cholesterol levels for heart disease patients
chol_hd = yes_hd['chol']

# 2. Mean cholesterol
mean_chol_hd = np.mean(chol_hd)
print(f"Mean cholesterol (heart disease patients): {mean_chol_hd:.2f} mg/dl")

# 3-4. Hypothesis test: H0 = 240, H1 = >240
t_stat, p_two_sided = stats.ttest_1samp(chol_hd, 240)
p_one_sided = p_two_sided / 2
print(f"One-sided p-value: {p_one_sided:.4f}")

# Repeat for patients without heart disease
chol_no_hd = no_hd['chol']
mean_chol_no_hd = np.mean(chol_no_hd)
print(f"Mean cholesterol (no heart disease): {mean_chol_no_hd:.2f} mg/dl")

t_stat_no, p_two_sided_no = stats.ttest_1samp(chol_no_hd, 240)
p_one_sided_no = p_two_sided_no / 2
print(f"One-sided p-value (no_hd): {p_one_sided_no:.4f}")

# -----------------------------
# Fasting Blood Sugar Analysis
# -----------------------------
num_patients = len(heart)
print(f"Number of patients: {num_patients}")

num_highfbs_patients = heart['fbs'].sum()
print(f"Number of patients with fbs > 120 mg/dl: {num_highfbs_patients}")

# Expected number if 8% of population
expected_highfbs = 0.08 * num_patients
print(f"Expected number of high fbs patients (8%): {expected_highfbs:.2f}")

# Hypothesis test: H0: p = 0.08, H1: p > 0.08
# Using binomial test approximation
p_val_fbs = stats.binom_test(num_highfbs_patients, n=num_patients, p=0.08, alternative='greater')
print(f"p-value for high fbs proportion test: {p_val_fbs:.4f}")
