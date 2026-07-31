"""
Beginner-Friendly AMS 325 Insurance Regression Project Code

What this script does (in plain English):
1) Loads the insurance dataset (CSV)
2) Checks for missing values and prints simple summary tables
3) Converts categorical columns into numeric columns (encoding)
4) Creates a few basic EDA figures and saves them to the Output/ folder
5) Fits ONE multivariate linear regression model (OLS) and prints the results

Notes:
- This script is NOT optimized for speed.
- It avoids advanced patterns (few imports, no custom functions, no complicated formatting).
"""

import os

# Matplotlib tries to write a cache folder in the user's home directory.
# In some locked-down environments (like sandboxed runners), that path is not writable.
# We set a local, writable cache folder inside this project before importing matplotlib.
os.environ["MPLCONFIGDIR"] = os.path.join(os.getcwd(), "Output", "mpl-cache")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm


# -------------------------
# 0) Make sure Output/ exists
# -------------------------
os.makedirs("Output", exist_ok=True)
os.makedirs(os.path.join("Output", "mpl-cache"), exist_ok=True)


# -------------------------
# 1) Load the dataset
# -------------------------
data_raw = pd.read_csv("Data/insurance.csv")

print("Dataset shape (rows, columns):", data_raw.shape)
print()

print("First 10 rows:")
print(data_raw.head(10))
print()


# -------------------------
# 2) Basic cleaning checks
# -------------------------
print("Missing values in each column:")
print(data_raw.isnull().sum())
print()

# Simple numeric summary table
numeric_columns = ["age", "bmi", "children", "charges"]
print("Descriptive statistics (numeric columns):")
print(data_raw[numeric_columns].describe())
print()

# Categorical frequency tables
categorical_columns = ["sex", "smoker", "region"]
for col in categorical_columns:
    print(f"Counts for {col}:")
    print(data_raw[col].value_counts())
    print()


# -------------------------
# 3) Encode categorical variables (turn text into numbers)
# -------------------------
data = data_raw.copy()

# sex: female -> 0, male -> 1
data["sex"] = data["sex"].map({"female": 0, "male": 1})

# smoker: no -> 0, yes -> 1
data["smoker"] = data["smoker"].map({"no": 0, "yes": 1})

# region: one-hot encoding
# drop_first=True drops the first category alphabetically ("northeast") as the baseline.
region_dummies = pd.get_dummies(data["region"], prefix="region", drop_first=True).astype(int)
data = pd.concat([data.drop(columns=["region"]), region_dummies], axis=1)

print("Columns after encoding:")
print(list(data.columns))
print()


# -------------------------
# 4) EDA Figures
# -------------------------

# Figure A: distribution of charges (raw and log)
charges_skew = data_raw["charges"].skew()
log_charges_skew = np.log(data_raw["charges"]).skew()

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.hist(data_raw["charges"], bins=50, color="steelblue", edgecolor="white", linewidth=0.4)
plt.title(f"Charges (skew={charges_skew:.2f})")
plt.xlabel("Annual charges ($)")
plt.ylabel("Frequency")

plt.subplot(1, 2, 2)
plt.hist(np.log(data_raw["charges"]), bins=50, color="darkorange", edgecolor="white", linewidth=0.4)
plt.title(f"log(Charges) (skew={log_charges_skew:.2f})")
plt.xlabel("log(Annual charges)")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig("Output/beginner_fig_charges_distribution.png", bbox_inches="tight")
plt.close()


# Figure B: distributions of age, bmi, children
plt.figure(figsize=(14, 4))

plt.subplot(1, 3, 1)
plt.hist(data_raw["age"], bins=20, color="steelblue", edgecolor="white", linewidth=0.4)
plt.title("Age distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")

plt.subplot(1, 3, 2)
plt.hist(data_raw["bmi"], bins=30, color="mediumseagreen", edgecolor="white", linewidth=0.4)
plt.axvline(30, color="red", linestyle="--", linewidth=1)
plt.title("BMI distribution")
plt.xlabel("BMI")
plt.ylabel("Frequency")

plt.subplot(1, 3, 3)
plt.hist(data_raw["children"], bins=range(0, 7), color="mediumpurple", edgecolor="white", linewidth=0.4, align="left")
plt.title("Children distribution")
plt.xlabel("Number of children")
plt.ylabel("Frequency")
plt.xticks(range(0, 6))

plt.tight_layout()
plt.savefig("Output/beginner_fig_predictor_distributions.png", bbox_inches="tight")
plt.close()


# Figure C: charges by smoker / sex / region (boxplots)
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
sns.boxplot(data=data_raw, x="smoker", y="charges", order=["no", "yes"])
plt.title("Charges by smoker")
plt.xlabel("Smoker")
plt.ylabel("Charges ($)")

plt.subplot(1, 3, 2)
sns.boxplot(data=data_raw, x="sex", y="charges")
plt.title("Charges by sex")
plt.xlabel("Sex")
plt.ylabel("Charges ($)")

plt.subplot(1, 3, 3)
region_order = ["northeast", "northwest", "southeast", "southwest"]
sns.boxplot(data=data_raw, x="region", y="charges", order=region_order)
plt.title("Charges by region")
plt.xlabel("Region")
plt.ylabel("Charges ($)")
plt.xticks(rotation=15)

plt.tight_layout()
plt.savefig("Output/beginner_fig_charges_by_category.png", bbox_inches="tight")
plt.close()


# Figure D: correlation heatmap (after encoding)
corr = data.corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1)
plt.title("Correlation heatmap")
plt.tight_layout()
plt.savefig("Output/beginner_fig_correlation_heatmap.png", bbox_inches="tight")
plt.close()


print("Saved EDA figures to Output/:")
print("- Output/beginner_fig_charges_distribution.png")
print("- Output/beginner_fig_predictor_distributions.png")
print("- Output/beginner_fig_charges_by_category.png")
print("- Output/beginner_fig_correlation_heatmap.png")
print()


# -------------------------
# 5) Build the OLS regression model
# -------------------------

# y is the target (what we predict)
y = data["charges"]

# X is the set of predictors
X = data.drop(columns=["charges"])

# Add intercept term (constant)
X_with_intercept = sm.add_constant(X)

ols_model = sm.OLS(y, X_with_intercept).fit()

print("OLS Model Fit (high-level):")
print("R-squared:", round(ols_model.rsquared, 4))
print("Adjusted R-squared:", round(ols_model.rsquared_adj, 4))
print()

# Make a simple coefficient table
coef_table = pd.DataFrame(
    {
        "coefficient": ols_model.params,
        "std_error": ols_model.bse,
        "p_value": ols_model.pvalues,
    }
).round({"coefficient": 2, "std_error": 2, "p_value": 4})

print("Coefficient table:")
print(coef_table)
print()

# Save the full model summary (useful to paste into a report appendix)
with open("Output/beginner_ols_summary.txt", "w") as f:
    f.write(ols_model.summary().as_text())

print("Saved: Output/beginner_ols_summary.txt")

