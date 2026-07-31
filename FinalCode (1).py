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
from statsmodels.graphics.gofplots import qqplot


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
# Each figure opens in its own window. Close the window to let the script
# continue (plt.show waits until you close it in most setups).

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
plt.show()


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
plt.show()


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
plt.show()


# Figure D: correlation heatmap (after encoding)
corr = data.corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1)
plt.title("Correlation heatmap")
plt.tight_layout()
plt.show()


print("Figures shown (close each window when you are done to continue the script):")
print("  - Charges / log-charges histograms")
print("  - Age / BMI / children histograms")
print("  - Boxplots by smoker, sex, region")
print("  - Correlation heatmap")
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
print()


# -------------------------
# 6) Mean and median charges by subgroup (Table 3 in the report)
# -------------------------
# groupby("smoker") splits the rows into a "no" group and a "yes" group.
# Then .agg(["mean", "median", "count"]) gives us three numbers for each group.
# We do this for smoker, sex, and region.

print("Mean and median charges by smoker:")
print(data_raw.groupby("smoker")["charges"].agg(["mean", "median", "count"]).round(2))
print()

print("Mean and median charges by sex:")
print(data_raw.groupby("sex")["charges"].agg(["mean", "median", "count"]).round(2))
print()

print("Mean and median charges by region:")
print(data_raw.groupby("region")["charges"].agg(["mean", "median", "count"]).round(2))
print()


# -------------------------
# 7) Figure E: scatterplots colored by smoking status (Figure 4 in the report)
# -------------------------
# We want one scatter plot for each numeric predictor vs charges.
# Each point is colored red if the person is a smoker and blue if not.
# This makes it easy to see whether smoking is what separates the high-cost
# patients from the low-cost patients.

# Make a list of colors, one per row in the dataset.
point_colors = data_raw["smoker"].map({"yes": "red", "no": "blue"})

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.scatter(data_raw["age"], data_raw["charges"], c=point_colors, alpha=0.4, s=15)
plt.title("Charges vs Age (red = smoker, blue = non-smoker)")
plt.xlabel("Age")
plt.ylabel("Charges ($)")

plt.subplot(1, 3, 2)
plt.scatter(data_raw["bmi"], data_raw["charges"], c=point_colors, alpha=0.4, s=15)
plt.title("Charges vs BMI (red = smoker, blue = non-smoker)")
plt.xlabel("BMI")
plt.ylabel("Charges ($)")

plt.subplot(1, 3, 3)
plt.scatter(data_raw["children"], data_raw["charges"], c=point_colors, alpha=0.4, s=15)
plt.title("Charges vs Children (red = smoker, blue = non-smoker)")
plt.xlabel("Number of children")
plt.ylabel("Charges ($)")

plt.tight_layout()
plt.show()


# -------------------------
# 8) Add 95% confidence intervals to the coefficient table (Table 5 in the report)
# -------------------------
# ols_model.conf_int() returns the lower and upper 95% bounds for every
# coefficient. We attach those two columns to the coefficient table we already
# built, so the full table matches the one shown in the report.

confidence_intervals = ols_model.conf_int().round(2)
confidence_intervals.columns = ["ci_lower_95", "ci_upper_95"]

coef_table_with_ci = pd.concat([coef_table, confidence_intervals], axis=1)

print("Coefficient table with 95% confidence intervals:")
print(coef_table_with_ci)
print()


# -------------------------
# 9) Figure F: coefficient bar chart with error bars (Figure 6 in the report)
# -------------------------
# A horizontal bar for each coefficient (we skip the intercept so the chart is
# easier to read). The error bars show the width of the 95% confidence interval.
# If a bar's interval does not cross zero, the predictor is statistically
# significant.

# Drop the intercept row so the chart is not dominated by its large value.
coefs_no_intercept = coef_table_with_ci.drop("const")

# Sort from smallest to largest coefficient so the chart reads nicely.
coefs_no_intercept = coefs_no_intercept.sort_values("coefficient")

# Half the width of the CI is the size of the error bar on each side of the bar.
error_bar_size = (coefs_no_intercept["ci_upper_95"] - coefs_no_intercept["ci_lower_95"]) / 2

plt.figure(figsize=(9, 5))
plt.barh(
    coefs_no_intercept.index,
    coefs_no_intercept["coefficient"],
    xerr=error_bar_size,
    color="steelblue",
    edgecolor="white",
    capsize=4,
)
plt.axvline(0, color="black", linewidth=0.8, linestyle="--")
plt.title("Coefficients with 95% confidence intervals (no intercept)")
plt.xlabel("Coefficient (dollar change in charges per 1-unit increase)")
plt.tight_layout()
plt.show()


# -------------------------
# 10) Figure G: residual diagnostics (Figure 7 in the report)
# -------------------------
# Residuals are the differences between actual charges and predicted charges.
# We check three things:
#   - residuals vs fitted: should be a random cloud around 0 (no pattern)
#   - histogram of residuals: should look roughly bell-shaped
#   - Q-Q plot: points should follow the diagonal line if residuals are normal

fitted_values = ols_model.fittedvalues
residual_values = ols_model.resid

plt.figure(figsize=(16, 5))

plt.subplot(1, 3, 1)
plt.scatter(fitted_values, residual_values, alpha=0.35, s=12, color="steelblue")
plt.axhline(0, color="red", linewidth=1, linestyle="--")
plt.title("Residuals vs fitted values")
plt.xlabel("Fitted values ($)")
plt.ylabel("Residuals ($)")

plt.subplot(1, 3, 2)
plt.hist(residual_values, bins=50, color="mediumseagreen", edgecolor="white", linewidth=0.4)
plt.title("Histogram of residuals")
plt.xlabel("Residual ($)")
plt.ylabel("Frequency")

# qqplot needs an Axes object to draw on, so we grab one with plt.subplot().
qq_axis = plt.subplot(1, 3, 3)
qqplot(
    residual_values,
    line="s",
    ax=qq_axis,
    markerfacecolor="steelblue",
    markeredgecolor="steelblue",
    alpha=0.4,
    markersize=4,
)
plt.title("Normal Q-Q plot of residuals")

plt.tight_layout()
plt.show()

# Print the residual skewness (the report cites this number around 1.21).
residual_skewness = residual_values.skew()
print(f"Residual skewness: {round(residual_skewness, 4)}")
print()


# -------------------------
# 11) End of figures (interactive display)
# -------------------------
print("Remaining figures shown (scatter, coefficient plot, residuals):")
print("  - Scatterplots (age / BMI / children vs charges)")
print("  - Coefficient bar chart")
print("  - Residual diagnostics (3 panels)")
print()
