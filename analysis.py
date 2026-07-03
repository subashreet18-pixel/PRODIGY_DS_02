"""
Titanic Dataset - Data Cleaning and Exploratory Data Analysis
Prodigy Infotech Data Science Internship - Task 2

This script performs the full analysis and saves all plots to the images/ folder.
It also prints the dataset info, summary statistics, and observations that are
used verbatim in the README and notebook.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ----------------------------------------------------------------------
# Setup
# ----------------------------------------------------------------------
sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 100
IMG_DIR = "images"
os.makedirs(IMG_DIR, exist_ok=True)

# ----------------------------------------------------------------------
# 1. Load Dataset
# ----------------------------------------------------------------------
df = pd.read_csv("train.csv")

print("=" * 70)
print("STEP 1: DATASET OVERVIEW")
print("=" * 70)

print("\n--- Shape of dataset ---")
print(df.shape)

print("\n--- First 5 rows ---")
print(df.head())

print("\n--- Data types & non-null counts (df.info()) ---")
df.info()

print("\n--- Missing values per column ---")
missing_before = df.isnull().sum()
print(missing_before[missing_before > 0])

print("\n--- Summary statistics (numerical columns) ---")
print(df.describe())

print("\n--- Summary statistics (categorical columns) ---")
print(df.describe(include=["object"]))

# ----------------------------------------------------------------------
# 2. Data Cleaning
# ----------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 2: DATA CLEANING")
print("=" * 70)

# 2.1 Fill missing Age values with the median age
median_age = df["Age"].median()
df["Age"] = df["Age"].fillna(median_age)
print(f"\nFilled {missing_before.get('Age', 0)} missing 'Age' values with median = {median_age}")

# 2.2 Fill missing Embarked values with the mode
mode_embarked = df["Embarked"].mode()[0]
df["Embarked"] = df["Embarked"].fillna(mode_embarked)
print(f"Filled {missing_before.get('Embarked', 0)} missing 'Embarked' values with mode = '{mode_embarked}'")

# 2.3 Drop the Cabin column (too many missing values to be useful)
cabin_missing_pct = missing_before.get("Cabin", 0) / len(df) * 100
df = df.drop(columns=["Cabin"])
print(f"Dropped 'Cabin' column ({cabin_missing_pct:.1f}% missing)")

# 2.4 Remove duplicate rows
dupes_before = df.duplicated().sum()
df = df.drop_duplicates()
print(f"Removed {dupes_before} duplicate rows")

print("\n--- Missing values after cleaning ---")
print(df.isnull().sum())

print(f"\n--- Final cleaned shape: {df.shape} ---")

# Save cleaned dataset for reference
df.to_csv("titanic_cleaned.csv", index=False)
print("\nSaved cleaned dataset as 'titanic_cleaned.csv'")

# ----------------------------------------------------------------------
# 3. Exploratory Data Analysis
# ----------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 3: EXPLORATORY DATA ANALYSIS")
print("=" * 70)

# 3.1 Survival Count
plt.figure(figsize=(6, 5))
ax = sns.countplot(data=df, x="Survived", hue="Survived", palette=["#e74c3c", "#2ecc71"], legend=False)
ax.set_xticks([0, 1])
ax.set_xticklabels(["Did Not Survive (0)", "Survived (1)"])
plt.title("Survival Count of Titanic Passengers", fontsize=14, fontweight="bold")
plt.xlabel("Survival Status")
plt.ylabel("Number of Passengers")
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom", fontsize=11)
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/01_survival_count.png")
plt.close()

survived_count = df["Survived"].sum()
total = len(df)
survival_rate = survived_count / total * 100
print(f"\n[Observation - Survival Count]")
print(f"Out of {total} passengers, {survived_count} survived ({survival_rate:.1f}%) "
      f"and {total - survived_count} did not survive ({100 - survival_rate:.1f}%). "
      f"The majority of passengers on board did not survive.")

# 3.2 Gender vs Survival
plt.figure(figsize=(6, 5))
ax = sns.countplot(data=df, x="Sex", hue="Survived", palette=["#e74c3c", "#2ecc71"])
plt.title("Survival Count by Gender", fontsize=14, fontweight="bold")
plt.xlabel("Gender")
plt.ylabel("Number of Passengers")
plt.legend(title="Survived", labels=["No", "Yes"])
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/02_gender_vs_survival.png")
plt.close()

female_rate = df[df["Sex"] == "female"]["Survived"].mean() * 100
male_rate = df[df["Sex"] == "male"]["Survived"].mean() * 100
print(f"\n[Observation - Gender vs Survival]")
print(f"Female survival rate: {female_rate:.1f}% | Male survival rate: {male_rate:.1f}%. "
      f"Women had a significantly higher chance of survival than men, "
      f"consistent with the 'women and children first' evacuation policy.")

# 3.3 Passenger Class Distribution
plt.figure(figsize=(6, 5))
ax = sns.countplot(data=df, x="Pclass", hue="Pclass", palette="Blues_d", legend=False)
plt.title("Passenger Class Distribution", fontsize=14, fontweight="bold")
plt.xlabel("Passenger Class (1 = 1st, 2 = 2nd, 3 = 3rd)")
plt.ylabel("Number of Passengers")
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom", fontsize=11)
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/03_pclass_distribution.png")
plt.close()

pclass_counts = df["Pclass"].value_counts().sort_index()
class3_pct = pclass_counts.get(3, 0) / total * 100
print(f"\n[Observation - Passenger Class Distribution]")
print(f"Class counts -> 1st: {pclass_counts.get(1,0)}, 2nd: {pclass_counts.get(2,0)}, 3rd: {pclass_counts.get(3,0)}. "
      f"Third class passengers made up the largest group ({class3_pct:.1f}% of all passengers).")

# 3.4 Age Distribution
plt.figure(figsize=(7, 5))
sns.histplot(df["Age"], bins=30, kde=True, color="#3498db")
plt.title("Age Distribution of Passengers", fontsize=14, fontweight="bold")
plt.xlabel("Age (years)")
plt.ylabel("Frequency")
plt.axvline(df["Age"].median(), color="red", linestyle="--", label=f"Median Age = {df['Age'].median():.0f}")
plt.legend()
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/04_age_distribution.png")
plt.close()

print(f"\n[Observation - Age Distribution]")
print(f"Median age is {df['Age'].median():.1f} and mean age is {df['Age'].mean():.1f}. "
      f"Most passengers were young adults between 20-40 years old, with a smaller "
      f"number of children and elderly passengers.")

# 3.5 Fare Distribution
plt.figure(figsize=(7, 5))
sns.histplot(df["Fare"], bins=40, kde=True, color="#9b59b6")
plt.title("Fare Distribution of Passengers", fontsize=14, fontweight="bold")
plt.xlabel("Fare ($)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/05_fare_distribution.png")
plt.close()

print(f"\n[Observation - Fare Distribution]")
print(f"Median fare is ${df['Fare'].median():.2f} and mean fare is ${df['Fare'].mean():.2f}. "
      f"The fare distribution is heavily right-skewed - most passengers paid lower fares, "
      f"while a small number of passengers paid very high fares (likely 1st class).")

# 3.6 Correlation Heatmap
plt.figure(figsize=(8, 6))
numeric_df = df.select_dtypes(include=[np.number]).drop(columns=["PassengerId"])
corr = numeric_df.corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5, square=True)
plt.title("Correlation Heatmap of Numerical Features", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/06_correlation_heatmap.png")
plt.close()

survived_fare_corr = corr.loc["Survived", "Fare"]
survived_pclass_corr = corr.loc["Survived", "Pclass"]
print(f"\n[Observation - Correlation Heatmap]")
print(f"'Survived' has a correlation of {survived_fare_corr:.2f} with 'Fare' (higher fare, "
      f"slightly higher survival chance) and {survived_pclass_corr:.2f} with 'Pclass' "
      f"(higher class number i.e. lower class, lower survival chance).")

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE - All plots saved in the 'images/' folder")
print("=" * 70)
