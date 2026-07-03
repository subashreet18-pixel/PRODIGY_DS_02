# Titanic Dataset — Data Cleaning & Exploratory Data Analysis

**Prodigy Infotech Data Science Internship — Task 2**

A complete, beginner-friendly project that cleans the Titanic dataset and performs
exploratory data analysis (EDA) to uncover patterns and relationships between
passenger attributes (age, gender, class, fare) and survival.

---

## Project Description

The sinking of the RMS Titanic is one of the most infamous shipwrecks in history.
This project analyzes the Titanic passenger dataset to:

- Understand the structure and quality of the raw data.
- Clean missing values and inconsistencies.
- Visually explore relationships between passenger characteristics and survival.
- Draw clear, data-backed observations about who was more likely to survive.

The project is implemented in Python using **Pandas** for data manipulation and
**Matplotlib** / **Seaborn** for visualization, and is organized as a Jupyter
notebook (`Titanic_EDA.ipynb`) with clear markdown section headings, so it runs
seamlessly in both **Google Colab** and **VS Code**.

---

## Dataset Overview

The dataset used is `train.csv` from the classic
[Kaggle Titanic: Machine Learning from Disaster](https://www.kaggle.com/c/titanic)
competition, containing 891 passenger records with the following columns:

| Column        | Description                                          |
|---------------|-------------------------------------------------------|
| PassengerId   | Unique ID for each passenger                          |
| Survived      | Survival (0 = No, 1 = Yes)                             |
| Pclass        | Ticket class (1 = 1st, 2 = 2nd, 3 = 3rd)               |
| Name          | Passenger name                                         |
| Sex           | Gender                                                  |
| Age           | Age in years                                            |
| SibSp         | # of siblings/spouses aboard the Titanic                |
| Parch         | # of parents/children aboard the Titanic                 |
| Ticket        | Ticket number                                           |
| Fare          | Passenger fare                                           |
| Cabin         | Cabin number                                             |
| Embarked      | Port of embarkation (C = Cherbourg, Q = Queenstown, S = Southampton) |

**Raw data quality issues identified:**
- `Age`: 177 missing values (~19.9%)
- `Cabin`: 687 missing values (~77.1%)
- `Embarked`: 2 missing values (~0.2%)

---

## Data Cleaning Steps

1. **Age** — missing values filled with the **median** age (28.0 years).
2. **Embarked** — missing values filled with the **mode** (most frequent port, `'S'`).
3. **Cabin** — column dropped entirely due to excessive missing data (>75%).
4. **Duplicates** — duplicate rows checked and removed (0 found in this dataset).

After cleaning, the dataset has **zero missing values** and is ready for analysis.

---

## Exploratory Data Analysis

The following visualizations were generated and saved to the `images/` folder:

1. **Survival Count** — overall number of passengers who survived vs. did not.
2. **Gender vs Survival** — survival broken down by gender.
3. **Passenger Class Distribution** — count of passengers per ticket class.
4. **Age Distribution** — histogram showing the spread of passenger ages.
5. **Fare Distribution** — histogram showing the spread of ticket fares.
6. **Correlation Heatmap** — correlation between numerical features, including `Survived`.

Each chart in the notebook is accompanied by a printed observation summarizing
the key takeaway.

---

## Key Findings

- **Overall survival rate** was about **38.4%** (342 of 891 passengers survived) —
  the majority of passengers did not survive.
- **Gender was the strongest predictor of survival**: women survived at a rate of
  **~74.2%**, compared to just **~18.9%** for men, reflecting the "women and
  children first" evacuation priority.
- **Passenger class mattered**: 3rd class passengers were the largest group
  (55.1% of all passengers) but had a lower survival rate than 1st and 2nd class.
- **Age**: most passengers were young adults; the median age was **28 years**, and
  the mean was **29.4 years**.
- **Fare**: the fare distribution is strongly **right-skewed** — most passengers
  paid low fares, while a minority (mostly 1st class) paid very high fares. Fare
  was mildly positively correlated with survival (**+0.26**), while `Pclass`
  was negatively correlated with survival (**-0.34**), reinforcing that
  socio-economic status influenced survival chances.

---

## Folder Structure

```
titanic_eda/
├── train.csv                  # Original raw dataset
├── titanic_cleaned.csv        # Cleaned dataset (generated after running the analysis)
├── Titanic_EDA.ipynb          # Main Jupyter notebook (data cleaning + EDA)
├── analysis.py                # Equivalent standalone Python script version
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation (this file)
└── images/                    # All generated EDA plots (PNG)
    ├── 01_survival_count.png
    ├── 02_gender_vs_survival.png
    ├── 03_pclass_distribution.png
    ├── 04_age_distribution.png
    ├── 05_fare_distribution.png
    └── 06_correlation_heatmap.png
```

---

## Installation & Usage

### 1. Clone / download the project
Make sure `train.csv` is placed in the project's root folder.

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the analysis

**Option A — Jupyter Notebook (recommended, works in Google Colab or VS Code):**
```bash
jupyter notebook Titanic_EDA.ipynb
```
In Google Colab, simply upload `Titanic_EDA.ipynb` and `train.csv`, then run all cells.

**Option B — Standalone Python script:**
```bash
python analysis.py
```
This prints all dataset info/statistics/observations to the console and saves every
chart to the `images/` folder automatically.

---

## Screenshots

Below are the plots generated by this project (also available individually inside `images/`).

### Survival Count
![Survival Count](images/01_survival_count.png)

### Gender vs Survival
![Gender vs Survival](images/02_gender_vs_survival.png)

### Passenger Class Distribution
![Passenger Class Distribution](images/03_pclass_distribution.png)

### Age Distribution
![Age Distribution](images/04_age_distribution.png)

### Fare Distribution
![Fare Distribution](images/05_fare_distribution.png)

### Correlation Heatmap
![Correlation Heatmap](images/06_correlation_heatmap.png)

---

## Tech Stack

- **Python 3**
- **Pandas** — data loading, cleaning, and manipulation
- **NumPy** — numerical operations
- **Matplotlib** & **Seaborn** — data visualization
- **Jupyter Notebook** — interactive analysis environment

---

## Author

Created as part of the **Prodigy Infotech Data Science Internship — Task 2**.
