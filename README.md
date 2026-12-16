# Arbitrary Value Imputation in Machine Learning

[![Domain](https://img.shields.io/badge/Domain-Machine%20Learning-blue)](https://scikit-learn.org/)
[![Technique](https://img.shields.io/badge/Technique-Arbitrary%20Value%20Imputation-orange)](https://scikit-learn.org/stable/modules/impute.html)
[![Language](https://img.shields.io/badge/Language-Python-yellow)](https://www.python.org/)
[![Dataset](https://img.shields.io/badge/Dataset-Titanic%20Toy%20Dataset-green)](./titanic_toy.csv)

A practical exploration of missing-value handling techniques using Python, Pandas, and Scikit-learn. This project demonstrates **Arbitrary Value Imputation** and compares it with traditional statistical approaches such as mean and median imputation.

The objective is to understand how different imputation strategies affect feature distributions, variance, and the representation of missing information in machine learning datasets.

---

## Project Overview

Missing values are a common challenge in real-world machine learning datasets. Simply deleting incomplete records can result in information loss, while replacing missing observations with statistical values can change the original feature distribution.

**Arbitrary Value Imputation** is a preprocessing technique in which missing values are replaced with a predefined constant, such as `-1`, `-999`, or another suitable value.

Unlike mean or median imputation, which uses information from the observed feature values, arbitrary imputation introduces a user-defined replacement value.

This project uses a Titanic toy dataset (`titanic_toy.csv`) to explore different approaches to handling missing numerical values.

### Key Objectives

- Identify and quantify missing values in a dataset.
- Understand arbitrary constant imputation.
- Compare arbitrary imputation with mean and median imputation.
- Examine changes in feature distributions after imputation.
- Understand the impact of extreme replacement values on variance.
- Explore how imputed values can affect downstream machine learning models.

---

## What Is Arbitrary Value Imputation?

Arbitrary Value Imputation replaces missing observations with a predefined constant rather than calculating a statistical replacement from the available data.

For example, consider the following feature:

| Passenger | Age |
|---|---:|
| A | 22 |
| B | 35 |
| C | NaN |
| D | 28 |
| E | NaN |

If we choose `-1` as the arbitrary replacement value, the resulting feature becomes:

| Passenger | Age |
|---|---:|
| A | 22 |
| B | 35 |
| C | -1 |
| D | 28 |
| E | -1 |

Python implementation:

```python
data['Age'] = data['Age'].fillna(-1)
```

Using Scikit-learn:

```python
from sklearn.impute import SimpleImputer

imputer = SimpleImputer(
    strategy='constant',
    fill_value=-1
)

data[['Age']] = imputer.fit_transform(
    data[['Age']]
)
```

The replacement value should be selected carefully. It should be distinguishable from valid observations and appropriate for the feature's domain and downstream model.

---

## Imputation Techniques Explored

This project focuses on three approaches to numerical missing-value treatment.

### 1. Mean Imputation

Mean imputation replaces missing values with the arithmetic average of the observed values.

Formula:

\[
\text{Mean} = \frac{1}{n}\sum_{i=1}^{n}x_i
\]

Implementation:

```python
from sklearn.impute import SimpleImputer

mean_imputer = SimpleImputer(strategy='mean')

mean_imputed = mean_imputer.fit_transform(
    data[['Age']]
)
```

**Characteristics:**
- Uses the average of observed values.
- Can be affected by extreme observations.
- Often reduces feature variance.
- May be unsuitable for highly skewed distributions.

### 2. Median Imputation

Median imputation replaces missing observations with the middle value of the sorted observed values.

Implementation:

```python
median_imputer = SimpleImputer(strategy='median')

median_imputed = median_imputer.fit_transform(
    data[['Age']]
)
```

**Characteristics:**
- More robust to extreme observations than mean imputation.
- Useful for skewed numerical features.
- Can introduce an artificial concentration around the median.
- Does not preserve the full variability of the original feature.

### 3. Arbitrary Value Imputation

Arbitrary imputation replaces missing observations with a predefined constant.

Implementation:

```python
arbitrary_imputer = SimpleImputer(
    strategy='constant',
    fill_value=-999
)

arbitrary_imputed = arbitrary_imputer.fit_transform(
    data[['Age']]
)
```

**Characteristics:**
- Uses a fixed replacement value.
- Can make previously missing observations distinguishable from observed values.
- May introduce artificial outliers and distort variance.
- Requires careful consideration of the downstream estimator.

---

## Understanding Missing Data Mechanisms

Before choosing an imputation technique, it is important to understand why values are missing.

### 1. Missing Completely At Random (MCAR)

Missingness is independent of both observed and unobserved data.

Example: A random technical issue causes some records to lose their age values.

### 2. Missing At Random (MAR)

Missingness depends on other observed variables.

Example: Age information may be more frequently missing for a particular observed passenger group.

### 3. Missing Not At Random (MNAR)

Missingness depends on the missing value itself or other unobserved information.

Example: People with unusually high incomes may be less likely to disclose their income.

**Important:** Arbitrary Value Imputation does not identify whether data is MCAR, MAR, or MNAR. It only changes how missing observations are represented. A replacement value alone cannot recover the information that was not recorded.

---

## Project Workflow

The project follows a structured preprocessing and comparison workflow.

### Step 1: Load the Dataset

Load the Titanic toy dataset using Pandas.

```python
import pandas as pd
import numpy as np

data = pd.read_csv('titanic_toy.csv')

print(data.head())
print(data.info())
```

### Step 2: Identify Missing Values

Examine the number and percentage of missing observations.

```python
missing_count = data.isnull().sum()

missing_percentage = (
    data.isnull().mean() * 100
)

print(missing_count)
print(missing_percentage)
```

This helps identify which features require preprocessing.

### Step 3: Select Numerical Features

Identify numerical columns that contain missing observations, such as `Age` or `Fare`, based on the dataset.

### Step 4: Apply Statistical Imputation

Use mean and median strategies to create baseline imputed datasets.

### Step 5: Apply Arbitrary Value Imputation

Replace missing observations with selected constants such as `-1` or `-999`.

### Step 6: Compare Feature Distributions

Compare the original observed values with the imputed feature distributions.

Useful diagnostics include:

- Histograms.
- Kernel Density Estimate (KDE) plots.
- Mean and median comparisons.
- Variance and standard deviation.
- Minimum and maximum values.

### Step 7: Evaluate the Impact

Examine how the replacement values change the feature's numerical properties and how different estimators may interpret those values.

---

## Comparison of Imputation Strategies

| Evaluation Criteria | Mean Imputation | Median Imputation | Arbitrary Value Imputation |
|---|---|---|---|
| Replacement | Arithmetic mean | Middle value | Predefined constant |
| Outlier sensitivity | Relatively high | Relatively low | Depends on chosen constant |
| Missingness signal | Usually not preserved explicitly | Usually not preserved explicitly | Can be represented through sentinel |
| Variance | Often reduced | Can be reduced or distorted | Can change substantially |
| Distribution impact | Creates concentration around mean | Creates concentration around median | Can introduce an artificial extreme |
| Important consideration | Skewness and outliers | Repeated values | Sentinel choice and model compatibility |

## Impact on Machine Learning Models

Different machine learning algorithms may respond differently to arbitrary replacement values.

### Linear Models

Linear models can be sensitive to extreme replacement values because they influence the numerical relationships between features and the target.

A sentinel such as `-999` may create an artificial relationship or distort learned coefficients.

### Distance-Based Algorithms

Algorithms such as K-Nearest Neighbors depend on distances between observations.

Extreme replacement values can significantly affect those distances and therefore influence predictions.

### Tree-Based Models

Decision Trees and Random Forests can sometimes use a sentinel value to separate missing-value records from observed records.

However, this does not guarantee better performance. The usefulness of the approach depends on the missingness pattern, feature relationships, and model validation results.

### Missingness Indicators

An alternative is to create a separate binary feature indicating whether the original value was missing.

Example:

```python
data['Age_missing'] = data['Age'].isnull().astype(int)
```

This allows a model to distinguish originally missing observations from observed values without relying entirely on an extreme numerical sentinel.

---

## Advantages and Limitations

### Advantages

- Simple to implement.
- Preserves rows that would otherwise be removed.
- Allows missing observations to be represented using a consistent value.
- Can make missingness distinguishable when a suitable sentinel is selected.
- Useful for experimenting with different preprocessing strategies.

### Limitations

- Can introduce artificial outliers.
- May significantly distort feature variance.
- Can affect distance calculations and linear model coefficients.
- A poorly selected constant can overlap with valid observations.
- Does not recover the actual missing information.
- Does not automatically eliminate bias caused by the missing-data mechanism.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data loading and manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Missing-value imputation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Jupyter Notebook | Interactive experimentation |

## Repository Structure

```text
ML-Arbitrary-Value-Imputation/
│
├── ML-Arbitrary-Value-Imputation.py
├── titanic_toy.csv
└── README.md
```

*Update the Python filename above if the actual file in the repository uses a different name.*

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/mani787060/ML-Arbitrary-Value-Imputation.git

cd ML-Arbitrary-Value-Imputation
```

### 2. Install Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

### 3. Run the Project

If the repository contains a Python script:

```bash
python ML-Arbitrary-Value-Imputation.py
```

If you are using a Jupyter Notebook:

```bash
jupyter notebook
```

Open the relevant notebook and execute the cells to explore the imputation techniques and distribution comparisons.

---

## Key Learning Outcomes

By completing this project, you can understand:

- How to identify and quantify missing values.
- How arbitrary constant imputation works.
- The difference between mean, median, and arbitrary imputation.
- How imputation changes numerical distributions.
- Why extreme replacement values can affect machine learning models.
- How missingness indicators can preserve information about originally missing observations.
- Why imputation strategies should be evaluated rather than selected blindly.

## Future Improvements

- Compare arbitrary imputation with frequent-category imputation.
- Explore missingness indicators alongside constant replacement.
- Evaluate KNN and other advanced imputation methods.
- Compare downstream model performance using consistent train/test splits.
- Study the effect of different missingness percentages.
- Investigate the impact of MCAR, MAR, and MNAR patterns on imputation quality.

## Author

**Mani Ratan**

- GitHub: [@mani787060](https://github.com/mani787060)
- LinkedIn: [Mani Ratan](https://linkedin.com/in/mani-ratan-159963289)
- Kaggle: [mani787060](https://www.kaggle.com/mani787060)

---

**If you find this project useful, consider giving the repository a star!**
