# Sonar Rock vs Mine Classification using Logistic Regression

## Project Overview

This Machine Learning project uses Logistic Regression to classify sonar signals as either:

* Rock (R)
* Mine (M)

The model is trained on the Sonar Dataset, which contains sonar signal measurements reflected from different underwater objects.

The objective is to build a binary classification model capable of identifying whether an object detected by sonar is a rock or a mine.

---

## Problem Statement

Underwater sonar systems emit sound waves and analyze their reflections.

Based on the returned sonar signal characteristics, the model predicts whether the detected object is:

* A Rock
* A Mine

This is a classic binary classification problem in Machine Learning.

---

## Dataset Information

* Total Samples: 208
* Features: 60 numerical sonar signal attributes
* Target Classes:

  * Rock (R)
  * Mine (M)

The dataset is relatively balanced, making it suitable for supervised classification.

---

## Technologies Used

* Python
* NumPy
* Pandas
* Scikit-Learn
* Jupyter Notebook

---

## Machine Learning Workflow

### 1. Data Collection

The Sonar dataset is loaded using Pandas.

```python
sonar_data = pd.read_csv('sonar_data.csv', header=None)
```

### 2. Data Preprocessing

* Checked dataset dimensions
* Generated statistical summaries using `describe()`
* Analyzed class distribution

### 3. Feature and Target Separation

```python
X = sonar_data.drop(columns=60, axis=1)
Y = sonar_data[60]
```

### 4. Train-Test Split

```python
train_test_split(
    X,
    Y,
    test_size=0.1,
    stratify=Y,
    random_state=1
)
```

### 5. Model Training

Logistic Regression was used as the classification algorithm.

```python
model = LogisticRegression()
model.fit(X_train, Y_train)
```

### 6. Model Evaluation

Model performance was evaluated using accuracy score on both training and testing datasets.

```python
accuracy_score()
```

### 7. Prediction System

A custom sonar signal can be provided to the trained model, which predicts whether the detected object is a Rock or a Mine.

---

## Results

| Metric            | Value   |
| ----------------- | ------- |
| Training Accuracy | ~83–85% |
| Test Accuracy     | ~75–85% |

*Actual results may vary depending on train-test split and random state.*

---

## Sample Prediction

**Input**

```python
input_data = (...)
```

**Output**

```text
Mine
```

or

```text
Rock
```

---

## Key Learnings

Through this project, I learned:

* Binary Classification
* Logistic Regression
* Data Preprocessing
* Train-Test Splitting
* Model Evaluation
* Accuracy Metrics
* Feature-Target Separation
* Building Predictive Systems using Scikit-Learn

---

## Future Improvements

* Hyperparameter Tuning
* Cross Validation
* Feature Selection
* Model Comparison using:

  * Random Forest
  * Support Vector Machine (SVM)
  * XGBoost
* Deployment using Flask or Streamlit

---

## Author

**Shubham Kumar**
