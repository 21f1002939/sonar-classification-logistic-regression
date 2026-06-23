Sonar Rock vs Mine Classification using Logistic Regression
Project Overview

This Machine Learning project uses Logistic Regression to classify sonar signals as either:

Rock (R)
Mine (M)

The model is trained on the Sonar Dataset, which contains sonar signal measurements reflected from different underwater objects.

The objective is to build a binary classification model capable of identifying whether an object detected by sonar is a rock or a mine.

Problem Statement

Underwater sonar systems emit sound waves and analyze their reflections.

Based on the returned sonar signal characteristics, the model predicts whether the detected object is:

A Rock
A Mine

This is a classic binary classification problem in Machine Learning.

Dataset Information
Total Samples: 208
Features: 60 numerical sonar signal attributes
Target Classes:
Rock (R)
Mine (M)

The dataset is relatively balanced, making it suitable for supervised classification.

Technologies Used
Python
NumPy
Pandas
Scikit-Learn
Jupyter Notebook
Machine Learning Workflow
1. Data Collection

The Sonar dataset is loaded using Pandas.

sonar_data = pd.read_csv('sonar_data.csv', header=None)
2. Data Preprocessing
Checked dataset dimensions
Statistical summary using describe()
Class distribution analysis
3. Feature and Target Separation
X = sonar_data.drop(columns=60, axis=1)
Y = sonar_data[60]
4. Train-Test Split
train_test_split(
    X,
    Y,
    test_size=0.1,
    stratify=Y,
    random_state=1
)
5. Model Training

Logistic Regression model was used.

model = LogisticRegression()
model.fit(X_train, Y_train)
6. Model Evaluation

Accuracy was calculated on:

Training Data
Test Data
accuracy_score()
7. Prediction System

A custom sonar signal can be provided to the model, which predicts whether the object is a Rock or a Mine.

Results
Metric	Value
Training Accuracy	~83-85%
Test Accuracy	~75-85%

(Actual results may vary depending on train-test split.)

Sample Prediction

Input:

input_data = (...)

Output:

Mine

or

Rock
Key Learnings

Through this project, I learned:

Binary Classification
Logistic Regression
Train-Test Splitting
Model Evaluation
Accuracy Metrics
Feature-Label Separation
Building Predictive Systems
