# MC6106 – Machine Learning Assignment 2

## Question 1: Random Forest Classification

**Institution:** S.A. Engineering College, Chennai  
**Department:** Master of Computer Applications (MCA)  
**Subject Code:** MC6106  
**Subject:** Machine Learning  
**Algorithm:** Random Forest Classifier  
**Programming Language:** Python

---

## 1. Aim

To select a suitable classification dataset from the education domain and implement a Random Forest classifier using Python and Machine Learning libraries to predict the target variable.

The model is developed to classify students into Pass and Fail categories based on their academic performance and other student-related attributes.

## 2. Project Overview

This project demonstrates the implementation of a Random Forest classification algorithm using the Students Performance in Exams dataset.

The project covers the complete Machine Learning workflow:

1. Dataset collection and import.
2. Identification of input and target variables.
3. Data preprocessing.
4. Training and testing data splitting.
5. Random Forest model implementation.
6. Prediction generation.
7. Model performance evaluation.
8. Confusion matrix visualisation.
9. Exporting prediction results and performance metrics.

## 3. Dataset Description

**Dataset Name:** Students Performance in Exams

**Domain:** Education

**Dataset Source:** Kaggle

Dataset Link:  
https://www.kaggle.com/datasets/spscientist/students-performance-in-exams

The dataset contains 1,000 student records and 8 attributes.

### Dataset Attributes

| Attribute | Description | Type |
|---|---|---|
| gender | Gender of the student | Categorical |
| race/ethnicity | Student group | Categorical |
| parental level of education | Parent's education level | Categorical |
| lunch | Type of lunch | Categorical |
| test preparation course | Course completion status | Categorical |
| math score | Mathematics marks | Numerical |
| reading score | Reading marks | Numerical |
| writing score | Writing marks | Numerical |

**Dataset Shape:** 1000 rows × 8 columns.

## 4. Software and Technologies Used

| Technology | Purpose |
|---|---|
| Python 3 | Programming language |
| Visual Studio Code | Development environment |
| NumPy | Numerical operations |
| Pandas | Dataset handling |
| Matplotlib | Data visualisation |
| Seaborn | Confusion matrix visualisation |
| Scikit-learn | Machine Learning implementation |
| GitHub | Source code management |

## 5. Input and Target Variables

The dataset does not originally contain a Pass/Fail column. Therefore, a new target variable named `result` is created using the mathematics score.

### Target Variable

- Pass: Mathematics score greater than or equal to 50.
- Fail: Mathematics score below 50.

### Input Variables (X)

The following attributes are used as input features:

1. Gender
2. Race/Ethnicity
3. Parental Level of Education
4. Lunch
5. Test Preparation Course
6. Reading Score
7. Writing Score

### Target Variable (Y)

`result` – Pass or Fail.

**Important:** Mathematics score is excluded from the input features because it is used to generate the target variable. This prevents the model from directly receiving the information used to define its answer.

## 6. Data Preprocessing

Data preprocessing prepares the dataset for Machine Learning.

The following operations are performed:

### Step 1: Import Dataset

The Pandas library is used to load the CSV dataset.

```python
df = pd.read_csv("StudentsPerformance.csv")
```

### Step 2: Create Target Variable

A Pass/Fail classification label is generated.

```python
df["result"] = df["math score"].apply(
    lambda score: "Pass" if score >= 50 else "Fail"
)
```

### Step 3: Identify Input and Target Variables

```python
X = df.drop(columns=["result", "math score"])
y = df["result"]
```

### Step 4: Encode Categorical Variables

Machine Learning algorithms require numerical input. Therefore, categorical attributes are converted into numerical values using One-Hot Encoding.

```python
X = pd.get_dummies(X, drop_first=True, dtype=int)
```

## 7. Training and Testing Data Splitting

The dataset is divided into training and testing sets.

- Training Data: 80%
- Testing Data: 20%
- Total Records: 1,000
- Training Records: 800
- Testing Records: 200
- Random State: 42
- Stratification: Enabled

The `train_test_split()` function from Scikit-learn is used.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2,
    random_state=42, stratify=y
)
```

The training dataset is used to train the model, while the testing dataset evaluates its performance on unseen records.

## 8. Random Forest Classifier Implementation

Random Forest is a supervised Machine Learning algorithm used for classification and regression tasks.

It combines multiple decision trees and uses their predictions to produce a final classification.

### Working Process

1. Multiple decision trees are created using training data.
2. Each tree learns patterns from the dataset.
3. Each tree generates a prediction.
4. The final classification is determined through majority voting.

### Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | Random Forest |
| Number of Estimators | 100 |
| Random State | 42 |
| Task | Binary Classification |
| Target Classes | Pass, Fail |

### Model Training Code

```python
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)
```

## 9. Prediction Generation

After training, the model predicts the results for the testing dataset.

```python
y_pred = model.predict(X_test)
```

The predicted values are compared with the actual values to evaluate the model.

## 10. Model Performance Evaluation

The model is evaluated using the following metrics:

1. Accuracy Score
2. Confusion Matrix
3. Precision
4. Recall
5. F1-Score

### 10.1 Accuracy Score

Accuracy measures the proportion of correctly classified records.

**Formula:**

Accuracy = Correct Predictions / Total Predictions

The model achieved:

# 92.5% Accuracy

Out of 200 test records, 185 were correctly classified and 15 were incorrectly classified.

### 10.2 Confusion Matrix

A confusion matrix shows the actual and predicted classification results.

**Actual Model Output:**

| Actual / Predicted | Fail | Pass |
|---|---:|---:|
| Fail | 21 | 6 |
| Pass | 9 | 164 |

**Interpretation:**

- True Negative (Fail correctly predicted): 21
- False Positive (Fail incorrectly predicted as Pass): 6
- False Negative (Pass incorrectly predicted as Fail): 9
- True Positive (Pass correctly predicted): 164

The model correctly classified 21 Fail students and 164 Pass students.

### 10.3 Classification Report

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Fail | 0.70 | 0.78 | 0.74 | 27 |
| Pass | 0.96 | 0.95 | 0.96 | 173 |
| Accuracy | - | - | 0.93 | 200 |

The model performs better in identifying Pass students than Fail students. This is partly influenced by the higher number of Pass records in the testing dataset.

## 11. Data Visualisation

The Seaborn and Matplotlib libraries are used to visualise the confusion matrix.

The visualisation displays the number of correct and incorrect predictions for each class.

**Generated Visualisation:**

`Random_Forest_Confusion_Matrix.png`

The confusion matrix provides a graphical representation of the model's classification performance.

## 12. Project Output Files

The project generates the following files:

| File Name | Description |
|---|---|
| `question1.py` | Main Python implementation |
| `StudentsPerformance.csv` | Original dataset |
| `Random_Forest_Results.csv` | Actual and predicted results |
| `Random_Forest_Metrics.csv` | Model accuracy metrics |
| `Random_Forest_Confusion_Matrix.png` | Confusion matrix visualisation |
| `README.md` | Project documentation |

## 13. Project Folder Structure

```text
MC6106_Assignment2_Q1_Random_Forest/
│
├── StudentsPerformance.csv
├── question1.py
├── Random_Forest_Results.csv
├── Random_Forest_Metrics.csv
├── Random_Forest_Confusion_Matrix.png
└── README.md
```

## 14. Installation and Execution

Follow these steps to execute the project on a Windows system.

### Step 1: Install Python

Download and install Python 3.

https://www.python.org/downloads/

### Step 2: Install Visual Studio Code

Download and install Visual Studio Code.

https://code.visualstudio.com/

### Step 3: Install VS Code Extensions

Install the following extensions:

- Python – Microsoft
- Pylance – Microsoft

### Step 4: Install Required Libraries

Open the VS Code terminal and execute:

```bash
python -m pip install numpy pandas matplotlib seaborn scikit-learn
```

### Step 5: Clone the Repository

```bash
git clone https://github.com/Bhuvaneshwaran2006/MC6106-Assignment-2-Q1-Random-Forest-Classification.git
```

### Step 6: Navigate to Project Folder

```bash
cd MC6106-Assignment-2-Q1-Random-Forest-Classification
```

### Step 7: Execute the Python Program

```bash
python question1.py
```

The program displays the dataset preview, dataset shape, accuracy score, confusion matrix and classification report.

It also generates the prediction CSV, metrics CSV and confusion matrix image.

## 15. Actual Execution Results

The program was successfully executed using Python 3.13.

**Execution Summary:**

| Parameter | Result |
|---|---|
| Dataset Records | 1,000 |
| Training Records | 800 |
| Testing Records | 200 |
| Algorithm | Random Forest |
| Number of Trees | 100 |
| Accuracy | 92.5% |
| Correct Predictions | 185 |
| Incorrect Predictions | 15 |

## 16. Limitations

- The Pass/Fail target is derived using a mathematics score threshold of 50.
- The dataset contains more Pass records than Fail records.
- The model's performance is based on one particular train-test split.
- The achieved accuracy does not guarantee the same performance on other datasets or future students.

## 17. Conclusion

The Random Forest classification algorithm was successfully implemented using Python and Scikit-learn with the Students Performance in Exams dataset.

The dataset was imported and preprocessed, categorical variables were encoded, and the data was divided into training and testing sets.

A Random Forest classifier with 100 decision trees was trained to predict student Pass/Fail results.

The model achieved an accuracy of **92.5%** on the testing dataset. Its performance was evaluated using an accuracy score, confusion matrix and classification report.

Thus, the assignment successfully demonstrates the application of Random Forest classification for predicting student performance using Machine Learning.

---

## Author

**Bhuvaneshwaran K **

Master of Computer Applications (MCA)  
S.A. Engineering College, Chennai

**Subject:** MC6106 – Machine Learning  
**Assignment:** Assignment 2 – Question 1

---

*Developed using Python, Pandas, NumPy, Matplotlib, Seaborn and Scikit-learn.*
