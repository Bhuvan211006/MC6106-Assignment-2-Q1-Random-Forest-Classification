# MC6106 – Machine Learning Assignment 2

## Question 1: Random Forest Classification

### 1. Aim
To implement a Random Forest classification algorithm using Python and Machine Learning libraries to predict student performance.

### 2. Dataset
**Dataset:** Students Performance in Exams

- Total Records: 1,000
- Total Attributes: 8
- Domain: Education

### 3. Input and Target Variables

**Input Variables:**
- Gender
- Race/Ethnicity
- Parental Level of Education
- Lunch
- Test Preparation Course
- Reading Score
- Writing Score

**Target Variable:**
- Result (Pass/Fail)

The target variable was created using the Mathematics Score:
- Pass: Math Score >= 50
- Fail: Math Score < 50

### 4. Data Preprocessing
- Imported the dataset using Pandas.
- Created the Pass/Fail target variable.
- Converted categorical variables using One-Hot Encoding.
- Separated input and target variables.

### 5. Train-Test Split
- Training Data: 80% (800 records)
- Testing Data: 20% (200 records)
- Random State: 42
- Stratified sampling was used.

### 6. Algorithm
Random Forest Classifier

- Number of Estimators: 100
- Random State: 42

### 7. Model Performance

**Accuracy Score: 92.5%**

**Confusion Matrix:**

| Actual / Predicted | Fail | Pass |
|---|---:|---:|
| Fail | 21 | 6 |
| Pass | 9 | 164 |

### 8. Classification Report

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Fail | 0.70 | 0.78 | 0.74 |
| Pass | 0.96 | 0.95 | 0.96 |

### 9. Output Files
- question1.py
- Random_Forest_Results.csv
- Random_Forest_Metrics.csv
- Random_Forest_Confusion_Matrix.png

### 10. Libraries Used
- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

### 11. Conclusion
The Random Forest classification algorithm was successfully implemented using the Students Performance dataset. The model achieved 92.5% accuracy on the test dataset. Its performance was evaluated using an accuracy score, confusion matrix, and classification report.

### 12. How to Run

Install the required libraries:

```bash
python -m pip install numpy pandas matplotlib seaborn scikit-learn
```

Execute the program:

```bash
python question1.py
```