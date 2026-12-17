# Elevate Labs AI & ML Internship – Task 3

## Linear Regression

### Objective
Implement and understand Simple and Multiple Linear Regression using Python and Scikit-learn.

### Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Seaborn

### Dataset
Diabetes Dataset from Scikit-learn.

- 442 records
- 10 input features
- 1 target variable

### Implementation
1. Loaded and explored the dataset.
2. Checked missing values and duplicate records.
3. Implemented Simple Linear Regression using BMI.
4. Implemented Multiple Linear Regression using all 10 features.
5. Split the dataset into training and testing sets (80:20).
6. Evaluated models using MAE, MSE and R².
7. Visualized regression results.
8. Analyzed feature coefficients.

### Model Evaluation Results

| Metric | Simple Regression | Multiple Regression |
|---|---:|---:|
| MAE | 52.259976 | 42.794095 |
| MSE | 4061.825928 | 2900.193628 |
| R² Score | 0.233350 | 0.452603 |

### Key Findings
- Multiple Linear Regression performed better than Simple Linear Regression on the test dataset.
- Multiple Regression achieved an R² score of approximately 0.4526.
- The multiple regression model produced lower prediction errors.
- The coefficients indicate the direction and magnitude of feature associations with the target, holding other features constant.

### Project Structure
```text
elevate-labs-task3-linear-regression/
│
├── data/
│   └── diabetes_dataset.csv
│
├── outputs/
│   ├── simple_regression.png
│   ├── multiple_regression.png
│   ├── model_metrics.csv
│   ├── feature_coefficients.csv
│   └── predictions.csv
│
├── src/
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

### How to Run

```bash
pip install -r requirements.txt
python main.py
```

### Learning Outcomes
- Understanding simple and multiple linear regression.
- Training and testing machine learning models.
- Evaluating regression models.
- Interpreting model coefficients.
- Creating data visualizations.

**Internship:** Elevate Labs AI & ML Internship  
**Task:** 3 – Linear Regression