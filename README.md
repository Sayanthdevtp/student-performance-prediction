# Student Performance Prediction - Linear Regression

## Project Overview
This project predicts student exam scores using Linear Regression based on study habits and other factors.

## Dataset
- Source: Kaggle - Student Performance Factors
- Total Records: 6607 students
- Features Used: 5

## Input Features
| Feature | Description |
|---|---|
| Hours_Studied | Number of hours spent studying |
| Previous_Scores | Scores from previous exams |
| Sleep_Hours | Number of hours of sleep |
| Tutoring_Sessions | Number of tutoring sessions attended |
| Extracurricular_Activities | Participation in activities (Yes/No) |

## Output
- Predicted Exam Score

## Steps Performed
1. Loaded dataset and checked for missing values
2. Encoded categorical variables (Yes=1, No=0)
3. Selected 5 features
4. Performed correlation analysis
5. Split data into train (80%) and test (20%)
6. Trained Linear Regression model
7. Evaluated model performance
8. Visualized results

## Model Performance
| Metric | Value |
|---|---|
| MAE | 2.39 |
| RMSE | 3.35 |
| R² Score | 0.277 |

## Key Finding
- Hours Studied has the strongest impact on exam score (correlation: 0.45)
- Previous Scores is second most important (correlation: 0.17)

## Screenshots
### Correlation Heatmap
![Correlation Heatmap](correlation_heatmap.png)

### Actual vs Predicted
![Actual vs Predicted](actual_vs_predicted.png)

## Tools Used
- Python 3.13
- Pandas 3.0.1
- Scikit-learn
- Matplotlib
- Seaborn

## How to Run
```bash
pip install pandas scikit-learn matplotlib seaborn
python student_regression.py
```