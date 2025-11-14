# Student Performance Prediction (IBM PBEL Project)

Predicts final grade (G3) using Machine Learning.

## Dataset
- `student-mat.csv` (395 students, 33 features)
- Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/320)

## Models Used
- Linear Regression
- Random Forest (Best: R² = 0.854)
- XGBoost

## Files
- `student_prediction.ipynb` → Full ML Pipeline
- `Student_Performance_PPT.pptx` → Presentation
- `model_comparison.png` → Results Chart
- `best_student_grade_model.joblib` → Saved Model

## How to Run
```bash
pip install pandas scikit-learn xgboost matplotlib seaborn joblib
jupyter notebook student_prediction.ipynb
