# Titanic Survival Prediction

A machine learning project that predicts passenger survival on the Titanic using the classic [Kaggle Titanic dataset](https://www.kaggle.com/c/titanic). Multiple classification models are trained, tuned via grid/randomized search, and compared to find the best predictor.

## Dataset

The dataset contains 891 training and 418 test passengers with features including:

| Feature | Description |
|---------|-------------|
| Pclass | Ticket class (1st, 2nd, 3rd) |
| Sex | Gender |
| Age | Age in years |
| SibSp | Number of siblings/spouses aboard |
| Parch | Number of parents/children aboard |
| Fare | Passenger fare |
| Cabin | Cabin number |
| Embarked | Port of embarkation (C, Q, S) |

## Project Structure

```
.
├── train.ipynb          # Exploratory analysis, feature engineering, initial models
├── main.ipynb           # Extended pipeline with GridSearchCV across 10+ models
├── train.csv            # Training data (891 passengers)
├── test.csv             # Test data (418 passengers)
├── gender_submission.csv# Sample submission format
├── submission.csv       # Best submission (Gradient Boosting, ~0.830 CV)
└── .venv/               # Python virtual environment
```

## Feature Engineering

- **FamilySize / IsAlone** -- combined SibSp + Parch into family size groups (Alone, Small, Medium, Large)
- **Title** -- extracted from passenger names and grouped (Mr, Mrs/Miss, Master, Military/Noble, Officer/Professional)
- **Name Length** -- binned into short/medium/long
- **Cabin** -- extracted deck letter; added binary flag for cabin assignment
- **Ticket** -- extracted ticket prefix (location) and ticket-sharing count
- **Age & Fare** -- binned into quantile-based categories

## Models

The following classifiers were trained with hyperparameter tuning (GridSearchCV / RandomizedSearchCV with Stratified K-Fold cross-validation):

| Model | Best CV Score |
|-------|--------------|
| Gradient Boosting | ~0.830 |
| Random Forest | ~0.823 |
| Extra Trees | ~0.810 |
| Decision Tree | ~0.806 |
| K-Nearest Neighbors | ~0.802 |
| SVM (RBF kernel) | ~0.801 |
| AdaBoost | ~0.798 |
| XGBoost | ~0.792 |
| Logistic Regression | ~0.818 |
| Gaussian Naive Bayes | ~0.758 |

Ensemble methods (VotingClassifier) were also used to combine top-performing models.

## Requirements

- Python 3.x
- pandas, numpy, matplotlib, seaborn
- scikit-learn
- xgboost

## Getting Started

```bash
python -m venv .venv
.venv\Scripts\activate
pip install pandas numpy matplotlib seaborn scikit-learn xgboost
jupyter notebook main.ipynb
```
