# Titanic Survival Prediction 🚢

## Overview
This project predicts passenger survival on the Titanic using the **Kaggle Titanic: Machine Learning from Disaster** dataset.  
**Problem type:** Binary Classification (0 = Did not survive, 1 = Survived)  
**Goal:** Build and evaluate machine learning models to maximize predictive accuracy.

---

## Dataset
**Source:** [Kaggle - Titanic Dataset](https://www.kaggle.com/c/titanic)  

### Data Control Note
- **Train size:** (891, 12)  
- **Test size:** (418, 11)

### Proportion of Survivors:
- **0 (Did not survive):** 61.61%  
- **1 (Survived):** 38.38%

### Missing Values:
- **Age:** 19.86% missing  
- **Cabin:** 77.10% missing  
- **Embarked:** 0.22% missing  

---

## EDA Summary
In the Titanic dataset, the target variable is not perfectly balanced, but there is no extreme imbalance: approximately 38% of passengers survived, while 62% did not.  
The columns with the most missing data are **Cabin** and **Age**.  
Gender, family size, and passenger class are strong factors affecting survival:  
- Females had a much higher survival rate than males.  
- First-class passengers survived more often than second/third class.  
- Passengers from medium-sized families had higher survival rates than those traveling alone or in very large groups.  

The **Fare** column contains some outliers.

---

## Feature Engineering
Additional engineered features:
- **FamilySize** = SibSp + Parch + 1  
- **IsAlone** = binary flag for passengers traveling alone  
- **Fare_log** = log transformation of Fare  
- **Deck** = extracted from Cabin  
- **Title** = extracted from Name  

These did **not significantly improve** cross-validation accuracy, which remained around 0.80.  
Base features such as **Sex**, **Pclass**, and **Age** already provided strong predictive power.

---

## Experiment Log

| Experiment No | Features Used | Model | Key Hyperparameters | CV Accuracy | CV ROC AUC | Notes |
|---------------|--------------|-------|---------------------|-------------|------------|-------|
| 1 | Sex, Pclass, Age, SibSp, Parch, Fare, Embarked | Random Forest | n_estimators=100, random_state=42 | 0.8092 | 0.8640 | Baseline Random Forest with original features (**final model**) |
| 2 | Sex, Pclass, Age, SibSp, Parch, Fare, Embarked, FamilySize, IsAlone, Fare_log, Deck, Title | Random Forest | n_estimators=100, random_state=42 | 0.8003 | 0.8710 | Random Forest with engineered features (did not improve performance) |

---

## Final Model
The **final model** was chosen as the **Random Forest with original features** because it achieved higher cross-validation accuracy, despite the engineered-feature model having slightly higher ROC AUC.

---

## Usage
1. Clone this repository:
   ```bash
   git clone https://github.com/zselenay/Titanic-Survival-Prediction.git
2. pip install -r requirements.txt
3. python src/final_model.py
4. python src/test.py
5. The output submission.csv will be saved in the submissions/ folder.

## Project Structure

├── data/           # Raw and processed datasets
├── notebooks/      # Jupyter notebooks for EDA and prototyping
├── src/            # Source code for preprocessing, training, and prediction
├── models/         # Saved trained models
├── reports/        # EDA plots, model evaluation charts
├── requirements.txt
├── README.md

## License & Acknowledgments  

- Licensed under [MIT License](LICENSE).  
- Dataset from [Kaggle Titanic Competition](https://www.kaggle.com/c/titanic).  






