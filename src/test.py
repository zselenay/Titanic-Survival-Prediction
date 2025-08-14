import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import joblib


train=pd.read_csv("C:/Users/okten/Desktop/titanic/data/raw/train.csv")
test=pd.read_csv("C:/Users/okten/Desktop/titanic/data/raw/test.csv")

X=train[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']]
X=pd.get_dummies(X,drop_first=True)
y=train['Survived']

model=RandomForestClassifier(n_estimators=100,random_state=42)
model.fit(X,y)
X_test=test[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']]
X_test=pd.get_dummies(X_test,drop_first=True)

X_test = X_test.reindex(columns=X.columns, fill_value=0)

joblib.dump(model,"models/final_model.pkl")

predictions=model.predict(X_test)

submission=pd.DataFrame({
    "Passenger Id":test["PassengerId"],
    "Survived":predictions
})
submission.to_csv("reports/submission.csv",index=False)
print("submission.csv created")