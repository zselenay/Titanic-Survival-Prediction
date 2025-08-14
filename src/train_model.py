import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from feature_engineering import changing_features

train=pd.read_csv("C:/Users/okten/Desktop/titanic/data/raw/train.csv")
test=pd.read_csv("C:/Users/okten/Desktop/titanic/data/raw/test.csv")

X=train[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']]
X=pd.get_dummies(X,drop_first=True)
y=train['Survived']

model=RandomForestClassifier(random_state=42)

scores=cross_val_score(model,X,y,cv=5)
print("final:",scores.mean())

train=changing_features(train)
test=changing_features(test)
X1=train[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked','Family Size','Is Alone','fare_log','Deck']]
X1=pd.get_dummies(X1,drop_first=True)
y1=train['Survived']
scores1=cross_val_score(model,X1,y1,cv=5)
print("final 1:",scores1.mean())