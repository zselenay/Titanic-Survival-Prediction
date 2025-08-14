import numpy as np
import pandas as pd 
train=pd.read_csv("C:/Users/okten/Desktop/titanic/data/raw/train.csv")
test=pd.read_csv("C:/Users/okten/Desktop/titanic/data/raw/test.csv")

def changing_features(train):
    train["Family Size"]=train["Parch"]+train["SibSp"]+1

    train["Is Alone"]=(train["Family Size"]==1).astype(int)

    train["Title"] = train["Name"].str.extract(r' ([A-Za-z]+)\.', expand=False)

    train["fare_log"]=np.log1p(train["Fare"])

    train["Deck"]=train["Cabin"].str[0]
    return train

train=changing_features(train)
test=changing_features(test)


