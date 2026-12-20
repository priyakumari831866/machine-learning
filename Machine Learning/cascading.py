
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import numpy as np
model1=DecisionTreeClassifier(max_depth=3)
model2=RandomForestClassifier(max_depth=3)
model3=LogisticRegression(max_iter=100)

def cascading(x):
    result=[]
    for sample in x:
        prob1=model1.predict_proba([sample])
        if np.max(prob1)>=0.9:
            pred=model1.predict([sample])[0]
        else:
            prob2=model2.predict_proba([sample])
            if np.max(prob2)>0.85:
                pred=model2.predict([sample])[0]
            else:
                pred=model3.predict([sample])[0]
        result.append(pred)
    return result