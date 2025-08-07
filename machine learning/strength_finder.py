import pandas as pd 
import matplotlib.pyplot as pt
import sklearn.linear_model as lm
mydata = pd.read_csv("weight_lifting.csv")
x = mydata[["age"]]
y = mydata[["weight"]]

pt.scatter(x,y)
pt.show()
model = lm.LinearRegression()
model.fit(x,y)
print(model.predict([[16]]))


