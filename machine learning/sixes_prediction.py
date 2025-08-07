import pandas as pd 
import matplotlib.pyplot as pt
import sklearn.linear_model as lm
mydata = pd.read_csv("sixes_in_match.csv")
x = mydata[["minutes"]]
y = mydata[["amount_of"]]

pt.scatter(x,y)
pt.show()
model = lm.LinearRegression()
model.fit(x,y)
print(model.predict([[4]]))