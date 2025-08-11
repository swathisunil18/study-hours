import pandas as pd
import sklearn.neighbors as knn


mydata = pd.read_csv("study.csv")
print(mydata)

x= mydata[["hours"]]
y= mydata[["score"]]

model = knn.KNeighborsRegressor(n_neighbors=2)
model.fit(x,y)
print(model.predict([[8]]))
