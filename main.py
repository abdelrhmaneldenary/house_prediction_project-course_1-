import pandas as pd
import numpy as np
from src.gradient_descent import gradient_descent
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import os

project_root=os.path.abspath(os.path.join(os.getcwd()))
data_path=os.path.join(project_root,'data','CleanedDaataSet.csv')

df=pd.read_csv(data_path)

X=df.drop('MEDV',axis=1).values
y=df['MEDV'].values

w=np.zeros(X.shape[1])
b=0
w,b,cost_history=gradient_descent(X,y,w,b,10000,0.05)
cost_of_the_gradient_model=cost_history[-1]

model=LinearRegression()
model.fit(X,y)
y_prediction_sklearn=model.predict(X)

cost_of_sklearn=mean_squared_error(y,y_prediction_sklearn)

cost_of_sklearn/=2

print('cost from scratch :',cost_of_the_gradient_model)
print('cost using sklearn: ',cost_of_sklearn)

#after runing this model my code from scratch got a higher accuracy within 10^6 but still higher 😁