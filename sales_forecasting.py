import pandas as pd
from sklearn.linear_model import LinearRegression

data = {
    'Month': [1, 2, 3, 4, 5],
    'Sales': [1000, 1200, 1400, 1600, 1800]
}

df = pd.DataFrame(data)

X = df[['Month']]
y = df['Sales']

model = LinearRegression()
model.fit(X, y)

future_month = [[6]]
prediction = model.predict(future_month)

print("Predicted Sales for Month 6:", prediction[0])