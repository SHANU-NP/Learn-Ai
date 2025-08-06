import pandas as pd
from sklearn.linear_model import LinearRegression

data = {
    'hours':[1, 2, 3, 4, 5, 6, 7, 8],
    'marks':[10, 20, 30, 40, 50, 60, 70, 80]
}
df = pd.DataFrame(data);
print(df)

x = df[['hours']]
y = df['marks']

model = LinearRegression()
model.fit(x,y)


hours = [[9]]

predictedMarks = model.predict(hours);

print(f"Predicted score for 9 hours: {predictedMarks[0]}")