import os
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# Get absolute path to project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Construct correct path to CSV
DATA_PATH = os.path.join(BASE_DIR, "data", "student_data.csv")

# Load dataset
df = pd.read_csv(DATA_PATH)

# Features and target
X = df[["Study_Hours", "Attendance", "Previous_Score"]]
y = df["Final_Score"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluate model
mse = mean_squared_error(y_test, y_pred)
print("Mean Squared Error:", mse)

# Sample prediction
sample = [[6, 85, 72]]
predicted_score = model.predict(sample)
print("Predicted Final Score for sample input:", predicted_score[0])
