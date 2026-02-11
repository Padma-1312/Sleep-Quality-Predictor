import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

data = {
    "Sleep_Duration": [8, 6, 5, 7, 4, 9, 6, 5, 8, 7],
    "Exercise_Minutes": [30, 10, 0, 20, 0, 40, 15, 5, 25, 30],
    "Screen_Time": [30, 90, 120, 60, 150, 20, 80, 110, 40, 50],
    "Stress_Level": [2, 6, 8, 4, 9, 1, 5, 7, 3, 4],
    "Caffeine": [
        "Low", "High", "High", "Moderate", "High",
        "None", "Moderate", "High", "Low", "None"
    ],
    "Sleep_Quality": [
        "Good", "Average", "Poor", "Good", "Poor",
        "Good", "Average", "Poor", "Good", "Good"
    ]
}

df = pd.DataFrame(data)

caffeine_encoder = LabelEncoder()
quality_encoder = LabelEncoder()

df["Caffeine"] = caffeine_encoder.fit_transform(df["Caffeine"])
df["Sleep_Quality"] = quality_encoder.fit_transform(df["Sleep_Quality"])

X = df.drop("Sleep_Quality", axis=1)
y = df["Sleep_Quality"]

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

print("\n==============================")
print("   Sleep Quality Predictor")
print("==============================")

sleep_duration = float(input("Enter sleep duration (in hours): "))
exercise_minutes = int(input("Enter exercise duration (minutes): "))
screen_time = int(input("Enter screen time before bed (minutes): "))
stress_level = int(input("Enter stress level (0-10): "))

print("\nCaffeine Intake Options:")
print("0 - None")
print("1 - Low")
print("2 - Moderate")
print("3 - High")
caffeine = int(input("Enter caffeine intake value: "))

user_input = np.array([[
    sleep_duration,
    exercise_minutes,
    screen_time,
    stress_level,
    caffeine
]])

prediction = model.predict(user_input)
predicted_quality = quality_encoder.inverse_transform(prediction)

print("\n==============================")
print(" Predicted Sleep Quality:")
print("==============================")
print(predicted_quality[0])
print("\nSuggestions:")

if predicted_quality[0] == "Poor":
    print("- Reduce screen time before sleep")
    print("- Avoid caffeine at least 6 hours before bed")
    print("- Try relaxation techniques like meditation")
    print("- Maintain a consistent sleep schedule")

elif predicted_quality[0] == "Average":
    print("- Increase physical activity during the day")
    print("- Reduce stress before bedtime")
    print("- Sleep and wake up at the same time daily")

else:
    print("- Excellent sleep habits! 🌙")
    print("- Maintain your routine for long-term health")

print("\nThank you for using Sleep Quality Predictor!")
