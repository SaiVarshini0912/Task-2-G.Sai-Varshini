import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
data = pd.read_csv("house_type.csv")
data.columns = data.columns.str.strip()
print("\nDataset:")
print(data.head())

X = data[['Squarefootage', 'Bed Rooms']]
y = data['House Type']
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = DecisionTreeClassifier()
model.fit(X_train, y_train)
print("\nModel trained successfully!")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

print("\n===== House Type Prediction =====")
square_footage = int(input("Enter Square Footage: "))
bed_rooms = int(input("Enter Number of Bedrooms: "))
new_house = pd.DataFrame(
    [[square_footage, bed_rooms]],
    columns=['Squarefootage', 'Bed Rooms']
)
prediction = model.predict(new_house)
print("\nPredicted House Type:", prediction[0])