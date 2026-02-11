import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


print("---------------")
print("LOAD DATA")
print("---------------")

data = pd.read_csv("diabetes.csv")

print(data.head())
print("Shape:", data.shape)


print("--------------------------------------------------------DATA SUMMARY--------------------------------------------------------------------------")
print(data.describe())
print("-----------------------------------------------------------------------------------------------------------------------------------------------")  



print("--------------------------------------------------------REPLACE INVALID ZERO VALUES----------------------------------------------------------")
cols = ["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]

data[cols] = data[cols].replace(0, np.nan)

print(data.isnull().sum())
print("----------------------------------------------------------------------------------------------------------------------------------------------")






print("-----------------------------------------FILL MISSING VALUES WITH MEDIAN--------------------------------------")
data.fillna(data.median(numeric_only=True), inplace=True)
print("--------------------------------------------------------------------------------------------------------------")



print("---------------")

print(data.isnull().sum())

print("---------------")


print("------------------------------------MEDIAN VALUES USED--------------------------------------------")


print(data.median(numeric_only=True))

print("--------------------------------------------------------------------------------")




print("------------------------------------------------------------------FEATURES AND TARGET-----------------------------------------------------------------------\n\n\n")


X = data.drop("Outcome", axis=1)
y = data["Outcome"]

print("X shape:", X.shape)
print("y shape:", y.shape)

print("--------------------------------------------------------------------------------------------------------------------------------------------------\n\n\n")



print("-----------------------------------------------------------------STRATIFIED TRAIN TEST SPLIT---------------------------------------------\n\n\n")



X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

print("Train size:", X_train.shape)
print("Test size:", X_test.shape)

print("--------------------------------------------------------------------------------------------------------------------------------------------\n\n\n")



# print("---------------")
# print("FEATURE SCALING (Important for Logistic Regression)")
# print("---------------")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)



# print("---------------")
# print("LOGISTIC REGRESSION MODEL")
# print("---------------")

lr_model = LogisticRegression(max_iter=1000, class_weight='balanced')

lr_model.fit(X_train_scaled, y_train)

lr_pred = lr_model.predict(X_test_scaled)



print("---------------------------------------------MODEL PERFORMANCE------------------------------------------------------------------------\n\n")



print("Accuracy:", accuracy_score(y_test, lr_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, lr_pred))
print("Classification Report:\n", classification_report(y_test, lr_pred))


print("------------------------------------------------------------------------------------------------------------------------------------------")


