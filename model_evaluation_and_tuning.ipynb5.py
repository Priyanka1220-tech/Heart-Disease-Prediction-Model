# Import Libraries
import pandas as pd
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Ignore warnings (optional)
warnings.filterwarnings("ignore")

# Load Dataset
df = pd.read_csv(r"C:\Users\Dell\Desktop\HEART.csv")

# Features and Target
X = df.drop("target", axis=1)
y = df["target"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Logistic Regression
lr = LogisticRegression(max_iter=1000, solver="liblinear")
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

print("Logistic Regression Accuracy:", accuracy_score(y_test, lr_pred))
print(classification_report(y_test, lr_pred))

# Decision Tree
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)

print("Decision Tree Accuracy:", accuracy_score(y_test, dt_pred))
print(classification_report(y_test, dt_pred))

# Confusion Matrix
ConfusionMatrixDisplay.from_estimator(dt, X_test, y_test)
plt.title("Decision Tree Confusion Matrix")
plt.show()

# Hyperparameter Tuning
params = {
    "criterion": ["gini", "entropy"],
    "max_depth": [3, 5, 7]
}

grid = GridSearchCV(DecisionTreeClassifier(random_state=42),
                    params,
                    cv=3)

grid.fit(X_train, y_train)

print("Best Parameters:", grid.best_params_)

# Best Model
best_model = grid.best_estimator_
pred = best_model.predict(X_test)

print("Tuned Model Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))
