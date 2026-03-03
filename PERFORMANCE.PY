import pandas as pd
import numpy as np
import tkinter as tk
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from tkinter import messagebox


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# =========================
# MODEL CLASS
# =========================

class StudentModel:
    def __init__(self):
        # Handle class imbalance
        self.log_model = LogisticRegression(max_iter=1000, class_weight="balanced")
        self.tree_model = DecisionTreeClassifier(class_weight="balanced")
        self.scaler = StandardScaler()
        self.label_encoders = {}

    def load_and_preprocess(self, filepath):
        df = pd.read_csv(filepath, sep=';')

        # Create binary target
        df['result'] = df['G3'].apply(lambda x: 1 if x >= 10 else 0)

        df = df.drop(['G1', 'G2', 'G3'], axis=1)

        # Encode categorical columns
        for col in df.columns:
            if df[col].dtype == 'object':
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col])
                self.label_encoders[col] = le

        X = df.drop('result', axis=1)
        y = df['result']

        X = self.scaler.fit_transform(X)

        return train_test_split(X, y, test_size=0.2, random_state=42)

    def train(self, X_train, y_train):
        self.log_model.fit(X_train, y_train)
        self.tree_model.fit(X_train, y_train)

    def evaluate(self, X_test, y_test):
        models = {
            "Logistic Regression": self.log_model,
            "Decision Tree": self.tree_model
        }

        for name, model in models.items():
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]

            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred)
            rec = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)

            print(f"\n{name} Results")
            print("Accuracy:", round(acc, 4))
            print("Precision:", round(prec, 4))
            print("Recall:", round(rec, 4))
            print("F1 Score:", round(f1, 4))
            print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

            # ROC Curve
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_auc = auc(fpr, tpr)

            plt.figure()
            plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
            plt.plot([0, 1], [0, 1], linestyle='--')
            plt.title(f"ROC Curve - {name}")
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.legend()
            plt.show()

        # Feature Importance (Decision Tree)
        importances = self.tree_model.feature_importances_

        plt.figure(figsize=(10,5))
        plt.bar(range(len(importances)), importances)
        plt.title("Feature Importance (Decision Tree)")
        plt.xlabel("Feature Index")
        plt.ylabel("Importance Score")
        plt.show()

    def predict(self, input_data, model_type="tree"):
        input_data = np.array(input_data).reshape(1, -1)
        input_data = self.scaler.transform(input_data)

        if model_type == "logistic":
            return self.log_model.predict(input_data)[0]
        else:
            return self.tree_model.predict(input_data)[0]


# =========================
# TRAIN MODEL
# =========================

model = StudentModel()
X_train, X_test, y_train, y_test = model.load_and_preprocess("student-mat.csv")
model.train(X_train, y_train)
model.evaluate(X_test, y_test)


# =========================
# GUI SECTION
# =========================

def predict_result():
    try:
        studytime = float(entry_study.get())
        failures = float(entry_fail.get())
        absences = float(entry_abs.get())

        # Create full zero input
        input_data = np.zeros(X_train.shape[1])

        # These indexes match dataset structure
        input_data[5] = studytime
        input_data[6] = failures
        input_data[29] = absences

        result = model.predict(input_data)

        if result == 1:
            output_label.config(text="Prediction: PASS ✅", fg="green")
        else:
            output_label.config(text="Prediction: FAIL ❌", fg="red")

    except:
        messagebox.showerror("Error", "Enter valid numeric values")


# Create Window
root = tk.Tk()
root.title("Student Performance Predictor")
root.geometry("400x350")

tk.Label(root, text="Study Time (1-4)").pack()
entry_study = tk.Entry(root)
entry_study.pack()

tk.Label(root, text="Past Failures (0-3)").pack()
entry_fail = tk.Entry(root)
entry_fail.pack()

tk.Label(root, text="Absences").pack()
entry_abs = tk.Entry(root)
entry_abs.pack()

tk.Button(root, text="Predict", command=predict_result).pack(pady=10)

output_label = tk.Label(root, text="", font=("Arial", 14))
output_label.pack()

root.mainloop()