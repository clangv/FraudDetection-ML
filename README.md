# Fraud Detection Using Machine Learning

A simple end-to-end machine learning project for detecting fraudulent financial transactions using a Decision Tree Classifier.  
This project covers data loading, preprocessing, visualization, model training, evaluation, and prediction.

---

## 📌 Project Overview

This project demonstrates a basic fraud detection workflow using a credit card transaction dataset. It includes:

- Loading and inspecting the dataset  
- Visualizing transaction types  
- Exploring correlations  
- Encoding categorical variables  
- Training a Decision Tree model  
- Performing fraud prediction  

---

## 📂 Dataset

The project uses:

credit-card.csv


The script displays:

- First 5 rows of data  
- Missing values  
- Transaction type distribution  

---

## 📊 Visualization

A pie chart showing the distribution of transaction types is available (code included but commented out):

```python
fig = px.pie(df,
             values=quantity,
             names=transactions,
             hole=0.5,
             title="Distribution of Transaction Type")
fig.show()
```

🔍 Correlation Analysis

Numeric columns are analyzed to determine correlation with the target variable isFraud.
```
numeric_data = data.select_dtypes(include=[np.number])
correlation = numeric_data.corr()
print(correlation["isFraud"].sort_values(ascending=False))
```
🔧 Data Preprocessing
Transaction Type Encoding
Type	Value
CASH_OUT	1
PAYMENT	2
CASH_IN	3
TRANSFER	4
DEBIT	5
Fraud Label Encoding
Original	New Label
0	No Fraud
1	Fraud

🧠 Model Training

A Decision Tree Classifier is trained using the following features:

type

amount

oldbalanceOrg

newbalanceOrig

Example training code:
```
model = DecisionTreeClassifier()
model.fit(xtrain, ytrain)
print(model.score(xtest, ytest))
```
🔮 Example Prediction

A sample transaction prediction:
```
feature = np.array([[1, 181, 0.0, 0.0]])
print(model.predict(feature))
```
📦 Requirements

Install required libraries:
```
pip install pandas numpy plotly scikit-learn
```
▶️ How to Run

Put credit-card.csv in the project folder

Run:
```
python fraud_detection.py
```
📁 Project Structure <br>
├── credit-card.csv <br>
└── fraud_detection.py

📝 Notes

This model is for educational/demo use.

Decision Trees may overfit; consider Random Forest, XGBoost, or Logistic Regression for improved accuracy.

Additional evaluation metrics (confusion matrix, classification report) can further improve insights.
