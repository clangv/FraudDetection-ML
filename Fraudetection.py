import pandas as pd 
import numpy as np
import plotly.express as px

data = pd.read_csv("credit-card.csv")
print(data.head())
print(data.isnull().sum())
print(data.type.value_counts())

#Visulization of Transaction Type Distribution
type = data["type"].value_counts()
transactions = type.index
quantity = type.values

#Transaction Type Distribution
# df = pd.DataFrame({'Transaction Type': transactions, 'Quantity': quantity}) #Pandas dataframe

# fig = px.pie(df,
#              values=quantity,
#              names=transactions,hole = 0.5,
#              title="Distribution of Transaction Type")
# fig.show()

# Checking correlation
numeric_data = data.select_dtypes(include=[np.number]) #select only the numeric columns
correlation = numeric_data.corr()
print(correlation["isFraud"].sort_values(ascending=False))

# Transforming the 'isFraud' column to No Fraud and Fraud
data["type"] = data["type"].map({"CASH_OUT": 1, "PAYMENT": 2, 
                                 "CASH_IN": 3, "TRANSFER": 4,
                                 "DEBIT": 5})
data["isFraud"] = data["isFraud"].map({0: "No Fraud", 1: "Fraud"})
print(data.head())

# splitting the data
from sklearn.model_selection import train_test_split
x = np.array(data[["type", "amount", "oldbalanceOrg", "newbalanceOrig"]])
y = np.array(data[["isFraud"]])

# training a machine learning model
from sklearn.tree import DecisionTreeClassifier
xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=0.10, random_state=42)
model = DecisionTreeClassifier()
model.fit(xtrain, ytrain)
print(model.score(xtest, ytest))

#Prediction
#features = type,amount,oldbalanceorig,newbalanceorig
feature = np.array([[1, 181, 0.0, 0.0]])
print(model.predict(feature))