import pandas as pd
import numpy as np
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

np.random.seed(42)

data = {
    "Product": np.random.choice(["Milk", "Dark", "White"], 100),
    "Amount": np.random.randint(1000, 10000, 100),
    "Area": np.random.choice(["Hospet Road", "Gandhi Nagar", "Cowl Bazaar"], 100),
    "Boxes": np.random.randint(10, 500, 100)
}

df = pd.DataFrame(data)

df_encoded = pd.get_dummies(df, columns=["Product", "Area"], drop_first=True)

X = df_encoded.drop("Amount", axis=1)
y = df_encoded["Amount"]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train, y_train)

total_sales = df["Amount"].sum()
avg_sales = df["Amount"].mean()

best_product = df.groupby("Product")["Amount"].sum().idxmax()
best_area = df.groupby("Area")["Amount"].sum().idxmax()
worst_area = df.groupby("Area")["Amount"].sum().idxmin()


def chatbot(query):
    query = query.lower()

    if "predict" in query:
        sample = X_test.iloc[0:1]
        pred = model.predict(sample)[0]
        return f"📈 Predicted sales: ₹{pred:.2f}"

    elif "worst" in query or "low" in query:
        return f"⚠️ Lowest performing area: {worst_area}"

    elif "average" in query:
        return f"📊 Average sales: ₹{avg_sales:.2f}"

    elif "total" in query or "sales" in query:
        return f"💰 Total sales: ₹{total_sales}"

    elif "product" in query:
        return f"🏆 Best product: {best_product}"

    elif "area" in query or "highest" in query:
        return f"📍 Best area: {best_area}"

    else:
        return "🤖 Ask about sales, prediction, product, or area"


st.title("🍫 Ballari Chocolate Sales Chatbot")

user_input = st.text_input("Ask a question:")

if user_input:
    response = chatbot(user_input)
    st.success(response)


if st.checkbox("Show Data"):
    st.write(df)

if st.checkbox("Show Sales Chart"):
    st.bar_chart(df.groupby("Product")["Amount"].sum())