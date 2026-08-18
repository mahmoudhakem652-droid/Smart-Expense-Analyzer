import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression

np.random.seed(42)

categories = [
    "Food",
    "Transportation",
    "Shopping",
    "Bills",
    "Entertainment",
    "Education"
]

months = pd.date_range(
    start="2025-01-01",
    periods=12,
    freq="MS"
)

data = []

for month in months:

    for _ in range(20):

        category = np.random.choice(categories)

        if category == "Food":
            amount = np.random.uniform(50, 300)

        elif category == "Transportation":
            amount = np.random.uniform(30, 200)

        elif category == "Shopping":
            amount = np.random.uniform(100, 1000)

        elif category == "Bills":
            amount = np.random.uniform(200, 1500)

        elif category == "Entertainment":
            amount = np.random.uniform(50, 500)

        else:
            amount = np.random.uniform(100, 800)

        data.append([
            month.strftime("%Y-%m"),
            category,
            round(amount, 2)
        ])


df = pd.DataFrame(
    data,
    columns=["month", "category", "amount"]
)

df.to_csv("expenses.csv", index=False)

print("Expense dataset created successfully!")
print(df.head())




# =====================================
# Load Dataset
# =====================================

df = pd.read_csv("expenses.csv")

print("\n==============================")
print("SMART EXPENSE ANALYZER")
print("==============================")

print("\nFirst 10 Records:")
print(df.head(10))


# =====================================
# Basic Statistics
# =====================================

total_expenses = df["amount"].sum()

average_expense = df["amount"].mean()

highest_expense = df["amount"].max()

lowest_expense = df["amount"].min()


print("\nBasic Statistics")
print("------------------------------")

print(f"Total Expenses: {total_expenses:.2f}")

print(f"Average Expense: {average_expense:.2f}")

print(f"Highest Expense: {highest_expense:.2f}")

print(f"Lowest Expense: {lowest_expense:.2f}")


# =====================================
# Expenses By Category
# =====================================

category_expenses = (
    df.groupby("category")["amount"]
    .sum()
    .sort_values(ascending=False)
)

print("\nExpenses By Category")
print("------------------------------")

print(category_expenses)


# =====================================
# Highest Spending Category
# =====================================

highest_category = category_expenses.idxmax()

highest_category_amount = category_expenses.max()

print("\nHighest Spending Category")
print("------------------------------")

print(
    f"{highest_category}: "
    f"{highest_category_amount:.2f}"
)


# =====================================
# Monthly Expenses
# =====================================

monthly_expenses = (
    df.groupby("month")["amount"]
    .sum()
)

print("\nMonthly Expenses")
print("------------------------------")

print(monthly_expenses)


# =====================================
# Visualization 1
# Category Expenses
# =====================================

plt.figure(figsize=(9, 6))

category_expenses.plot(
    kind="bar"
)

plt.title("Expenses By Category")

plt.xlabel("Category")

plt.ylabel("Amount")

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()


# =====================================
# Visualization 2
# Monthly Expenses
# =====================================

plt.figure(figsize=(9, 6))

monthly_expenses.plot(
    kind="line",
    marker="o"
)

plt.title("Monthly Expenses")

plt.xlabel("Month")

plt.ylabel("Total Expenses")

plt.grid(True)

plt.tight_layout()

plt.show()


# =====================================
# Machine Learning
# Predict Next Month Expenses
# =====================================

monthly_data = monthly_expenses.reset_index()

monthly_data["month_number"] = np.arange(
    1,
    len(monthly_data) + 1
)

X = monthly_data[["month_number"]]

y = monthly_data["amount"]


# =====================================
# Train Model
# =====================================

model = LinearRegression()

model.fit(X, y)


# =====================================
# Predict Next Month
# =====================================

next_month = np.array([
    [len(monthly_data) + 1]
])

predicted_expense = model.predict(
    next_month
)[0]


print("\n==============================")

print(
    f"Predicted Next Month Expenses: "
    f"{predicted_expense:.2f}"
)

print("==============================")


# =====================================
# Financial Advice
# =====================================

print("\nSpending Analysis")
print("------------------------------")

percentage = (
    highest_category_amount /
    total_expenses
) * 100


print(
    f"{highest_category} represents "
    f"{percentage:.2f}% of your total expenses."
)


if percentage > 30:

    print(
        "Recommendation: Try to reduce "
        "spending in this category."
    )

elif percentage > 20:

    print(
        "Recommendation: Monitor this "
        "category carefully."
    )

else:

    print(
        "Your spending distribution "
        "looks relatively balanced."
    )


# =====================================
# Custom Expense Input
# =====================================

print("\nAdd New Expense")

category = input(
    "Enter category: "
)

amount = float(
    input("Enter amount: ")
)


if amount <= 0:

    print(
        "Invalid amount."
    )

else:

    print(
        f"\nExpense Added Successfully!"
    )

    print(
        f"Category: {category}"
    )

    print(
        f"Amount: {amount:.2f}"
    )