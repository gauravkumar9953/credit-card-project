import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns




df = pd.read_csv("creditcard.csv")
print(df.head())
print("Dataset Shape:", df.shape)



print(df.isnull().sum().sum())

# Fraud aur genuine transactions count karna
print(df["Class"].value_counts())

# Fraud distribution ka graph
sns.countplot(data=df, x="Class")
plt.title("Fraud vs Genuine Transactions")
plt.xlabel("Class (0 = Genuine, 1 = Fraud)")
plt.ylabel("Number of Transactions")
plt.show()




# 1. Dataset ki basic information
print("\n--- Dataset Information ---")
print("Total Rows and Columns:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

# 2. Missing values check
print("\n--- Missing Values ---")
print(df.isnull().sum().sum())

# 3. Duplicate records check
print("\n--- Duplicate Records ---")
print("Total Duplicates:", df.duplicated().sum())

# 4. Fraud aur Genuine transactions
print("\n--- Transaction Distribution ---")
print(df["Class"].value_counts())

# 5. Percentage calculation
print("\n--- Transaction Percentage ---")
print((df["Class"].value_counts(normalize=True) * 100).round(4))

# 6. Dataset clean karna
df_clean = df.drop_duplicates().copy()

print("\n--- Cleaned Dataset ---")
print("Original Rows:", len(df))
print("Cleaned Rows:", len(df_clean))
print("Removed Duplicates:", len(df) - len(df_clean))



#7 fraud aur genuine transaction count
counts = df_clean["Class"].value_counts().sort_index()
labels= ["genuine", "fraud"]

plt.figure(figsize=(7,5))
sns.barplot(x=labels, y=[counts.get(0,0), counts.get(1,0)])

plt.title("genuine vs fraud transaction ")
plt.xlabel("transaction type")
plt.ylabel("number of transaction")
plt.tight_layout()
plt.show()

# transaction amaount distribution

plt.figure(figsize=(10,5))

sns.histplot(
    data=df_clean,
    x="Amount",
    hue="Class",
    bins=50,
    kde=True

)

plt.title("transaction Amount distribution")
plt.xlabel("transaction Amount")
plt.ylabel("number of transaction")
plt.xlim(0, df_clean["Amount"].quantile(0.99))
plt.tight_layout()
plt.show()

# 9. Fraud Transactions by Time Analysis

# Time ko hours mein convert karna
df_clean["Hour"] = (df_clean["Time"] // 3600).astype(int)

# Sirf fraud transactions select karna
fraud_data = df_clean[df_clean["Class"] == 1]

# Har hour mein fraud transactions count karna
fraud_by_hour = fraud_data.groupby("Hour").size()

# Graph banana
plt.figure(figsize=(12, 5))

sns.barplot(
    x=fraud_by_hour.index,
    y=fraud_by_hour.values
)

plt.title("Fraud Transactions by Hour")
plt.xlabel("Time (Hours)")
plt.ylabel("Number of Fraud Transactions")

plt.tight_layout()
plt.show()


# 10. Fraud vs Genuine Scatter Plot

# Dataset se 10000 random transactions lena
sample_data = df_clean.sample(
    n=min(10000, len(df_clean)),
    random_state=42
)

# Scatter plot banana
plt.figure(figsize=(10, 5))

sns.scatterplot(
    data=sample_data,
    x="Time",
    y="Amount",
    hue="Class",
    alpha=0.6
)

plt.title("Fraud vs Genuine Transactions")
plt.xlabel("Transaction Time")
plt.ylabel("Transaction Amount")

plt.tight_layout()
plt.show()

#11 correlation hestmap
# dataset ka correction calculate karna
correlation = df_clean.corr(numeric_only=True)

# heatmap banana 
plt.figure(figsize=(18, 14))
sns.heatmap(
    correlation,
    cmap="coolwarm",
    annot=False,
    linewidths=0.2
)

plt.title("credit card fraud detection - Correlation heatmap")

plt.tight_layout()
plt.show()



# features and target selection 
# input feature 

x = df_clean.drop(columns=["Class", "Hour"], errors = "ignore")

# target variable
y = df_clean["Class"]

print("feature shape:", x.shape)
print("target shape:", y.shape)


# fraud analysis

fraud_data= df_clean[df_clean["Class"] == 1]
genuine_data = df_clean[df_clean["Class"] == 0]


print("\n--- fraud analysis ---")

print("total fraud transactions:", len(fraud_data))
print("total genuine transaction:", len(genuine_data))

print("average fraud amount :",fraud_data["Amount"].mean())
print("average genuine amount:",genuine_data["Amount"].mean())

print("maximum fraud amount :",fraud_data["Amount"].max())
print("maximum genuine amount:", genuine_data["Amount"].max())


# fraud percentage analysis 
total_transactions = len(df_clean)
total_fraud = len(fraud_data)

fraud_percentage= (total_fraud/ total_transactions) *100
genuine_percentage = 100 - fraud_percentage

print("\n--- transaction percentage---")

print("total transaction:", total_transactions)
print("fraud percentage:", round(fraud_percentage, 2), "%")
print("genuine percentage:", round(genuine_percentage, 2), "%" )





# fraud vs genuine pie chart

labels = ["genuine", "fraud"]

value = [
    len(genuine_data),
    len(fraud_data)
]

plt.figure(figsize=(7,7))

plt.pie(
    value,
    labels = labels,
    autopct="%.2f%%",
    startangle=90
)

plt.title("fraud vs genuine transactions")
plt.show()





#average transaction amount comparison
amount_comparison = df_clean.groupby("Class")["Amount"].mean()
plt.figure(figsize=(8,5))

sns.barplot(
    x = amount_comparison.index,
    y = amount_comparison.values
)


plt.title("average fraud vs genuine transaction amount")
plt.xlabel("0 = genuine , 1 = fraud")
plt.ylabel("average transaction amount")

plt.tight_layout()
plt.show()









