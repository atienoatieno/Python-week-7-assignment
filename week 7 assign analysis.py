import pandas as pd
import seaborn as sns  
import matplotlib.pyplot as plt


df = sns.load_dataset("iris")

print(df.head())


print("🔎 First 5 rows of the dataset:")
print(df.head())

print("\n📋 Dataset info:")
print(df.info())

print("\n❓ Missing values check:")
print(df.isnull().sum())


df = df.dropna()


print("\n📊 Basic Statistics:")
print(df.describe())

grouped = df.groupby("species")["petal_length"].mean()
print("\n🌸 Average petal length per species:")
print(grouped)


largest = grouped.idxmax()
print(f"\n✅ Interesting finding: {largest} has the largest average petal length.")

plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal_length"], label="Sepal Length", color="blue")
plt.title("Sepal Length Trend Over Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# Bar Chart - average petal length per species
plt.figure(figsize=(8,5))
grouped.plot(kind="bar", color=["green", "orange", "purple"])
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# Histogram - distribution of sepal width
plt.figure(figsize=(8,5))
plt.hist(df["sepal_width"], bins=15, color="skyblue", edgecolor="black")
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# Scatter Plot - sepal length vs petal length
plt.figure(figsize=(8,5))
plt.scatter(df["sepal_length"], df["petal_length"], c="red", alpha=0.6)
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.show()

