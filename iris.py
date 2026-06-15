from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["species"] = iris.target
df["species"] = df["species"].map({
    0: "Setosa",
    1: "Versicolor",
    2: "Virginica"
})

print("\nDataset Shape:", df.shape)
print("\nFirst 5 Records:")
print(df.head())


# Graph 1: Species Count

plt.figure(figsize=(7,5))
sns.countplot(data=df, x="species")
plt.title("Iris Species Distribution")
plt.savefig("species_distribution.png")
plt.show()


# Graph 2: Scatter Plot

plt.figure(figsize=(8,6))
sns.scatterplot(
    data=df,
    x="petal length (cm)",
    y="petal width (cm)",
    hue="species",
    s=100
)

plt.title("Petal Length vs Petal Width")
plt.savefig("scatter_plot.png")
plt.show()


# Graph 3: Correlation Heatmap

plt.figure(figsize=(8,6))
sns.heatmap(
    pd.DataFrame(
        iris.data,
        columns=iris.feature_names
    ).corr(),
    annot=True
)

plt.title("Feature Correlation Heatmap")
plt.savefig("heatmap.png")
plt.show()


# Machine Learning Model

X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

print(f"\nModel Accuracy: {accuracy*100:.2f}%")


cm = confusion_matrix(
    y_test,
    predictions
)

plt.figure(figsize=(6,4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d"
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("confusion_matrix.png")
plt.show()


# Custom Prediction

sample = [[6.1, 2.8, 4.7, 1.2]]

result = model.predict(sample)

print(
    "\nPredicted Species:",
    iris.target_names[result][0]
)

print("\nProject Completed Successfully!")