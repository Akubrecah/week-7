import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
import warnings
warnings.filterwarnings("ignore")

plt.style.use('seaborn-v0_8')
sns.set_palette('husl')

try:
    iris = load_iris()
    iris_df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    iris_df['species'] = iris.target
    iris_df['species'] = iris_df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})

    iris_df.to_csv('iris.csv', index=False)
    df = pd.read_csv('iris.csv')

    print("Iris dataset saved to 'iris.csv'.")

except Exception as e:
    print(f"An Loading Data Error Occurred: {e}")
    exit()

print("\nFirst 5 rows of the dataset:")
print(df.head())



print("\nDataset info:")
print(df.info())

print("\nDataset shape:", df.shape)



print("\nMissing values in each column:")
print(df.isnull().sum())


print("\nData types:")
print(df.dtypes)


print("Basic statistics for numerical columns:")
print(df.describe())

# Grouping by species and computing mean of numerical columns
print("\nMean values by species:")
species_group = df.groupby('species').mean()
print(species_group)


# Count of each species
print("\nCount of each species:")
print(df['species'].value_counts())



# A 2x2 grid of subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Iris Dataset Analysis', fontsize=16, fontweight='bold')

# 1. Line chart
axes[0, 0].plot(df.index, df['sepal length (cm)'], label='Sepal Length', color='skyblue')
axes[0, 0].plot(df.index, df['petal length (cm)'], label='Petal Length', color='salmon')
axes[0, 0].set_title('Trend of Sepal and Petal Length Measurements')
axes[0, 0].set_xlabel('Observation Index')
axes[0, 0].set_ylabel('Length (cm)')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 2. Bar chart
species_avg = df.groupby('species')['petal length (cm)'].mean()
colors = ['lightcoral', 'lightgreen', 'lightskyblue']
axes[0, 1].bar(species_avg.index, species_avg.values, color=colors, alpha=0.7)
axes[0, 1].set_title('Average Petal Length by Species')
axes[0, 1].set_xlabel('Species')
axes[0, 1].set_ylabel('Petal Length (cm)')
for i, v in enumerate(species_avg.values):
    axes[0, 1].text(i, v + 0.05, f'{v:.2f}', ha='center', va='bottom')

# 3. Histogram
axes[1, 0].hist(df['sepal width (cm)'], bins=15, color='lightgreen', alpha=0.7, edgecolor='black')
axes[1, 0].set_title('Distribution of Sepal Width')
axes[1, 0].set_xlabel('Sepal Width (cm)')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].axvline(df['sepal width (cm)'].mean(), color='red', linestyle='dashed', linewidth=1, label=f'Mean: {df["sepal width (cm)"].mean():.2f}')
axes[1, 0].legend()

# 4. Scatter plot
species = df['species'].unique()
palette = sns.color_palette('husl', len(species))  # Use seaborn palette for consistency
for i, s in enumerate(species):
    subset = df[df['species'] == s]
    axes[1, 1].scatter(subset['sepal length (cm)'], subset['petal length (cm)'],
                       color=palette[i], alpha=0.7, label=s)
axes[1, 1].set_title('Sepal Length vs Petal Length')
axes[1, 1].set_xlabel('Sepal Length (cm)')
axes[1, 1].set_ylabel('Petal Length (cm)')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()



print("\nPairplot of all variables (this may take a moment to render)...")
sns.pairplot(df, hue='species', diag_kind='hist', palette='husl')
plt.suptitle('Pairplot of Iris Dataset by Species', y=1.02)
plt.show()

