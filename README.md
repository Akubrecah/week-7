# Iris Dataset Analysis

This project analyzes the classic Iris dataset using Python, pandas, matplotlib, seaborn, and scikit-learn. It provides summary statistics, visualizations, and a pairplot for exploratory data analysis.

## Features

- Loads the Iris dataset from scikit-learn
- Saves the dataset as `iris.csv`
- Prints basic statistics and info
- Visualizes data with:
  - Line chart (sepal & petal length trends)
  - Bar chart (average petal length by species)
  - Histogram (sepal width distribution)
  - Scatter plot (sepal length vs petal length by species)
  - Seaborn pairplot (all variables, colored by species)

## Setup

1. **Clone or download this repository.**
2. **Create and activate a Python virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. **Install required packages:**
   ```bash
   pip install pandas matplotlib seaborn scikit-learn
   ```

## Usage

Run the analysis script:
```bash
python assignment.py
```

## Output

- Console: summary statistics and dataset info
- Pop-up windows: various plots and charts

## Notes

- Tested on Linux (Kali) with Python 3.8+
- If you encounter `ModuleNotFoundError`, ensure your virtual environment is activated and packages are installed.
