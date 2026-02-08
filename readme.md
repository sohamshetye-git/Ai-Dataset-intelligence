# 🚀 AI Dataset Intelligence & AutoML System

An end-to-end **AI-powered web application** that automatically understands any CSV dataset, generates insights, visualizes data, selects the best Machine Learning model, trains it, and explains everything in simple human language.

Think of it as an **AI Data Analyst** where you just upload a dataset and the system does the rest.

---

## 🧠 Why I Built This Project

In most Machine Learning workflows, a lot of time is spent on:
- Understanding the dataset
- Identifying the target variable
- Deciding whether the problem is classification or regression
- Choosing the right model
- Creating visualizations
- Explaining results to non-technical users

This project automates **all of that**.

The goal was to build something that feels like a **real AI product**, not just a notebook or a basic ML script.

---

## ✨ What This Project Does

Once a user uploads a CSV file, the system automatically:

### 📂 Dataset Understanding
- Reads and analyzes the dataset
- Displays number of rows and columns
- Detects data types (numerical, categorical, etc.)
- Identifies missing values and their percentages
- Generates statistical summaries (mean, median, std, min, max)

### 🎯 Target Variable Detection
- Automatically detects the most probable target column
- Uses column names, position, and data patterns
- Explains *why* that column was chosen
- Identifies:
  - Classification vs Regression
  - Binary vs Multi-class classification

### 🤖 Intelligent Model Selection
- Selects the best ML model based on:
  - Dataset size
  - Feature types
  - Target variable nature
- Models include:
  - Logistic Regression / Linear Regression
  - Random Forest
  - Gradient Boosting (if applicable)
- Explains model choice in plain English

### 🧪 Model Training & Evaluation
- Applies automatic preprocessing:
  - Missing value handling
  - Encoding categorical variables
  - Feature scaling (if required)
- Splits data into train/test sets
- Trains the selected model
- Displays evaluation metrics:
  - Classification: Accuracy, Precision, Recall, F1-score, Confusion Matrix
  - Regression: MAE, MSE, RMSE, R² score

### 📊 Advanced Visualizations
- Missing values bar chart
- Target variable distribution
- Feature distributions
- Correlation heatmap
- Feature importance plots
- Model performance visualizations

### 🗣️ AI-Generated Explanations
- Human-readable dataset summary
- Business-style problem interpretation
- Explanation of results and model behavior
- Beginner-friendly insights (no heavy jargon)

---

## 🖥️ User Interface

The application is built with **Streamlit** and organized into clear sections:
1. CSV Upload
2. Dataset Overview
3. Visual Insights
4. Model Training
5. Evaluation Results

The UI is simple, clean, and interactive.

---

## 🛠️ Tech Stack

- **Programming Language:** Python  
- **Data Handling:** Pandas, NumPy  
- **Machine Learning:** Scikit-Learn  
- **Visualization:** Matplotlib, Seaborn, Plotly  
- **Web Framework:** Streamlit  

