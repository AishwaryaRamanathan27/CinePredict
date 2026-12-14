# CinePredict – Movie Revenue Prediction Using Machine Learning and NLP

## Overview
CinePredict is a machine learning application that predicts movie revenue using movie-related features and NLP-based sentiment analysis. It compares multiple regression models and provides an interactive interface built with Streamlit.

## Features
- Movie revenue prediction using machine learning.
- Data preprocessing and feature analysis.
- Sentiment analysis using TextBlob and VADER.
- Comparison of Ridge Regression, Random Forest, and XGBoost.
- Interactive Streamlit application.

## Technologies Used
- **Programming Language:** Python
- **Machine Learning:** Scikit-learn, XGBoost
- **NLP:** TextBlob, VADER
- **Data Processing:** Pandas, NumPy
- **Web Framework:** Streamlit

## Dataset
The project uses the IMDb Top 1000 movie dataset for data analysis and model development.

## Machine Learning Workflow
1. Data collection and preprocessing.
2. Feature selection and preparation.
3. Sentiment analysis using NLP techniques.
4. Model training using Ridge Regression, Random Forest, and XGBoost.
5. Model evaluation and comparison.
6. Revenue prediction through the Streamlit application.

## Installation and Execution

### 1. Clone the repository
```bash
git clone https://github.com/AishwaryaRamanathan27/CinePredict.git
cd CinePredict
```

### 2. Install dependencies
```bash
pip install streamlit pandas numpy scikit-learn xgboost textblob nltk
```

### 3. Run the application
```bash
streamlit run app.py
```

## Project Structure
```text
CinePredict/
├── app.py
├── imdb_top_1000.csv
├── ml.ipynb
├── new.ipynb
└── .gitignore
```

## Project Purpose
This project demonstrates the application of machine learning and natural language processing techniques for movie revenue prediction and interactive data analysis.
