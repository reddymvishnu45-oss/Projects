# Machine Learning Projects Portfolio

A collection of **7 practical Machine Learning projects** covering Classification, Regression, Clustering, Time Series Forecasting, Anomaly Detection, and Recommendation Systems.

The main objective of this portfolio is to understand how Machine Learning algorithms work, when to use different algorithms, how to evaluate model performance, and how to apply ML techniques to real-world problems.

---

## About This Portfolio

This portfolio contains seven Machine Learning projects developed using Python and popular Data Science libraries.

Each project follows a structured Machine Learning workflow:

1. Problem Understanding
2. Dataset Collection
3. Exploratory Data Analysis (EDA)
4. Data Preprocessing
5. Feature Engineering
6. Model Building
7. Model Evaluation
8. Model Comparison
9. Conclusion and Insights

The focus is not only on building predictive models but also on understanding the reasoning behind algorithm selection and evaluating model performance correctly.

---

## Projects Overview

| No. | Project | ML Category | Main Objective |
|---|---|---|---|
| 1 | Loan Approval Prediction | Classification | Predict loan approval |
| 2 | Used Car Price Prediction | Regression | Estimate used car prices |
| 3 | Customer Segmentation | Clustering | Group customers by purchasing behaviour |
| 4 | Student Performance Pattern Analysis | Clustering / Dimensionality Reduction | Discover student performance patterns |
| 5 | Credit Card Fraud Detection | Classification / Anomaly Detection | Identify fraudulent transactions |
| 6 | Retail Sales Forecasting | Regression / Time Series | Forecast future retail sales |
| 7 | Movie Recommendation System | Recommendation Systems | Recommend movies based on user preferences |

---

# 1. Loan Approval Prediction

### Problem Statement

Financial institutions receive many loan applications from customers. Evaluating every application manually can be time-consuming.

The objective is to develop a Machine Learning model that predicts whether a loan application is likely to be approved or rejected based on applicant information.

### Dataset

**Dataset:** Loan Prediction Problem Dataset

**Source:** [Kaggle – Loan Prediction Dataset](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset)

### Important Features

| Feature | Description |
|---|---|
| Gender | Applicant's gender |
| Married | Marital status |
| Dependents | Number of dependents |
| Education | Education level |
| Self_Employed | Employment status |
| ApplicantIncome | Applicant's income |
| CoapplicantIncome | Co-applicant's income |
| LoanAmount | Requested loan amount |
| Loan_Amount_Term | Loan repayment period |
| Credit_History | Credit history indicator |
| Property_Area | Property location category |

**Target Variable:** `Loan_Status`

- Y – Loan Approved
- N – Loan Rejected

### Algorithms

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)

### Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC-AUC

### Learning Objectives

- Binary Classification
- Handling Missing Values
- Encoding Categorical Variables
- Feature Scaling
- Comparing Classification Algorithms
- Understanding Precision and Recall

---

# 2. Used Car Price Prediction

### Problem Statement

Used car prices depend on several factors, including manufacturing year, kilometres driven, fuel type, transmission, brand, and vehicle condition.

The objective is to develop a Regression model that estimates the market price of a used car based on its features.

### Dataset

**Dataset:** Craigslist Vehicles Dataset

**Source:** [Kaggle – Craigslist Vehicles](https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data)

### Important Features

- Manufacturer
- Model
- Year
- Price
- Odometer
- Fuel Type
- Transmission
- Vehicle Type
- Condition
- Drive Type

**Target Variable:** `price`

### Algorithms

- Linear Regression
- Ridge Regression
- Lasso Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

### Evaluation Metrics

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

### Learning Objectives

- Regression Algorithms
- Handling Numerical and Categorical Features
- Outlier Detection
- Feature Engineering
- Regularization
- Model Comparison
- Understanding Prediction Errors

---

# 3. Customer Segmentation

### Problem Statement

Businesses have customers with different purchasing behaviours. Treating all customers equally may not be an effective marketing strategy.

The objective is to group customers into meaningful segments based on their purchasing behaviour using Unsupervised Machine Learning.

### Dataset

**Dataset:** Online Retail Dataset

**Source:** [UCI Machine Learning Repository – Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail)

### Important Features

| Feature | Description |
|---|---|
| CustomerID | Unique customer identifier |
| InvoiceNo | Transaction identifier |
| Quantity | Number of products purchased |
| UnitPrice | Price per product |
| InvoiceDate | Date of purchase |

### Feature Engineering – RFM Analysis

- **Recency:** How recently a customer made a purchase.
- **Frequency:** How frequently a customer makes purchases.
- **Monetary:** How much money a customer spends.

### Algorithms

- K-Means Clustering
- Hierarchical Clustering
- DBSCAN

### Evaluation Metrics

- Silhouette Score
- Davies-Bouldin Index
- Cluster Visualization and Interpretation

### Learning Objectives

- Unsupervised Learning
- Clustering Algorithms
- RFM Analysis
- Feature Scaling
- Choosing the Number of Clusters
- Interpreting Customer Groups

---

# 4. Student Performance Pattern Analysis

### Problem Statement

Students have different academic backgrounds, study habits, and performance levels.

The objective is to identify patterns among students and discover groups with similar academic characteristics using Unsupervised Machine Learning.

### Dataset

**Dataset:** Student Performance Dataset

**Source:** [UCI Machine Learning Repository – Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance)

### Important Features

| Feature | Description |
|---|---|
| Studytime | Weekly study time |
| Absences | Number of school absences |
| Failures | Previous class failures |
| G1 | First-period grade |
| G2 | Second-period grade |
| G3 | Final grade |

### Algorithms

- K-Means Clustering
- Principal Component Analysis (PCA)
- t-SNE for Visualization

### Evaluation and Analysis

- Explained Variance Ratio (PCA)
- Silhouette Score (where appropriate)
- Cluster Visualization
- Academic Pattern Interpretation

### Learning Objectives

- Unsupervised Learning
- Dimensionality Reduction
- PCA
- t-SNE Visualization
- Identifying Hidden Patterns
- Interpreting Clusters

**Important:** Exclude final grades from clustering if the goal is to discover patterns using only information available before the final assessment. Use final grades separately to interpret the resulting groups.

---

# 5. Credit Card Fraud Detection

### Problem Statement

Credit card fraud is a major challenge for financial institutions. Fraudulent transactions may be difficult to identify because they represent only a small portion of all transactions.

The objective is to develop Machine Learning models that identify suspicious transactions and distinguish them from legitimate transactions.

### Dataset

**Dataset:** Credit Card Fraud Detection Dataset

**Source:** [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

### Important Features

- `Time` – Time elapsed between transactions.
- `Amount` – Transaction amount.
- `V1` to `V28` – Anonymized transaction features.
- `Class` – Target variable.

**Target Variable:**

- 0 – Normal Transaction
- 1 – Fraudulent Transaction

### Algorithms

- Logistic Regression
- Isolation Forest
- Local Outlier Factor (LOF)
- One-Class SVM

### Evaluation Metrics

- Precision
- Recall
- F1-Score
- Precision-Recall AUC
- Confusion Matrix

### Learning Objectives

- Imbalanced Datasets
- Anomaly Detection
- Supervised vs. Unsupervised Learning
- Class Imbalance Handling
- Precision and Recall
- Fraud Detection Techniques

**Important:** Accuracy alone is not reliable for this dataset because fraudulent transactions are highly underrepresented. Recall and Precision-Recall AUC are especially important.

---

# 6. Retail Sales Forecasting

### Problem Statement

Retail businesses need to estimate future sales to manage inventory, plan resources, and make business decisions.

The objective is to develop Machine Learning and Time Series models that forecast future sales using historical sales information and relevant factors.

### Dataset

**Dataset:** Store Sales – Time Series Forecasting

**Source:** [Kaggle – Store Sales Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data)

### Important Features

| Feature | Description |
|---|---|
| Date | Sales date |
| Store_nbr | Store identifier |
| Family | Product category |
| Sales | Total sales |
| Onpromotion | Number of products on promotion |
| Oil | Oil price information |
| Holidays | Holiday information |
| Transactions | Number of store transactions |

**Target Variable:** `sales`

### Algorithms

- Moving Average
- Exponential Smoothing
- ARIMA
- SARIMA
- Linear Regression
- Random Forest Regressor
- XGBoost

### Evaluation Metrics

- MAE
- RMSE
- RMSLE
- MAPE (where appropriate)

### Learning Objectives

- Time Series Analysis
- Trend and Seasonality
- Lag Features
- Rolling Averages
- Forecasting Techniques
- Time-Based Train/Test Splitting
- Forecast Evaluation

**Important:** Time Series projects require chronological splitting. Future information must not be used to predict sales. Only use features that would actually be available at the forecast date.

---

# 7. Movie Recommendation System

### Problem Statement

Movie streaming platforms contain thousands of movies, making it difficult for users to discover content that matches their interests.

A Recommendation System analyzes user preferences, movie ratings, and movie characteristics to suggest relevant movies.

The objective is to build a Movie Recommendation System that recommends movies based on user interests and similarities between movies or users.

### Dataset

**Dataset:** MovieLens 100K Dataset

**Source:** [GroupLens – MovieLens 100K Dataset](https://grouplens.org/datasets/movielens/100k/)

This dataset contains approximately 100,000 movie ratings from 1,000 users across 1,700 movies.

### Important Data

**Ratings Data**

| Feature | Description |
|---|---|
| User ID | Unique user identifier |
| Movie ID | Unique movie identifier |
| Rating | Rating given by the user |
| Timestamp | Time when the rating was given |

**Movie Data**

| Feature | Description |
|---|---|
| Movie ID | Unique movie identifier |
| Title | Movie name |
| Release Date | Movie release date |
| Genres | Movie categories |

### Recommendation Approaches

**1. Popularity-Based Recommendation**

Recommends movies based on overall popularity and rating statistics.

**2. Content-Based Filtering**

Recommends movies similar to those a user already likes, using movie information such as genres and titles.

**3. Collaborative Filtering**

Recommends movies based on the preferences and rating patterns of similar users.

**4. Hybrid Recommendation System**

Combines content-based and collaborative filtering to produce recommendations using multiple sources of information.

### Algorithms and Techniques

- Cosine Similarity
- TF-IDF Vectorization
- User-Based Collaborative Filtering
- Item-Based Collaborative Filtering
- K-Nearest Neighbors (KNN)
- Matrix Factorization
- Singular Value Decomposition (SVD)

### Evaluation Metrics

For rating prediction:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

For Top-N Recommendations:

- Precision@K
- Recall@K
- Mean Average Precision (MAP)
- Normalized Discounted Cumulative Gain (NDCG)

### Learning Objectives

- Recommendation Systems
- Content-Based Filtering
- Collaborative Filtering
- Similarity Measures
- User-Item Interaction Matrix
- Matrix Factorization
- Cold-Start Problem
- Top-N Recommendation Evaluation

**Important:** Keep training and testing ratings separate. Avoid using a user's test ratings when generating recommendations for that user. A time-based split can also help simulate recommendations for future interactions.

---

## Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| NumPy | Numerical Operations |
| Pandas | Data Manipulation |
| Matplotlib | Data Visualization |
| Seaborn | Statistical Visualization |
| Scikit-learn | Machine Learning |
| Statsmodels | Statistical and Time Series Models |
| XGBoost | Gradient Boosting |
| SciPy | Scientific Computing and Sparse Matrices |
| Jupyter Notebook | Experimentation and Analysis |

---

## General Machine Learning Workflow

Each project will follow these stages:

### 1. Problem Understanding
Understand the real-world problem and identify what needs to be predicted or discovered.

### 2. Data Collection
Download the dataset from a reliable source and understand its structure.

### 3. Exploratory Data Analysis (EDA)
- Understand dataset shape and data types.
- Check missing values.
- Analyze distributions.
- Identify relationships between features.
- Visualize important patterns.

### 4. Data Preprocessing
- Handle missing values.
- Remove duplicate records where appropriate.
- Encode categorical features.
- Scale numerical features when required.
- Handle outliers where appropriate.

### 5. Feature Engineering
Create useful features that can improve model performance.

### 6. Model Building
Train multiple algorithms suitable for the problem.

### 7. Model Evaluation
Evaluate each model using appropriate metrics.

### 8. Model Comparison
Compare models and understand why one model performs better than another.

### 9. Conclusion
Summarize findings, limitations, and possible improvements.

---

## Repository Structure

```text
Machine-Learning-Projects/
│
├── 01_Loan_Approval_Prediction/
│   ├── notebooks/
│   ├── data/
│   ├── models/
│   └── README.md
│
├── 02_Used_Car_Price_Prediction/
│   ├── notebooks/
│   ├── data/
│   ├── models/
│   └── README.md
│
├── 03_Customer_Segmentation/
│   ├── notebooks/
│   ├── data/
│   ├── models/
│   └── README.md
│
├── 04_Student_Performance_Analysis/
│   ├── notebooks/
│   ├── data/
│   ├── models/
│   └── README.md
│
├── 05_Credit_Card_Fraud_Detection/
│   ├── notebooks/
│   ├── data/
│   ├── models/
│   └── README.md
│
├── 06_Retail_Sales_Forecasting/
│   ├── notebooks/
│   ├── data/
│   ├── models/
│   └── README.md
│
├── 07_Movie_Recommendation_System/
│   ├── notebooks/
│   ├── data/
│   ├── models/
│   └── README.md
│
├── requirements.txt
└── README.md
```

*Note: Large datasets should not normally be uploaded directly to GitHub. Download them from their original sources and keep local data files out of version control where appropriate.*

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/Machine-Learning-Projects.git
```

### 2. Navigate to the Project

```bash
cd Machine-Learning-Projects
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### Example requirements.txt

```text
numpy
pandas
matplotlib
seaborn
scikit-learn
jupyter
statsmodels
xgboost
scipy
```

---

## Learning Objectives

Through these seven projects, I aim to develop practical knowledge of:

- Supervised Machine Learning
- Unsupervised Machine Learning
- Classification and Regression
- Clustering Algorithms
- Anomaly Detection
- Time Series Forecasting
- Recommendation Systems
- Feature Engineering
- Data Preprocessing
- Model Evaluation and Selection
- Dimensionality Reduction
- Similarity Measures and Matrix Factorization

---

## Project Development Status

| Project | Status |
|---|---|
| Loan Approval Prediction | Planned |
| Used Car Price Prediction | Planned / Existing project to upgrade |
| Customer Segmentation | Planned |
| Student Performance Analysis | Planned |
| Credit Card Fraud Detection | Planned |
| Retail Sales Forecasting | Planned |
| Movie Recommendation System | Planned |

*Update this table as each project progresses. Add model results only after actually training and evaluating the models.*

---

## Final Goal

The goal of this portfolio is to build a strong foundation in Machine Learning through practical implementation.

Rather than depending on a single algorithm, I want to understand:

- Why a particular algorithm is suitable for a problem.
- How different algorithms work.
- How preprocessing affects model performance.
- How to select appropriate evaluation metrics.
- How to compare models fairly.
- How Machine Learning can solve real-world problems.
- How recommendation systems learn from user preferences and item similarities.

**This portfolio represents my continuous learning journey in Machine Learning and Data Science.**

---

**Author:** Your Name  
**GitHub:** [Your GitHub Profile](https://github.com/your-username)  
**LinkedIn:** [Your LinkedIn Profile](https://www.linkedin.com/)    