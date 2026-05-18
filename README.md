🚨 Financial Fraud Detection in Credit Transactions

A machine learning-based fraud detection system designed to identify suspicious credit card transactions using advanced data mining techniques, evaluation metrics, and comparative model analysis.

📌 Project Overview

Financial fraud is one of the biggest challenges in the banking and fintech industry. Fraudulent transactions not only cause financial losses but also reduce customer trust in digital payment systems.

This project focuses on:

Detecting fraudulent credit card transactions
Handling highly imbalanced financial datasets
Comparing machine learning models for fraud detection
Evaluating fraud detection performance using advanced metrics
Designing a simple warehouse architecture for analytical processing

Unlike generic classification projects, this system specifically addresses the real-world issue of class imbalance, where fraudulent transactions form less than 1% of the total dataset.

 Objectives
Detect fraudulent credit card transactions using machine learning
Analyze transaction behavior patterns
Compare multiple classification models
Improve fraud detection sensitivity using balanced learning
Evaluate model effectiveness beyond simple accuracy

📊 Dataset Information
Dataset Used: Credit Card Fraud Detection Dataset (Kaggle)

Dataset Characteristics
Total Transactions: 284,807
Fraudulent Transactions: 492
Features: 31
Target Variable:
0 → Legitimate Transaction
1 → Fraudulent Transaction
Important Observation

The dataset is extremely imbalanced, making fraud detection a challenging classification problem.

Core Concepts Implemented
🔹 Data Mining Techniques
Logistic Regression
Random Forest Classification
Binary Classification
Feature Correlation Analysis

🔹 Data Warehousing Concepts
A simplified Star Schema was designed to represent analytical transaction storage.

Fact Table
Transactions
Dimension Tables
Customer Dimension
Time Dimension
Transaction Dimension

This structure supports analytical querying and fraud pattern analysis.

⚙️ Technologies Used
Technology	Purpose
Python	Core Programming
Pandas	Data Processing
NumPy	Numerical Operations
Matplotlib	Visualization
Seaborn	Statistical Graphs
Scikit-learn	Machine Learning Models
📈 Visualizations Implemented
✅ Fraud vs Normal Transaction Distribution

Highlights severe class imbalance in the dataset.

✅ Correlation Heatmap

Used to analyze relationships between transaction features and identify hidden patterns.

🤖 Machine Learning Models
1️⃣ Logistic Regression (Balanced)

Implemented with:

class_weight='balanced'
Why?

Standard Logistic Regression performs poorly on imbalanced datasets.
Balanced weighting improves fraud sensitivity.

Results
High Recall
Lower Precision
Better fraud capture rate
2️⃣ Random Forest Classifier

Ensemble learning model used for performance improvement.

Why Random Forest?
Handles complex relationships
Reduces overfitting
Better for anomaly detection tasks
Results
Very High Accuracy
Strong Precision & Recall Balance
Better overall fraud detection capability
📊 Evaluation Metrics

Instead of relying only on accuracy, the project evaluates:

Accuracy
Precision
Recall
F1 Score
Confusion Matrix
Why Accuracy Alone Is Misleading?

In imbalanced datasets, a model can predict almost everything as "normal" and still achieve high accuracy.

This project prioritizes:

Recall → Detecting fraud cases
Precision → Reducing false alarms
🔍 Key Findings
Logistic Regression
Detected most fraud cases
Produced many false positives
Strong recall performance
Random Forest
Significantly better balance
Higher precision and F1-score
More practical for real-world deployment

🚀 How to Run the Project
Step 1 — Install Dependencies
pip install pandas numpy matplotlib seaborn scikit-learn
Step 2 — Download Dataset
Download:
creditcard.csv from kaggle
Place it in the same folder as:

fraud_detection.py
Step 3 — Run the Program
python fraud_detection.py

📁 Project Structure
Fraud-Detection-Project/
│
├── creditcard.csv
├── fraud_detection.py
├── screenshots/
└── README.md

🧪 Sample Output
Logistic Regression
Accuracy ≈ 97%
Recall ≈ 91%
Random Forest
Accuracy ≈ 99.9%
Precision ≈ 93%
F1 Score ≈ 87%

⚠️ Challenges Faced
Severe class imbalance
High false positive rates
Large dataset processing
Logistic Regression convergence warnings

💡 Future Improvements
Real-time fraud monitoring
Deep Learning models
XGBoost implementation
Stream processing for live banking systems
Web dashboard for fraud analytics

🏁 Conclusion

This project demonstrates how machine learning and data mining techniques can be applied to real-world financial security problems.

The implementation shows that:

Handling imbalance is critical
Evaluation metrics matter more than raw accuracy
Ensemble methods like Random Forest outperform simpler models in fraud detection tasks

The project successfully combines:

Data preprocessing
Warehousing concepts
Machine learning
Visualization
Analytical interpretation

into a complete fraud detection pipeline.

👩‍💻 Author
Bhumika Chandrakant Patrange
D Y Patil International University
