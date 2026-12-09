# AI Student Performance Analyzer (AI-SS-010)

Predicts student performance categories, groups similar students and suggests improvements.

## Setup
    pip install -r requirements.txt
    python analyzer.py

Charts, CSV files and report.txt are written to `outputs/`.

## Method
1. 500 synthetic student records
2. Exploratory charts (distribution, correlation)
3. Random Forest tuned with 5-fold grid search, compared with Logistic Regression
4. Feature importance and confusion matrix
5. K-means clustering (3 groups)
6. Rule-based recommendations

## Limitation
The data is synthetic: the score is a formula of five features plus random noise.
The model learns that formula, so results do not show what affects real students.

## Sample Output

![Performance distribution](distribution.png)
![Feature correlation](correlation.png)
![Feature importance](feature_importance.png)
![Confusion matrix](confusion_matrix.png)
![Student clusters](clusters.png)

Task link: https://www.freeinternships.in/ai-data-science-internship/free-ai-data-science-internship-student-performance-analyzer-ai-ss-010.php
