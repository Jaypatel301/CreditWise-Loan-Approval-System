# CreditWise Loan Approval System 

## Problem Statement

CreditWise is a loan approval system based on the SecureTrust Bank case study. Manual loan verification can be time-consuming and inconsistent. The project applies supervised machine learning to historical applicant information to predict whether a loan application was approved or rejected and to explore how prediction could support human verification.

The case study identifies two business concerns:

- Good customers may be rejected, leading to loss of business.
- High-risk customers may be approved, leading to financial losses.

To address these concerns, the project prioritizes **Precision first**, **Recall second**, followed by F1 Score and Accuracy. Precision measures how many predicted approvals match recorded approvals; recall measures how many recorded approvals are correctly identified. These are proxies for the business objectives because the dataset records approval decisions, not actual repayment or default outcomes.

## Dataset

The original CSV contains 1,000 records and 20 attributes, including the target column. Every column contains 50 missing values (5%), for a total of 1,000 missing cells. There are no exact duplicate rows.

| Feature group | Attributes |
|---|---|
| Applicant information | Applicant_ID, Age, Gender, Marital_Status, Dependents, Education_Level |
| Employment and income | Employment_Status, Employer_Category, Applicant_Income, Coapplicant_Income |
| Financial and credit information | Credit_Score, Existing_Loans, DTI_Ratio, Savings, Collateral_Value |
| Loan details | Loan_Amount, Loan_Term, Loan_Purpose, Property_Area |
| Target | Loan_Approved (Yes = Approved, No = Rejected) |

Of the original records, 298 have approved labels, 652 have rejected labels, and 50 have missing approval labels.

## Tools and Technologies

Python, NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn and Jupyter Notebook.

## Steps Followed

1. Loaded the loan approval CSV using Pandas and inspected its sample records, shape and missing values.
2. Applied SimpleImputer with mean imputation for numerical columns and most-frequent imputation for categorical columns. The notebook's post-imputation check reports no missing values.
3. Explored the loan approval distribution and categorical features, including gender, education, employment and marital status, using pie and bar charts.
4. Created histograms to analyze applicant and co-applicant income, and box plots to compare income, credit score, DTI ratio and savings by approval status. Explored distributions by approval class; no explicit outlier removal was performed.
5. Dropped Applicant_ID because it is an identifier rather than a meaningful input feature for the model.
6. Applied LabelEncoder to Education_Level and Loan_Approved (No = 0, Yes = 1).
7. Applied OneHotEncoder with `drop="first"` and `handle_unknown="ignore"` to Employment_Status, Marital_Status, Loan_Purpose, Property_Area, Employer_Category and Gender. The resulting dataset has 27 input features and one target column.
8. Created a correlation heatmap for the numerical and encoded features to study their relationships with the target.
9. Split the dataset into 80% training data (800 records) and 20% testing data (200 records) using `random_state=42`.
10. Applied StandardScaler by fitting it on the training data and transforming both training and testing data. Used scaled inputs for Logistic Regression, KNN, Gaussian Naive Bayes and SVC, and unscaled inputs for tree-based models.
11. Trained and evaluated eight algorithms: Logistic Regression, K-Nearest Neighbors, Gaussian Naive Bayes, Support Vector Classifier, Decision Tree, Random Forest, Gradient Boosting and AdaBoost.
12. Manually experimented with KNN neighbor counts (3–15, odd values), Decision Tree maximum depths (2–10), Random Forest maximum depths (2–9) and Random Forest estimator counts (10, 20, 50, 100, 150, 200, 250, 500). The notebook retained KNN with k = 5, a Decision Tree with depth = 6 and a Random Forest with 50 trees and depth = 7.
13. Compared the models using Precision, Recall, F1 Score, Accuracy and Confusion Matrix. Prioritized Precision to reduce incorrect predicted approvals, then Recall to reduce missed recorded approvals.
14. Selected Random Forest as the preferred original-feature model based on its 84.38% precision among the eight retained models.
15. Engineered DTI_Ratio_sq (`DTI_Ratio ** 2`) and Credit_Score_sq (`Credit_Score ** 2`), replacing their original features.
16. Retrained Random Forest with 50 estimators and maximum depth 7 using the transformed features. Its precision increased to 84.75%, while recall, F1 and accuracy decreased. Under the stated precision-first objective, this was the preferred final experiment.

## Visualizations

The following EDA charts were extracted from the saved outputs of the original notebook.

### Loan Approval Distribution

<img width="389" height="409" alt="loan-approval-distribution" src="https://github.com/user-attachments/assets/43a063c8-5f00-4f00-a758-084de8bd106a" />

### Gender Distribution

<img width="571" height="432" alt="gender-distribution" src="https://github.com/user-attachments/assets/68d2d0b2-1285-4f17-9ab7-cbb744b7b533" />

### Education Distribution

<img width="571" height="433" alt="education-distribution" src="https://github.com/user-attachments/assets/28e49f00-1b61-4255-90ce-eae217cb3e30" />

### Employment Distribution

<img width="571" height="433" alt="employment-distribution" src="https://github.com/user-attachments/assets/39646504-0c08-417d-94a4-69d006561192" />

### Marital Status Distribution

<img width="571" height="433" alt="marital-status-distribution" src="https://github.com/user-attachments/assets/89205cf1-d6c9-447a-a001-ea8570d04c40" />

### Applicant Income Distribution

<img width="571" height="433" alt="applicant-income-distribution" src="https://github.com/user-attachments/assets/926b2f5e-09cf-4476-adcd-e4a4f9a77b76" />

### Co-applicant Income Distribution

<img width="571" height="433" alt="coapplicant-income-distribution" src="https://github.com/user-attachments/assets/30873ffc-75c1-408f-a71d-8f63a29bc08f" />

### Financial Features Boxplots

<img width="629" height="470" alt="financial-features-boxplots" src="https://github.com/user-attachments/assets/24bc3811-621c-4137-bd66-02b163d9b2b1" />

### Credit Score by Loan Approval

<img width="563" height="433" alt="credit-score-by-approval" src="https://github.com/user-attachments/assets/882eecfa-9b68-45d7-8929-6aea41cd20d4" />

### Applicant Income by Loan Approval

<img width="563" height="433" alt="applicant-income-by-approval" src="https://github.com/user-attachments/assets/7c80667e-4262-4707-a418-12f5ea8eb521" />

### Correlation Heatmap

<img width="1337" height="896" alt="correlation-heatmap" src="https://github.com/user-attachments/assets/e89bfdfa-a778-4a23-bab0-a1629c67260f" />

### Model Accuracy Comparison

<img width="1409" height="806" alt="model-accuracy-comparison" src="https://github.com/user-attachments/assets/82080482-3aa0-4e7e-8146-08a08c87000b" />


## Model Performance Comparison

The following results come from the notebook's retained model evaluations before feature engineering. Precision, recall and F1 Score refer to the positive class (approved).

| Model | Precision | Recall | F1 Score | Accuracy |
|---|---:|---:|---:|---:|
| Random Forest (50 trees, depth 7) | **84.38%** | 88.52% | 86.40% | **91.50%** |
| Gradient Boosting | 83.33% | 90.16% | 86.61% | **91.50%** |
| Decision Tree (depth 6) | 83.08% | 88.52% | 85.71% | 91.00% |
| AdaBoost | 80.88% | 90.16% | 85.27% | 90.50% |
| Gaussian Naive Bayes | 80.36% | 73.77% | 76.92% | 86.50% |
| Support Vector Classifier | 80.36% | 73.77% | 76.92% | 86.50% |
| Logistic Regression | 78.33% | 77.05% | 77.69% | 86.50% |
| KNN (k = 5) | 62.75% | 52.46% | 57.14% | 76.00% |

Random Forest achieved the highest precision among the retained original-feature models, while Gradient Boosting recorded a higher recall and F1 Score. Both achieved 91.50% accuracy. Random Forest was preferred because precision was the project's first priority.

## Feature Engineering and Final Model Selection

| Metric | Original Features | Squared Features |
|---|---:|---:|
| Precision (first priority) | 84.38% | **84.75%** |
| Recall (second priority) | **88.52%** | 81.97% |
| F1 Score | **86.40%** | 83.33% |
| Accuracy | **91.50%** | 90.00% |
| False Positives | 10 | 9 |
| False Negatives | 7 | 11 |

The final experimental Random Forest uses `n_estimators=50`, `max_depth=7`, `bootstrap=True` and `random_state=42`. Squaring Credit_Score and DTI_Ratio increased precision by approximately 0.37 percentage points, reducing incorrect predicted approvals from 10 to 9. However, missed recorded approvals increased from 7 to 11.

### Final Model Confusion Matrix

| Actual / Predicted | Rejected (0) | Approved (1) |
|---|---:|---:|
| Rejected (0) | 130 | 9 |
| Approved (1) | 11 | 50 |

The model correctly classified 180 out of 200 test records. Its selection reflects the precision-first objective, not an independently demonstrated financial benefit.

## Key Insights and Potential Business Applications

- Loan approval labels are imbalanced. After categorical imputation, 70.2% of applications are labeled rejected and 29.8% approved, including 50 imputed rejection labels.
- Credit_Score has a positive correlation with the encoded target (+0.4512), while DTI_Ratio has a negative correlation (-0.4448) in the processed dataset.
- In the original CSV, applicants with observed approved labels and credit scores have a mean credit score of 726.89, compared with 651.56 for rejected records.
- Approved records have an observed mean DTI ratio of approximately 0.25, compared with 0.39 for rejected records. The observed mean applicant income is 11,797.24 for approved records and 10,405.84 for rejected records, in the dataset's units.
- Model comparison demonstrates why accuracy alone is not sufficient when errors have different consequences.
- The precision-first experiment illustrates a trade-off between incorrect predicted approvals and missed recorded approvals; human review remains essential.

These are descriptive associations and exploratory performance results, not validated credit eligibility rules or causal relationships.

## Skills Demonstrated

Data preprocessing, missing-value treatment, exploratory data analysis, categorical encoding, correlation analysis, feature scaling, supervised machine learning, classification, ensemble learning, manual hyperparameter tuning, model evaluation, feature engineering and business-oriented metric selection.

l

## Final Precision and Recall Comparison

<img width="1390" height="963" alt="precision-recall-comparison" src="https://github.com/user-attachments/assets/f38d9c16-33bc-4a50-83cb-6c8b8853b59e" />

The squared-feature Random Forest achieved the highest precision (84.75%) among the retained model configurations shown, compared with 84.38% before feature engineering. Recall is 81.97%, F1 Score is 83.33% and Accuracy is 90.00%. The final experimental model is preferred under the stated precision-first priority despite the decline in other metrics.
