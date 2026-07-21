# Telco Customer Churn Classification

## Project overview

Customer churn is a major concern for telecom companies because losing existing customers can increase acquisition costs, reduce recurring revenue, and negatively affect customer perception.

This project develops a supervised machine-learning solution to classify whether a telecom customer is likely to churn. Eight classification models were evaluated using the same leakage-safe preprocessing and five-fold stratified cross-validation process.

The final solution includes:

- A validated Logistic Regression classification pipeline
- Customer-level churn prediction
- Historical churn analysis and segment insights
- Customer-specific model signals
- Scenario analysis
- Retention and win-back campaign targeting
- Downloadable customer and campaign reports

---

## Project objective

To build and compare classification models that determine customer churn from telecom customer information and select the model that provides the strongest overall performance, stability, generalisation, and interpretability.

---

## Dataset

The project uses the Telco Customer Churn dataset containing:

- **7,043 customer records**
- **21 original columns**
- **19 modelling predictors**
- **1 binary target:** `Churn`
- **1 unique identifier:** `customerID`

Dataset source: [Telco Customer Churn dataset on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

### Information covered

The dataset includes:

- Customer demographics
- Account tenure
- Phone and internet services
- Security and technical-support services
- Contract type
- Billing preferences
- Payment method
- Monthly and total charges
- Historical churn status

### Target distribution

| Churn status | Customers | Share |
|---|---:|---:|
| No | 5,174 | 73.46% |
| Yes | 1,869 | 26.54% |

The target is imbalanced, so model performance was assessed using accuracy together with balanced accuracy, precision, recall, F1-score, ROC-AUC, and PR-AUC.

---

## Data preparation

The main data-validation and preparation steps included:

- Preserving the original raw dataset
- Validating all column names and data types
- Checking duplicate rows and customer IDs
- Inspecting blank and whitespace-only values
- Converting `TotalCharges` to numeric
- Replacing the 11 blank `TotalCharges` values with `0.0` after confirming that all affected customers had `tenure = 0`
- Validating service-field relationships such as:
  - `PhoneService` and `MultipleLines`
  - `InternetService` and internet-related services
- Excluding `customerID` from model training
- Encoding `Churn` as:
  - `No = 0`
  - `Yes = 1`

The final model uses:

- 3 continuous numerical variables
- 1 binary numerical variable
- 15 categorical variables

The 19 raw predictors are transformed into 45 model-ready features through the saved preprocessing pipeline.

---

## Exploratory analysis highlights

The analysis identified several important churn patterns in the historical dataset:

- Overall churn rate: **26.54%**
- Month-to-month contract churn rate: **42.71%**
- Electronic-check customer churn rate: **45.29%**
- Fibre-optic customer churn rate: **41.89%**
- Customers without online security had a churn rate of approximately **41.77%**
- Customers without technical support had a churn rate of approximately **41.64%**
- New customers with high monthly charges showed the highest visible tenure-charge cohort churn rate at approximately **75.91%**

These are historical associations and should not be interpreted as proof that any individual characteristic causes churn.

---

## Preprocessing and validation approach

A reusable scikit-learn pipeline was created with:

- `StandardScaler` for continuous numerical features
- Passthrough treatment for `SeniorCitizen`
- `OneHotEncoder(handle_unknown="ignore")` for categorical features
- A classification model as the final pipeline step

Five-fold stratified cross-validation was used so that every fold maintained approximately the same churn proportion.

Preprocessing was fitted only on the training portion of each fold, preventing data leakage.

No separate holdout test set was created. Reported model results are therefore cross-validation estimates rather than independent test-set or production results.

---

## Models compared

The following classifiers were evaluated:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. K-Nearest Neighbours
5. Support Vector Machine
6. Gaussian Naive Bayes
7. Gradient Boosting
8. XGBoost

A Dummy Classifier was also evaluated as a minimum benchmark.

---

## Final model

### Selected model: Logistic Regression

Logistic Regression was selected because it achieved the strongest overall baseline performance while remaining stable, interpretable, and easy to integrate into the Streamlit application.

### Validated five-fold cross-validation performance

| Metric | Result |
|---|---:|
| Accuracy | 80.56% |
| Accuracy standard deviation | 1.07 percentage points |
| Balanced accuracy | 72.52% |
| Precision | 65.88% |
| Recall | 55.37% |
| F1-score | 60.16% |
| ROC-AUC | 84.50% |
| PR-AUC | 65.67% |
| Training accuracy | 80.63% |
| Absolute training-validation gap | 0.07 percentage points |

### Why Logistic Regression was selected

- Highest mean cross-validation accuracy among the compared models
- Highest baseline F1-score among the compared models
- Strong ROC-AUC and PR-AUC
- Very small training-validation gap
- Stable performance across folds
- Direct probability output
- Greater interpretability than more complex alternatives
- Straightforward integration into a reusable prediction pipeline

The final classification threshold remains fixed at:

```text
0.50
```

---

## Saved artifacts

The project saves the following validated artifacts:

```
artifacts/
├── classification_model_comparison.csv
├── final_telco_churn_metadata.json
└── final_telco_churn_pipeline.pkl

```

The saved pipeline contains both preprocessing and the fitted Logistic Regression classifier.

A reload-validation check confirmed that:

- The saved pipeline loads successfully
- Reloaded class predictions match the in-memory pipeline
- Reloaded churn probabilities match the in-memory pipeline

---
## Streamlit application

The Streamlit application extends the classification model into a decision-support tool for customer-service, marketing, and management teams.

**Streamlit App link:** [Click here](https://ai-telco-customer-churnprediction.streamlit.app/) 


**1. Customer prediction**

Users can enter the 19 customer attributes and obtain:

- Predicted class: Churn or No churn
- Churn probability
- Retention probability
- Risk interpretation
- Recommended retention actions
- Customer-specific model signals
- Downloadable prediction summary

The application validates logical service combinations, such as phone-service and internet-service dependencies.

**2. Customer-specific risk signals**

The application shows the active transformed features that push the Logistic Regression score:

- Towards higher estimated churn risk
- Towards lower estimated churn risk

The displayed values are contributions to the model’s log-odds score. They are not probability changes and do not prove causation.

**3. Scenario analysis**

Users can change selected customer attributes, including:

- Contract type
- Payment method
- Online security
- Technical support

The application then compares:

- Current churn probability
- Scenario churn probability
- Estimated percentage-point change
- Current and scenario classifications

Scenario results are model sensitivity estimates, not guaranteed outcomes or causal forecasts.

**4. Churn dashboard**

The dashboard provides:

- Overall churn rate
- Number of churned customers
- Highest-churn payment method
- Churn rate by contract type
- Churn rate by payment method
- Churn risk by tenure and monthly-charge band
- Churn rate across service-support cohorts
- Global Logistic Regression coefficient-magnitude summary
- Predicted risk-band analysis
- Customer-segment deep dives
- Downloadable management summaries

The sidebar filters allow users to analyse selected customer populations by contract, service, payment, tenure, charges, demographics, security, and support characteristics.

**5. Retention and win-back campaign workspace**

The application separates current-customer retention from historically churned-customer reactivation.

Available campaign objectives include:

- High-risk customer retention
- Win-back and reactivation
- Contract conversion
- Automatic payment migration
- Support and security onboarding
- Early-tenure onboarding
- High-risk customer retention

Targets customers recorded as 'Churn = No' and ranks them by model-estimated churn probability.

**Win-back and reactivation**

Targets customers recorded as Churn = Yes for:

- Service-recovery outreach
- Feedback collection
- Reactivation campaigns
- Return incentives

For win-back campaigns, the historical churn score is not a prediction of reactivation success.

**Campaign lists include:**

- Customer ID
- Customer status
- Model score
- Risk or historical score band
- Customer segment
- Account and service information
- Main risk flags
- Recommended campaign action

Target lists can be downloaded as CSV files.

**6. Raw customer data**

The raw-data tab provides:

- Filtered customer records
- Customer ID search
- Displayed customer count
- Displayed churn count
- Displayed churn rate
- Downloadable filtered customer lists

---

## Software used
Python 3.12.0
Jupyter Notebook
Visual Studio Code
Streamlit

The exact package versions are pinned in `requirements.txt`.

----

## Future improvements

Potential future extensions include:

- Validation on a separate and more recent customer dataset
- Independent holdout or time-based evaluation
- Threshold optimisation based on business costs
- Cost-sensitive learning
- Campaign-response tracking
- Measurement of retention and win-back conversion rates
- Integration with current active-customer records
- Controlled testing of retention interventions
- Periodic model retraining using newly observed customer outcomes

----

## Conclusion

This project demonstrates an end-to-end telecom churn-classification workflow covering data validation, exploratory analysis, leakage-safe preprocessing, model comparison, final-model selection, artifact validation, and an interactive Streamlit decision-support application.

Logistic Regression was selected as the final classifier because it provided the strongest combination of cross-validation performance, stability, generalisation, probability output, interpretability, and application suitability.

The resulting application supports more than individual churn classification. It enables historical churn analysis, customer risk review, scenario comparison, targeted retention planning, and clearly separated win-back campaigns for previously churned customers.

---
