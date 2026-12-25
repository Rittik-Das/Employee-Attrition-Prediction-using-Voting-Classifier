# Employee Attrition Prediction using Voting Classifier
![Project Workflow](project_workflow.png)
## 1. Problem Definition

The Employee Attrition Prediction task is a supervised binary classification problem aimed at identifying employees who are likely to resign from an organization (Attrition: Yes/No).

Because employee turnover generates substantial costs related to recruitment, onboarding, and lost institutional knowledge, the business objective is to construct an ensemble model using a Voting Classifier. By aggregating predictions across multiple distinct learning algorithms, management can shift from a reactive post-resignation response to a predictive, preventative strategy that identifies dissatisfaction early and enables targeted retention measures.

## 2. Concepts Used

- **Supervised Binary Classification:** Training models to classify employees into positive (1 for Attrition = "Yes") and negative (0 for Attrition = "No") risk categories.
- **Ensemble Learning (Voting Classifier):** Aggregating predictions across multiple diverse base models to improve stability, lower variance, and boost predictive performance over any individual algorithm.
- **Hard Voting (Majority Rule):** Aggregating class predictions by having each base model cast a single vote and taking the majority class label.
- **Soft Voting - Simple Average:** Computing the arithmetic mean of predicted class probabilities across all base models to determine the final output label.
- **Soft Voting - Weighted Average:** Assigning explicit performance-based weights to base models so higher-performing algorithms exert greater influence on the final probability average.
- **Exploratory Data Analysis & Feature Engineering:** Preprocessing demographic, role-based, satisfaction, and financial features while dropping uninformative static variables.

## 3. Tech Stack Used

- **Language:** Python
- **Data Manipulation & Analysis:** pandas, numpy
- **Data Visualization:** matplotlib, seaborn
- **Machine Learning Frameworks:** scikit-learn (VotingClassifier, RandomForestClassifier, GradientBoostingClassifier, train_test_split, classification metrics), xgboost (XGBClassifier)
- **Development Environment:** Jupyter Notebook / Google Colab

## 4. Implementation Workflow

- **Import Necessary Libraries:** Load packages for data manipulation (pandas, numpy), visualization (matplotlib, seaborn), model construction (RandomForest, GradientBoosting, XGBoost), and ensemble orchestration (VotingClassifier).

- **Import the Dataset:** Read the dataset containing employee demographics, employment background, satisfaction surveys, compensation figures, and the target variable (Attrition).

- **Exploratory Data Analysis (EDA):** Inspect feature distributions, missing values, correlations, and target variable balance across feature categories:

  - **Demographics & Profile:** Age, Gender, MaritalStatus, Education, EducationField, DistanceFromHome.
  - **Role & Tenure:** Department, JobRole, JobLevel, JobInvolvement, OverTime, BusinessTravel, TotalWorkingYears, YearsAtCompany, YearsInCurrentRole, YearsSinceLastPromotion, YearsWithCurrManager, NumCompaniesWorked.
  - **Satisfaction Indicators:** EnvironmentSatisfaction, JobSatisfaction, RelationshipSatisfaction, WorkLifeBalance.
  - **Compensation & Performance:** MonthlyIncome, DailyRate, HourlyRate, MonthlyRate, PercentSalaryHike, PerformanceRating, StockOptionLevel.
  - **Static Metadata:** Inspect zero-variance/identifier columns (EmployeeCount, EmployeeNumber, StandardHours, Over18).

- **Feature Engineering & Preprocessing:**
  - Drop non-informative static fields (EmployeeCount, EmployeeNumber, StandardHours, Over18).
  - Apply categorical encoding (one-hot or ordinal) to textual fields (BusinessTravel, Department, EducationField, Gender, JobRole, MaritalStatus, OverTime).
  - Convert the target variable (Attrition: Yes → 1, No → 0).
  - Perform feature scaling and split the dataset into training and testing sets.

- **Voting Classifier (Hard Voting):** Train an ensemble using hard majority-rule voting across three optimized base models (Random Forest, Gradient Boost, and XGBoost).

- **Voting Classifier (Soft - Weighted Average):** Construct a soft voting ensemble that calculates a weighted average of predicted probabilities based on individual model performance weights.

- **Voting Classifier (Soft - Simple Average):** Construct a soft voting ensemble that calculates an unweighted arithmetic mean of predicted probabilities across all base models.

- **Model Evaluation & Comparison:** Evaluate and compare all three voting architectures on unseen test data using evaluation metrics (Accuracy, Precision, Recall, F1-Score, ROC-AUC) to select the optimal model for employee retention planning.

## 5. Dataset Description

- **Age:** The chronological age of the employee.
- **Attrition:** Whether the employee left the organization (Yes/No).
- **BusinessTravel:** Frequency of business-related travel for the employee.
- **DailyRate:** The base rate of pay calculated on a daily basis.
- **Department:** The department in which the employee works.
- **DistanceFromHome:** The distance in units between the employee's home and the office.
- **Education:** A numerical scale representing the employee's level of formal education.
- **EducationField:** The subject area of the employee’s highest degree.
- **EmployeeCount:** A static count of employees, usually 1 for all records.
- **EmployeeNumber:** A unique identification number assigned to each employee.
- **EnvironmentSatisfaction:** Numerical rating of satisfaction with the work environment.
- **Gender:** The biological sex of the employee.
- **HourlyRate:** The hourly wage rate of the employee.
- **JobInvolvement:** A numerical rating of how involved the employee is in their job.
- **JobLevel:** The hierarchical level or rank of the employee within the company.
- **JobRole:** The specific job title or functional role of the employee.
- **JobSatisfaction:** Numerical rating of satisfaction with the current job.
- **MaritalStatus:** The current marital status of the employee.
- **MonthlyIncome:** The employee's total gross monthly compensation.
- **MonthlyRate:** A monthly pay rate indicator distinct from income.
- **NumCompaniesWorked:** The total number of companies the employee has worked for previously.
- **Over18:** An indicator of whether the employee is over the age of 18.
- **OverTime:** Whether the employee works overtime (Yes/No).
- **PercentSalaryHike:** The percentage increase in salary received in the last hike.
- **PerformanceRating:** A numerical rating of the employee's recent performance.
- **RelationshipSatisfaction:** A numerical rating of the employee's satisfaction with workplace relationships.
- **StandardHours:** The number of standard hours an employee is required to work.
- **StockOptionLevel:** The level of stock options granted to the employee.
- **TotalWorkingYears:** The total number of years the employee has spent in the workforce.
- **TrainingTimesLastYear:** The number of training sessions the employee attended in the previous year.
- **WorkLifeBalance:** A numerical rating of the employee’s perceived work-life balance.
- **YearsAtCompany:** The number of years the employee has spent at the current company.
- **YearsInCurrentRole:** The number of years the employee has been in their current position.
- **YearsSinceLastPromotion:** The number of years passed since the employee’s last promotion.
- **YearsWithCurrManager:** The number of years the employee has reported to their current manager.
