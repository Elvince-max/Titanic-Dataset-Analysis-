                Titanic Survival Prediction
Project Overview

This project aims to predict the survival of passengers on the Titanic using various machine learning techniques. It involves a comprehensive data science workflow, including data cleaning, feature engineering, feature transformation, feature selection, model training, and evaluation.

Data Cleaning Decisions
Missing Value Handling:

Age: Imputed missing values using the median due to potential skewness.
Embarked: Imputed missing values using the mode as it's a categorical feature.
Cabin: Dropped due to a very high percentage (77.10%) of missing values.
Outlier Handling:

Age and Fare: Outliers were handled using capping (Winsorization). Values below the 5th percentile were replaced with the 5th percentile, and values above the 95th percentile were replaced with the 95th percentile. This mitigates outlier impact while retaining data points.
Data Consistency:

Duplicates: Checked for duplicate rows; no duplicates were found.
Feature Engineering
Several new features were engineered to capture more complex patterns:

FamilySize: Created by summing SibSp (siblings/spouses aboard) + Parch (parents/children aboard) + 1 (for the passenger themselves).
IsAlone: A binary feature indicating whether a passenger was traveling alone (FamilySize == 1).
Title: Extracted from the Name column (e.g., 'Mr', 'Mrs', 'Miss', 'Master'). Rare titles were grouped into 'Rare'.
AgeGroup: Categorized Age into 'Child', 'Teen', 'Adult', and 'Senior'.
FarePerPerson: Calculated as Fare divided by FamilySize to normalize fare based on family size.
Interaction Features:
Age_x_Title_*: Interactions between Age and one-hot encoded Title categories (e.g., Age_x_Title_Mr).
Fare_x_Pclass_*: Interactions between Fare and one-hot encoded Pclass categories (e.g., Fare_x_Pclass_3).
Feature Transformation
Skewed Feature Transformation: Features identified as highly skewed (absolute skewness > 0.75, including Age_x_Title_Rare, SibSp, Fare_x_Pclass_2, FarePerPerson, Fare_x_Pclass_3, Parch, FamilySize, Age_x_Title_Mrs, Age_x_Title_Miss, Fare) were transformed using np.log1p to reduce skewness and improve model performance.

Feature Scaling: All numerical features (including original and engineered numerical features) were scaled using StandardScaler to have a mean of 0 and a standard deviation of 1. This ensures that features contribute equally to the model.

Feature Selection Methodology and Final Features Used
Feature selection was performed using a combination of:

Correlation Analysis: To identify and remove highly correlated/redundant features.
Feature Importance (Random Forest): To rank features based on their predictive power.
Recursive Feature Elimination (RFE): To select an optimal subset of features by recursively training a model and eliminating less important features.
Final Selected Features for Model Training:

Age
Fare
FamilySize
FarePerPerson
Sex_male
Pclass_3
Age_x_Title_Miss
Age_x_Title_Mr
Age_x_Title_Mrs
Fare_x_Pclass_3
Key Findings from Model Evaluation
After training and evaluating Logistic Regression, SVM, Random Forest, Gradient Boosting, and K-Nearest Neighbors models:

Random Forest Classifier showed the highest AUC-ROC (0.91) and strong cross-validation accuracy (0.8118 +/- 0.0190).
Gradient Boosting Classifier also performed very well with an AUC-ROC of 0.89 and cross-validation accuracy of 0.8258 (+/- 0.0351).
Other models also performed reasonably well, with cross-validation accuracies above 0.80.
Random Forest and Gradient Boosting emerged as the most promising models, demonstrating a good balance between accuracy and class discrimination.

Instructions to Run
Clone the repository:

git clone <repository_url>
cd <repository_name>
Set up the environment: It is recommended to use a virtual environment.

python -m venv venv
source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
pip install -r requirements.txt
Run the analysis: The main analysis is conducted in the Jupyter Notebook. Open and run the notebook:

jupyter notebook notebooks/Titanic_Feature_Engineering.ipynb
File Structure
. # Root directory
├── data/
│   ├── train.csv
│   ├── train_cleaned.csv
│   ├── X_processed.csv
│   └── y_processed.csv
├── notebooks/
│   └── Titanic_Feature_Engineering.ipynb
├── scripts/
|   ├── data_cleaning.py
|   ├── feature_engineering.py
|   ├── feature_selection.py
├── README.md
└── requirements.txt
