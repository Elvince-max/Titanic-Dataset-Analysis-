import pandas as pd
import numpy as np
import re
from sklearn.preprocessing import StandardScaler

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Performs feature engineering, encoding, transformation, and scaling on the DataFrame.

    Args:
        df (pd.DataFrame): The DataFrame after initial cleaning (e.g., train_cleaned.csv).

    Returns:
        pd.DataFrame: The DataFrame with engineered, encoded, transformed, and scaled features.
    """
    processed_df = df.copy()

    # --- Feature Engineering ---
    processed_df['FamilySize'] = processed_df['SibSp'] + processed_df['Parch'] + 1

    processed_df['IsAlone'] = 0
    processed_df.loc[processed_df['FamilySize'] == 1, 'IsAlone'] = 1

    def get_title(name):
        title_search = re.search(r' ([A-Za-z]+)\.', name)
        if title_search:
            return title_search.group(1)
        return ""

    processed_df['Title'] = processed_df['Name'].apply(get_title)
    processed_df['Title'] = processed_df['Title'].replace(['Mlle', 'Ms'], 'Miss')
    processed_df['Title'] = processed_df['Title'].replace('Mme', 'Mrs')

    threshold = 10
    rare_titles = processed_df['Title'].value_counts()[processed_df['Title'].value_counts() < threshold].index.tolist()
    if rare_titles:
        processed_df['Title'] = processed_df['Title'].replace(rare_titles, 'Rare')

    def create_age_group(age):
        if age <= 12:
            return 'Child'
        elif age <= 18:
            return 'Teen'
        elif age <= 60:
            return 'Adult'
        else:
            return 'Senior'

    processed_df['AgeGroup'] = processed_df['Age'].apply(create_age_group)

    processed_df['FarePerPerson'] = processed_df['Fare'] / processed_df['FamilySize']

    # --- Categorical Encoding ---
    categorical_cols = ['Sex', 'Embarked', 'Title', 'AgeGroup', 'Pclass']
    processed_df_encoded = pd.get_dummies(processed_df, columns=categorical_cols, drop_first=True, dtype=int)

    # Drop original 'Name' and 'Ticket' columns as they are no longer needed
    processed_df_encoded = processed_df_encoded.drop(columns=['Name', 'Ticket'], errors='ignore')

    # --- Interaction Features ---
    title_encoded_cols = [col for col in processed_df_encoded.columns if col.startswith('Title_')]
    for title_col in title_encoded_cols:
        new_col_name = f"Age_x_{title_col}"
        processed_df_encoded[new_col_name] = processed_df_encoded['Age'] * processed_df_encoded[title_col]

    processed_df_encoded['Fare_x_Pclass_2'] = processed_df_encoded['Fare'] * processed_df_encoded['Pclass_2']
    processed_df_encoded['Fare_x_Pclass_3'] = processed_df_encoded['Fare'] * processed_df_encoded['Pclass_3']

    # --- Feature Transformations (Log1p for Skewed Features) ---
    numerical_cols_for_skewness = [
        'Age',
        'Fare',
        'SibSp',
        'Parch',
        'FamilySize',
        'FarePerPerson',
        'Fare_x_Pclass_2',
        'Fare_x_Pclass_3'
    ]
    age_title_interaction_cols = [col for col in processed_df_encoded.columns if col.startswith('Age_x_Title_')]
    numerical_cols_for_skewness.extend(age_title_interaction_cols)
    numerical_cols_for_skewness = [col for col in numerical_cols_for_skewness if col in processed_df_encoded.columns]

    skewness = processed_df_encoded[numerical_cols_for_skewness].skew().sort_values(ascending=False)
    skewness_threshold = 0.75
    skewed_features = skewness[abs(skewness) > skewness_threshold].index.tolist()

    for feature in skewed_features:
        processed_df_encoded[feature] = np.log1p(processed_df_encoded[feature])

    # --- Feature Scaling (StandardScaler) ---
    columns_to_scale = [col for col in numerical_cols_for_skewness if col not in ['PassengerId', 'Survived']]
    scaler = StandardScaler()
    processed_df_encoded[columns_to_scale] = scaler.fit_transform(processed_df_encoded[columns_to_scale])

    return processed_df_encoded

# Save the script to the 'scripts' folder
with open('scripts/feature_engineering.py', 'w') as f:
    f.write("""
import pandas as pd
import numpy as np
import re
from sklearn.preprocessing import StandardScaler

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    processed_df = df.copy()

    processed_df['FamilySize'] = processed_df['SibSp'] + processed_df['Parch'] + 1
    processed_df['IsAlone'] = 0
    processed_df.loc[processed_df['FamilySize'] == 1, 'IsAlone'] = 1

    def get_title(name):
        title_search = re.search(r' ([A-Za-z]+)\.', name)
        if title_search:
            return title_search.group(1)
        return ""
    processed_df['Title'] = processed_df['Name'].apply(get_title)
    processed_df['Title'] = processed_df['Title'].replace(['Mlle', 'Ms'], 'Miss')
    processed_df['Title'] = processed_df['Title'].replace('Mme', 'Mrs')

    threshold = 10
    rare_titles = processed_df['Title'].value_counts()[processed_df['Title'].value_counts() < threshold].index.tolist()
    if rare_titles:
        processed_df['Title'] = processed_df['Title'].replace(rare_titles, 'Rare')

    def create_age_group(age):
        if age <= 12:
            return 'Child'
        elif age <= 18:
            return 'Teen'
        elif age <= 60:
            return 'Adult'
        else:
            return 'Senior'
    processed_df['AgeGroup'] = processed_df['Age'].apply(create_age_group)

    processed_df['FarePerPerson'] = processed_df['Fare'] / processed_df['FamilySize']

    categorical_cols = ['Sex', 'Embarked', 'Title', 'AgeGroup', 'Pclass']
    processed_df_encoded = pd.get_dummies(processed_df, columns=categorical_cols, drop_first=True, dtype=int)

    processed_df_encoded = processed_df_encoded.drop(columns=['Name', 'Ticket'], errors='ignore')

    title_encoded_cols = [col for col in processed_df_encoded.columns if col.startswith('Title_')]
    for title_col in title_encoded_cols:
        new_col_name = f"Age_x_{title_col}"
        processed_df_encoded[new_col_name] = processed_df_encoded['Age'] * processed_df_encoded[title_col]

    processed_df_encoded['Fare_x_Pclass_2'] = processed_df_encoded['Fare'] * processed_df_encoded['Pclass_2']
    processed_df_encoded['Fare_x_Pclass_3'] = processed_df_encoded['Fare'] * processed_df_encoded['Pclass_3']

    numerical_cols_for_skewness = [
        'Age',
        'Fare',
        'SibSp',
        'Parch',
        'FamilySize',
        'FarePerPerson',
        'Fare_x_Pclass_2',
        'Fare_x_Pclass_3'
    ]
    age_title_interaction_cols = [col for col in processed_df_encoded.columns if col.startswith('Age_x_Title_')]
    numerical_cols_for_skewness.extend(age_title_interaction_cols)
    numerical_cols_for_skewness = [col for col in numerical_cols_for_skewness if col in processed_df_encoded.columns]

    skewness = processed_df_encoded[numerical_cols_for_skewness].skew().sort_values(ascending=False)
    skewness_threshold = 0.75
    skewed_features = skewness[abs(skewness) > skewness_threshold].index.tolist()

    for feature in skewed_features:
        processed_df_encoded[feature] = np.log1p(processed_df_encoded[feature])

    columns_to_scale = [col for col in numerical_cols_for_skewness if col not in ['PassengerId', 'Survived']]
    scaler = StandardScaler()
    processed_df_encoded[columns_to_scale] = scaler.fit_transform(processed_df_encoded[columns_to_scale])

    return processed_df_encoded
""")
print("Script 'scripts/feature_engineering.py' created successfully.")