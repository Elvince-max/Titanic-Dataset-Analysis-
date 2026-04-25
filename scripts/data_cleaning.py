import pandas as pd
import numpy as np

def clean_titanic_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Performs data cleaning steps on the Titanic dataset.

    Args:
        df (pd.DataFrame): The raw Titanic DataFrame.

    Returns:
        pd.DataFrame: The cleaned DataFrame.
    """

    # Make a copy to avoid modifying the original DataFrame
    cleaned_df = df.copy()

    # 1. Missing Value Handling
    # Age: Impute with median
    cleaned_df['Age'] = cleaned_df['Age'].fillna(cleaned_df['Age'].median())

    # Embarked: Impute with mode
    cleaned_df['Embarked'] = cleaned_df['Embarked'].fillna(cleaned_df['Embarked'].mode()[0])


    # Cabin: Drop due to high percentage of missing values
    cleaned_df = cleaned_df.drop('Cabin', axis=1, errors='ignore')

    # 2. Outlier Handling (Capping for Age and Fare)
    # Age capping
    age_lower_bound_cap = cleaned_df['Age'].quantile(0.05)
    age_upper_bound_cap = cleaned_df['Age'].quantile(0.95)
    cleaned_df['Age'] = np.where(cleaned_df['Age'] < age_lower_bound_cap, age_lower_bound_cap, cleaned_df['Age'])
    cleaned_df['Age'] = np.where(cleaned_df['Age'] > age_upper_bound_cap, age_upper_bound_cap, cleaned_df['Age'])

    # Fare capping
    fare_lower_bound_cap = cleaned_df['Fare'].quantile(0.05)
    fare_upper_bound_cap = cleaned_df['Fare'].quantile(0.95)
    cleaned_df['Fare'] = np.where(cleaned_df['Fare'] < fare_lower_bound_cap, fare_lower_bound_cap, cleaned_df['Fare'])
    cleaned_df['Fare'] = np.where(cleaned_df['Fare'] > fare_upper_bound_cap, fare_upper_bound_cap, cleaned_df['Fare'])

    # 3. Data Consistency (Remove Duplicates)
    initial_shape = cleaned_df.shape
    cleaned_df.drop_duplicates(inplace=True)
    if initial_shape[0] > cleaned_df.shape[0]:
        print(f"Removed {initial_shape[0] - cleaned_df.shape[0]} duplicate rows.")
    else:
        print("No duplicate rows found.")

    return cleaned_df

# Save the script to the 'scripts' folder
with open('scripts/data_cleaning.py', 'w') as f:
    f.write("""
import pandas as pd
import numpy as np

def clean_titanic_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Performs data cleaning steps on the Titanic dataset.

    Args:
        df (pd.DataFrame): The raw Titanic DataFrame.

    Returns:
        pd.DataFrame: The cleaned DataFrame.
    """
    cleaned_df = df.copy()
    cleaned_df['Age'] = cleaned_df['Age'].fillna(cleaned_df['Age'].median())
    cleaned_df['Embarked'] = cleaned_df['Embarked'].fillna(cleaned_df['Embarked'].mode()[0])
    cleaned_df['Fare'] = cleaned_df['Fare'].fillna(cleaned_df['Fare'].mean())
    cleaned_df = cleaned_df.drop('Cabin', axis=1, errors='ignore')

    age_lower_bound_cap = cleaned_df['Age'].quantile(0.05)
    age_upper_bound_cap = cleaned_df['Age'].quantile(0.95)
    cleaned_df['Age'] = np.where(cleaned_df['Age'] < age_lower_bound_cap, age_lower_bound_cap, cleaned_df['Age'])
    cleaned_df['Age'] = np.where(cleaned_df['Age'] > age_upper_bound_cap, age_upper_bound_cap, cleaned_df['Age'])

    fare_lower_bound_cap = cleaned_df['Fare'].quantile(0.05)
    fare_upper_bound_cap = cleaned_df['Fare'].quantile(0.95)
    cleaned_df['Fare'] = np.where(cleaned_df['Fare'] < fare_lower_bound_cap, fare_lower_bound_cap, cleaned_df['Fare'])
    cleaned_df['Fare'] = np.where(cleaned_df['Fare'] > fare_upper_bound_cap, fare_upper_bound_cap, cleaned_df['Fare'])

    cleaned_df.drop_duplicates(inplace=True)
    return cleaned_df
""")
print("Script 'scripts/data_cleaning.py' created successfully.")