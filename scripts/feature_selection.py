import pandas as pd

def select_final_features(engineered_df: pd.DataFrame):
    """
    Selects the final set of features for model training and separates the target variable.

    Args:
        engineered_df (pd.DataFrame): The DataFrame after feature engineering,
                                      transformation, and scaling.

    Returns:
        tuple: A tuple containing:
            - pd.DataFrame: X_processed (features with final selection).
            - pd.Series: y_processed (target variable).
    """
    # Based on the feature selection justification in the notebook
    final_selected_features = [
        'Age',
        'Fare',
        'FamilySize',
        'FarePerPerson',
        'Sex_male',
        'Pclass_3',
        'Age_x_Title_Miss',
        'Age_x_Title_Mr',
        'Age_x_Title_Mrs',
        'Fare_x_Pclass_3'
    ]

    # Ensure all selected features exist in the DataFrame
    missing_features = [f for f in final_selected_features if f not in engineered_df.columns]
    if missing_features:
        raise ValueError(f"Missing required features in the DataFrame: {missing_features}")

    # Prepare Target Variable
    y_processed = engineered_df['Survived'].copy()

    # Create X_processed with the final selected features
    X_processed = engineered_df[final_selected_features].copy()

    return X_processed, y_processed

# Save the script to the 'scripts' folder
with open('scripts/feature_selection.py', 'w') as f:
    f.write("""
import pandas as pd

def select_final_features(engineered_df: pd.DataFrame):
    final_selected_features = [
        'Age',
        'Fare',
        'FamilySize',
        'FarePerPerson',
        'Sex_male',
        'Pclass_3',
        'Age_x_Title_Miss',
        'Age_x_Title_Mr',
        'Age_x_Title_Mrs',
        'Fare_x_Pclass_3'
    ]

    missing_features = [f for f in final_selected_features if f not in engineered_df.columns]
    if missing_features:
        raise ValueError(f"Missing required features in the DataFrame: {missing_features}")

    y_processed = engineered_df['Survived'].copy()
    X_processed = engineered_df[final_selected_features].copy()

    return X_processed, y_processed
""")
print("Script 'scripts/feature_selection.py' created successfully.")