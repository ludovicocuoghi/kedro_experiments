import pandas as pd

def preprocess_churn_data(df: pd.DataFrame) -> pd.DataFrame:

    df = df.drop(["RowNumber","CustomerId","Surname"],axis=1)

    for col in df.columns:
        if df[col].dtypes == "object":
            df[col] = df[col].astype("category")
    return df

def model_input_table(df: pd.DataFrame) -> pd.DataFrame:
    return df
