import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from config import *





def preprocess_data(df):
    

    df = df.drop(columns=DROP_COLUMNS) # DROP_COLUMNS FORM conifg.py

    df = pd.get_dummies(df, columns=["Geography", "Gender"], drop_first=True) # one-hot encoding using pandas

    X = df.drop(TARGET, axis=1)
    y = df[TARGET]


    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )


    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, scaler
