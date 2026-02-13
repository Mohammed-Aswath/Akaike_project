import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) # getting absolute path

DATA_PATH = os.path.join(BASE_DIR, "data", "Churn_Modelling.csv") # using this path so that we don't get any 

TARGET = "Exited"

DROP_COLUMNS = ["RowNumber","CustomerId","Surname"]

TEST_SIZE = 0.2
RANDOM_STATE = 42
