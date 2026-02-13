import mlflow
import mlflow.sklearn


def setup_mlflow():

    mlflow.set_experiment("Customer_Churn_Prediction")


def log_model(model, model_name, metrics):

    with mlflow.start_run(run_name=model_name):


        for key, value in metrics.items():
            mlflow.log_metric(key, value)

        mlflow.sklearn.log_model(model, model_name)
