import os
import joblib
import mlflow
from mlflow.tracking import MlflowClient


ENV = os.getenv("ENV")
MLFLOW_REGISTRY_NAME = os.getenv("MLFLOW_REGISTRY_NAME")
MLFLOW_SERVER = os.getenv("MLFLOW_SERVER")
MLFLOW_RUN_ID = os.getenv("MLFLOW_RUN_ID")

mlflow.set_tracking_uri(MLFLOW_SERVER)


class Model:
    def __init__(self):
        self.model = None
        self.transform_pipeline = None
        self.load_model()

    def load_model(self):
        client = MlflowClient()
        alias = ENV

        try:
            
            model_version = client.get_model_version_by_alias(
                MLFLOW_REGISTRY_NAME, alias
            )

            run_id = model_version.run_id

            print("VERSION UTILISÉE :", model_version.version)
            print("RUN ID :", run_id)

            # Pipeline
            pipeline_path = mlflow.artifacts.download_artifacts(
                artifact_uri=f"runs:/{run_id}/transform_pipeline.pkl"
            )

            # Modèle
            self.model = mlflow.sklearn.load_model(
                f"models:/{MLFLOW_REGISTRY_NAME}@{alias}"
            )

        except Exception as e:
            
            print(" Registry indisponible → fallback RUN_ID")
            print(e)

            if not MLFLOW_RUN_ID:
                raise RuntimeError(" Aucun MLFLOW_RUN_ID défini")

            run_id = MLFLOW_RUN_ID
            print("RUN ID fallback :", run_id)

            # Pipeline
            pipeline_path = mlflow.artifacts.download_artifacts(
                artifact_uri=f"runs:/{run_id}/transform_pipeline.pkl"
            )

            # Modèle
            self.model = mlflow.sklearn.load_model(
                f"runs:/{run_id}/model"
            )

        print("PIPELINE PATH :", pipeline_path)

        if not os.path.exists(pipeline_path):
            raise RuntimeError("transform_pipeline.pkl introuvable")

        self.transform_pipeline = joblib.load(pipeline_path)

    def predict(self, X):
        if self.model is None:
            raise RuntimeError(" Modèle non chargé")

        
        if self.transform_pipeline:
            for name, encoder in self.transform_pipeline.items():
                if name in X.columns:
                    X[name] = X[name].fillna("unknown")
                    X[name] = encoder.transform(X[name])

        
        for col in ["user_id", "user_session", "purchased"]:
            if col in X.columns:
                X = X.drop(col, axis=1)

        return self.model.predict(X)