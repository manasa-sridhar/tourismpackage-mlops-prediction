from huggingface_hub import hf_hub_download
import joblib

model_path = hf_hub_download(
    repo_id="Manasa53/visit-with-us-rf-wellness",
    filename="rf_wellness_model.pkl"
)

model = joblib.load(model_path)
