from __future__ import annotations
import json, logging, time
from pathlib import Path
import numpy as np
from scipy import sparse
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT = PROJECT_ROOT/"outputs"/"encoding"/"processed"
TRAIN = INPUT/"X_train_encoded.npz"
TARGET = INPUT/"y_train.npy"

OUT = PROJECT_ROOT/"outputs"/"baseline"
MODELS=OUT/"artifacts"; REPORTS=OUT/"reports"; LOGS=PROJECT_ROOT/"logs"
for d in (MODELS,REPORTS,LOGS): d.mkdir(parents=True,exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOGS/"09_baseline_model.log",encoding="utf-8"),
        logging.StreamHandler()
    ]
)

def main():
    t=time.time()
    X=sparse.load_npz(TRAIN)
    y=np.load(TARGET)

    model=DummyRegressor(strategy="mean")
    model.fit(X,y)
    pred=model.predict(X)

    rmse=float(np.sqrt(mean_squared_error(y,pred)))
    mae=float(mean_absolute_error(y,pred))
    r2=float(r2_score(y,pred))

    import pickle
    with open(MODELS/"dummy_regressor.pkl","wb") as f:
        pickle.dump(model,f)

    report={
        "model":"DummyRegressor(mean)",
        "train_rows":int(X.shape[0]),
        "features":int(X.shape[1]),
        "RMSE":rmse,
        "MAE":mae,
        "R2":r2
    }

    with open(REPORTS/"baseline_metrics.json","w") as f:
        json.dump(report,f,indent=4)

    logging.info("Baseline completed")
    logging.info("RMSE %.4f",rmse)
    logging.info("MAE %.4f",mae)
    logging.info("R2 %.4f",r2)
    logging.info("Time %.2fs",time.time()-t)

if __name__=="__main__":
    main()