"""Model information endpoint."""
from fastapi import APIRouter, HTTPException, Request

from backend.schemas.ecg import ModelInfo
from src.clinical.interpretation import CONTENT_VERSION
from src.clinical.urgency_rules import REVIEW_STATUS, RULES_VERSION, SYMPTOMS
from src.data.label_mapping import SUPERCLASSES

router = APIRouter(prefix="/api/models", tags=["models"])
INTENDED_USE = ("Research prototype for supervised evaluation only. Flags potential ECG patterns in five broad categories "
                "from ECG images. Not a medical device; not for diagnosis or for ruling out disease.")


@router.get("/info", response_model=ModelInfo)
def info(request: Request):
    m = request.app.state.model
    if m is None:
        raise HTTPException(503, "model not available")
    return ModelInfo(model_bundle=request.app.state.cfg["model"]["deployed"], model=m.u["model"], members=m.u["members"],
                     calibration=m.u["calibration_method"], categories=SUPERCLASSES,
                     thresholds=dict(zip(SUPERCLASSES, map(float, m.u["thresholds"]))),
                     symptoms={k: v[0] for k, v in SYMPTOMS.items()}, interpretation_version=CONTENT_VERSION,
                     urgency_rules_version=RULES_VERSION, review_status=REVIEW_STATUS, intended_use=INTENDED_USE)
