from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, StrictFloat, StrictInt

from predict import predict

app = FastAPI(
    title="Wine Cultivar Classification API",
    description="Predict wine cultivars using 13 chemical measurements.",
    version="1.0.0",
)


class WineInput(BaseModel):
    measurements: list[StrictFloat | StrictInt] = Field(
        min_length=13,
        max_length=13,
    )


class WineOutput(BaseModel):
    cultivar_id: int
    probabilities: dict[str, float]


@app.get("/")
def home():
    return {
        "message": "Wine Cultivar Classification API",
        "status": "running",
    }


@app.post("/predict", response_model=WineOutput)
def predict_wine(data: WineInput):
    try:
        return predict(data.measurements)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error