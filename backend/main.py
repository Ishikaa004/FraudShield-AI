
from fastapi import FastAPI, HTTPException

from backend.schemas import TransactionRequest
from src.models.predict import predict_transaction


app = FastAPI(
    title="FraudShieldAI API",
    description="AI-powered credit card fraud detection API",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Welcome to FraudShieldAI API",
        "status": "Running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


@app.post("/api/v1/predict")
def predict_fraud(request: TransactionRequest):
    try:
        result = predict_transaction(request.transaction)
        return result

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
