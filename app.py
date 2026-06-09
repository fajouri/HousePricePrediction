from contextlib import asynccontextmanager
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Global variable to hold the model
model = None

# Define a lifespan context manager
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model during startup
    global model
    try:
        model = joblib.load('house_price_model.pkl')
    except FileNotFoundError:
        raise RuntimeError("Model file 'house_price_model.pkl' not found. Please ensure the model is available.")
    yield
    # Unload the model during shutdown (optional)
    model = None

# Initialize app with the lifespan context manager
app = FastAPI(title="🏠 House Price Prediction API", lifespan=lifespan)


# Define input data model
class HouseFeatures(BaseModel):
    Square_Footage: float = Field(..., gt=0, description="The square footage of the house must be greater than 0")

# Define root endpoint
@app.get("/")
def home():
    return {"message": "Welcome to the House Price Prediction API"}

# Prediction endpoint
@app.post("/predict")
def predict_price(data: HouseFeatures):
    # Convert input data to DataFrame
    df = pd.DataFrame([data.model_dump()])
    
    try:
        # Make prediction
        prediction = model.predict(df)[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred during prediction: {e}")
    
    return {
        "predicted_price": round(prediction, 2),
        "input": data.model_dump()
    }

# Prediction endpoint with GET method
@app.get("/predict_get")
def predict_price_get(Square_Footage: float):
    # Convert input data to DataFrame
    df = pd.DataFrame([{"Square_Footage": Square_Footage}])
    
    try:
        # Make prediction
        prediction = model.predict(df)[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred during prediction: {e}")
    
    return {
        "predicted_price": round(prediction, 2),
        "input": {"Square_Footage": Square_Footage}
    }
