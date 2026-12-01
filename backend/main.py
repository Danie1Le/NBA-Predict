#!/usr/bin/env python3
"""
Clean, modular FastAPI backend for NBA Game Predictor
"""

import os
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Import our modular components
from dataLoader import LIVE_DIR, DataLoader
from frozenModel import PICKING_MODEL_PATH
from predictionService import PredictionService
from routes import create_routes


def create_app(picking_model_path=PICKING_MODEL_PATH, live_dir=LIVE_DIR, clock=None) -> FastAPI:
    """
    Create and configure the FastAPI application.

    picking_model_path is the committed, frozen logistic regression the API
    serves; it is loaded at startup, never trained. live_dir holds the
    committed team games the daily run keeps; team stats and predictions use
    this season's form (the season of clock(), default now), or 2024-25's
    while live/ has none.
    """
    
    # Initialize FastAPI app
    app = FastAPI(
        title="NBA Game Predictor API",
        description="Predict NBA game outcomes using machine learning",
        version="1.0.0"
    )
    
    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # In production, specify actual origins
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Initialize services
    data_loader = DataLoader(picking_model_path, live_dir, clock)
    prediction_service = PredictionService(data_loader)
    
    # Create and include routes
    router = create_routes(data_loader, prediction_service)
    app.include_router(router)
    
    # Startup event
    @app.on_event("startup")
    async def startup_event():
        """Load data and models on startup"""
        success = await data_loader.load_all_data()
        if not success:
            print("⚠️ Some data failed to load, but server will continue")
    
    return app


# Create the app instance
app = create_app()


if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    
    print(f"Starting NBA Game Predictor API on port {port}")
    print(f"Current working directory: {os.getcwd()}")
    print(f"Script location: {__file__}")
    
    # Run the app - disable reload in production
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=port,
        reload=False,  # Disable reload in production
        log_level="info"
    )
