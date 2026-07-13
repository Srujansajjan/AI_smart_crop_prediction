"""
Configuration module for the AI Smart Crop Recommendation System.
Contains all application settings and constants.
"""

import os


class Config:
    """Base configuration class for the Flask application."""

    # ── Flask Settings ────────────────────────────────────────────────
    SECRET_KEY = os.environ.get("SECRET_KEY", "ai-smart-crop-recommendation-secret-key-2024")
    DEBUG = False
    TESTING = False

    # ── Project Paths ─────────────────────────────────────────────────
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    MODEL_DIR = os.path.join(BASE_DIR, "models")
    DATASET_DIR = os.path.join(BASE_DIR, "dataset")

    # ── Model File Paths ──────────────────────────────────────────────
    MODEL_PATH = os.path.join(MODEL_DIR, "crop_recommendation_model.pkl")
    ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")

    # ── Template & Static Paths ───────────────────────────────────────
    TEMPLATE_DIR = os.path.join(BASE_DIR, "frontend", "templates")
    STATIC_DIR = os.path.join(BASE_DIR, "frontend", "static")

    # ── Feature Configuration ─────────────────────────────────────────
    FEATURE_NAMES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

    # ── Input Validation Ranges ───────────────────────────────────────
    INPUT_RANGES = {
        "N": {"min": 0, "max": 140, "label": "Nitrogen (N)", "unit": "kg/ha"},
        "P": {"min": 5, "max": 145, "label": "Phosphorus (P)", "unit": "kg/ha"},
        "K": {"min": 5, "max": 205, "label": "Potassium (K)", "unit": "kg/ha"},
        "temperature": {"min": 8, "max": 44, "label": "Temperature", "unit": "°C"},
        "humidity": {"min": 14, "max": 100, "label": "Humidity", "unit": "%"},
        "ph": {"min": 3.5, "max": 10, "label": "Soil pH", "unit": ""},
        "rainfall": {"min": 20, "max": 300, "label": "Rainfall", "unit": "mm"},
    }

    # ── Top N Crops to Return ─────────────────────────────────────────
    TOP_N_CROPS = 3

    # ── Application Info ──────────────────────────────────────────────
    APP_NAME = "AI Smart Crop Recommendation System"
    APP_VERSION = "1.0.0"
    APP_DESCRIPTION = (
        "An intelligent web application that predicts the most suitable crop "
        "based on soil nutrients (N, P, K), temperature, humidity, soil pH, "
        "and rainfall using a trained Random Forest Machine Learning model."
    )


class DevelopmentConfig(Config):
    """Development configuration."""

    DEBUG = True


class ProductionConfig(Config):
    """Production configuration."""

    DEBUG = False


# ── Configuration Map ─────────────────────────────────────────────────
config_map = {
    "development": DevelopmentConfig,
    "production": ProductionConfig,
    "default": DevelopmentConfig,
}
