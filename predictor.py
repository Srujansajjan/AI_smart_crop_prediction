"""
Predictor module for the AI Smart Crop Recommendation System.
Handles loading the trained ML model and label encoder,
making predictions, and returning results with confidence scores.
"""

import pickle
import numpy as np
import pandas as pd
from config import Config


class CropPredictor:
    """
    Loads the pre-trained RandomForest model and LabelEncoder,
    then predicts the best crop(s) for given soil/climate inputs.
    """

    def __init__(self):
        """Initialize the predictor by loading model and encoder from disk."""
        self.model = None
        self.encoder = None
        self.feature_names = Config.FEATURE_NAMES
        self._load_model()
        self._load_encoder()

    def _load_model(self):
        """Load the trained RandomForestClassifier from a pickle file."""
        try:
            with open(Config.MODEL_PATH, "rb") as f:
                self.model = pickle.load(f)
            print(f"Model loaded successfully from {Config.MODEL_PATH}")
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Model file not found at {Config.MODEL_PATH}. "
                "Please ensure the trained model exists in the models/ directory."
            )
        except Exception as e:
            raise RuntimeError(f"Error loading model: {str(e)}")

    def _load_encoder(self):
        """Load the fitted LabelEncoder from a pickle file."""
        try:
            with open(Config.ENCODER_PATH, "rb") as f:
                self.encoder = pickle.load(f)
            print(f"Label Encoder loaded successfully from {Config.ENCODER_PATH}")
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Label Encoder file not found at {Config.ENCODER_PATH}. "
                "Please ensure the label encoder exists in the models/ directory."
            )
        except Exception as e:
            raise RuntimeError(f"Error loading label encoder: {str(e)}")

    def predict(self, input_data: dict) -> dict:
        """
        Predict the recommended crop based on soil and climate parameters.

        Parameters
        ----------
        input_data : dict
            Dictionary with keys: N, P, K, temperature, humidity, ph, rainfall.

        Returns
        -------
        dict
            {
                "recommended_crop": str,
                "confidence": float (0-100),
                "top_crops": [{"crop": str, "probability": float}, ...],
                "input_summary": dict
            }
        """
        # Build a DataFrame with the correct column order
        sample = pd.DataFrame({
            feature: [float(input_data[feature])]
            for feature in self.feature_names
        })

        # Get prediction and probabilities
        prediction = self.model.predict(sample)
        probabilities = self.model.predict_proba(sample)[0]

        # Decode the predicted label
        recommended_crop = self.encoder.inverse_transform(prediction)[0]

        # Confidence score for the top prediction
        confidence = float(np.max(probabilities) * 100)

        # Get top N crop recommendations
        top_n = Config.TOP_N_CROPS
        top_indices = np.argsort(probabilities)[::-1][:top_n]
        all_classes = self.encoder.inverse_transform(range(len(probabilities)))

        top_crops = []
        for idx in top_indices:
            crop_name = all_classes[idx]
            crop_prob = float(probabilities[idx] * 100)
            top_crops.append({
                "crop": crop_name.capitalize(),
                "probability": round(crop_prob, 2),
            })

        # Build the input summary for display
        input_summary = {}
        for feature in self.feature_names:
            meta = Config.INPUT_RANGES.get(feature, {})
            label = meta.get("label", feature)
            unit = meta.get("unit", "")
            value = input_data[feature]
            input_summary[label] = f"{value} {unit}".strip()

        return {
            "recommended_crop": recommended_crop.capitalize(),
            "confidence": round(confidence, 2),
            "top_crops": top_crops,
            "input_summary": input_summary,
        }

    def get_all_crops(self) -> list:
        """Return a sorted list of all crop names the model can predict."""
        return sorted([c.capitalize() for c in self.encoder.classes_])

    def validate_input(self, input_data: dict) -> tuple:
        """
        Validate that all required features are present and within range.

        Returns
        -------
        tuple : (is_valid: bool, errors: list[str])
        """
        errors = []

        for feature in self.feature_names:
            # Check presence
            if feature not in input_data or input_data[feature] == "":
                meta = Config.INPUT_RANGES.get(feature, {})
                label = meta.get("label", feature)
                errors.append(f"{label} is required.")
                continue

            # Check numeric
            try:
                value = float(input_data[feature])
            except (ValueError, TypeError):
                meta = Config.INPUT_RANGES.get(feature, {})
                label = meta.get("label", feature)
                errors.append(f"{label} must be a valid number.")
                continue

            # Check range
            meta = Config.INPUT_RANGES.get(feature, {})
            if meta:
                min_val = meta.get("min", float("-inf"))
                max_val = meta.get("max", float("inf"))
                label = meta.get("label", feature)
                if value < min_val or value > max_val:
                    errors.append(
                        f"{label} must be between {min_val} and {max_val}."
                    )

        return (len(errors) == 0, errors)
