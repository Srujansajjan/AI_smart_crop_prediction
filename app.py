"""
AI Smart Crop Recommendation System – Flask Application
========================================================
Main entry point. Initializes the Flask app, registers routes,
and handles prediction requests.
"""

import os
import sys

# Ensure the backend package can import its own modules
sys.path.insert(0, os.path.dirname(__file__))

from flask import Flask, render_template, request, redirect, url_for, jsonify
from config import Config
from predictor import CropPredictor


# ── Application Factory ──────────────────────────────────────────────
def create_app():
    """Create and configure the Flask application."""
    app = Flask(
        __name__,
        template_folder=Config.TEMPLATE_DIR,
        static_folder=Config.STATIC_DIR,
    )
    app.config.from_object(Config)

    # Instantiate the predictor (loads model + encoder once on startup)
    predictor = CropPredictor()

    # ── Routes ────────────────────────────────────────────────────────

    @app.route("/")
    def home():
        """Render the Home / Landing page."""
        return render_template("index.html", config=Config)

    @app.route("/predict", methods=["GET"])
    def predict_page():
        """Render the Prediction input form."""
        return render_template(
            "predict.html",
            config=Config,
            input_ranges=Config.INPUT_RANGES,
        )

    @app.route("/predict", methods=["POST"])
    def predict():
        """
        Handle the prediction form submission.
        Validates input, runs the model, and redirects to the result page.
        """
        # Gather input from form
        input_data = {}
        for feature in Config.FEATURE_NAMES:
            input_data[feature] = request.form.get(feature, "").strip()

        # Validate
        is_valid, errors = predictor.validate_input(input_data)
        if not is_valid:
            return render_template(
                "predict.html",
                config=Config,
                input_ranges=Config.INPUT_RANGES,
                errors=errors,
                input_data=input_data,
            )

        # Run prediction
        try:
            result = predictor.predict(input_data)
        except Exception as e:
            return render_template(
                "error.html",
                config=Config,
                error_message=f"Prediction failed: {str(e)}",
            )

        return render_template("result.html", config=Config, result=result)

    @app.route("/api/predict", methods=["POST"])
    def api_predict():
        """
        REST API endpoint for prediction.
        Accepts JSON input and returns JSON output.
        """
        data = request.get_json(silent=True)
        if not data:
            return jsonify({"success": False, "errors": ["Invalid JSON payload."]}), 400

        is_valid, errors = predictor.validate_input(data)
        if not is_valid:
            return jsonify({"success": False, "errors": errors}), 422

        try:
            result = predictor.predict(data)
            return jsonify({"success": True, "data": result})
        except Exception as e:
            return jsonify({"success": False, "errors": [str(e)]}), 500

    @app.route("/about")
    def about():
        """Render the About page."""
        crops = predictor.get_all_crops()
        return render_template("about.html", config=Config, crops=crops)

    # ── Error Handlers ────────────────────────────────────────────────
    @app.errorhandler(404)
    def page_not_found(e):
        return render_template(
            "error.html",
            config=Config,
            error_message="The page you are looking for does not exist.",
            error_code=404,
        ), 404

    @app.errorhandler(500)
    def internal_error(e):
        return render_template(
            "error.html",
            config=Config,
            error_message="An internal server error occurred. Please try again later.",
            error_code=500,
        ), 500

    return app


# ── Entry Point ───────────────────────────────────────────────────────
if __name__ == "__main__":
    app = create_app()
    app.run(host="0.0.0.0", port=5000, debug=True)
