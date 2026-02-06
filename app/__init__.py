# app/__init__.py
"""OULAD Recommender System application."""

from fastapi import FastAPI
from .data_loader import validate_required_files, load_all
from .routes import register_routes


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(title="OULAD Recommender Demo")

    # Register startup hook
    @app.on_event("startup")
    def startup():
        """Initialize data and models on application startup."""
        validate_required_files()
        load_all()

    # Register routes
    register_routes(app)

    return app


# Create the app instance
app = create_app()
