"""Vercel Python serverless entrypoint exporting the FastAPI ASGI app."""

from api.main import app

__all__ = ["app"]

