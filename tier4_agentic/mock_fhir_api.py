"""Compatibility import for the FastAPI Mock Smart-on-FHIR R4 server."""

from tier4_orchestration.fhir_fastapi_server import app, start_server

__all__ = ["app", "start_server"]


if __name__ == "__main__":
    start_server(host="127.0.0.1", port=8001)
