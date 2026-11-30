"""Root entrypoint for the PhytoSync Flask web application."""

from webapp.app import app, db

__all__ = ["app", "db"]

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5144)
