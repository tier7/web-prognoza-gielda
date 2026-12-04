from flask import Flask
from services.data.db import create_tables
from services.web.routes import register_routes


def create_app():
    app = Flask(__name__)
    register_routes(app)
    return app

app = create_app()

if __name__ == "__main__":
    create_tables()
    app.run(debug=True, host="0.0.0.0", port=5001)
