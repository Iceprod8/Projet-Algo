"""Point d'entrée du serveur de développement : python run.py"""

from app import create_app
from app.config import API_HOST, API_PORT

app = create_app()

if __name__ == "__main__":
    app.run(host=API_HOST, port=API_PORT)
