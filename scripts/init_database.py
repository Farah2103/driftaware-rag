"""Initialize SQLite using the project configuration."""
from src.config import get_settings
from src.storage.database import create_database

if __name__ == "__main__":
    db = create_database(get_settings().database_url)
    print("SQLite initialized:", db.path)
