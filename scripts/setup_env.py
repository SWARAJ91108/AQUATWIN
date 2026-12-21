"""Interactive helper to create a valid .env for AquaTwin MySQL without URL-encoding headaches."""

import getpass
import secrets
from pathlib import Path
from urllib.parse import quote_plus
from sqlalchemy.engine import make_url

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def main():
    print("=== AquaTwin MySQL .env Setup ===")
    user = input("MySQL username [root]: ").strip() or "root"
    password = getpass.getpass("MySQL password (hidden while typing): ")
    host = input("MySQL host [localhost]: ").strip() or "localhost"
    port = input("MySQL port [3306]: ").strip() or "3306"
    db_name = input("Database name [aquatwin]: ").strip() or "aquatwin"

    encoded_pw = quote_plus(password)
    db_url = f"mysql+pymysql://{user}:{encoded_pw}@{host}:{port}/{db_name}?charset=utf8mb4"

    # Verify SQLAlchemy can parse it before saving
    make_url(db_url)

    secret_key = secrets.token_hex(32)
    content = (
        f"SECRET_KEY={secret_key}\n"
        f"FLASK_DEBUG=true\n"
        f"DATABASE_URL={db_url}\n"
        f"MAX_UPLOAD_MB=10\n"
    )
    ENV_PATH.write_text(content, encoding="utf-8")
    print(f"\n[OK] Saved valid .env to: {ENV_PATH}")
    print("Now run: python test_db.py")


if __name__ == "__main__":
    main()
