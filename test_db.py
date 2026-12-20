"""Quick helper to verify MySQL connectivity and initialize AquaTwin tables."""

from sqlalchemy import inspect, text
from app import app
from models import db


def main():
    uri = app.config["SQLALCHEMY_DATABASE_URI"]
    # Mask password before printing
    if "@" in uri and "://" in uri:
        scheme, rest = uri.split("://", 1)
        creds, host_part = rest.rsplit("@", 1)
        user_only = creds.split(":", 1)[0]
        safe_uri = f"{scheme}://{user_only}:****@{host_part}"
    else:
        safe_uri = uri

    print(f"Testing connection to: {safe_uri}")

    with app.app_context():
        try:
            db.session.execute(text("SELECT 1"))
            print("[OK] Connected to MySQL successfully!")

            db.create_all()
            inspector = inspect(db.engine)
            tables = sorted(inspector.get_table_names())
            print(f"[OK] Tables ready ({len(tables)}): {', '.join(tables)}")

            user_cols = [col["name"] for col in inspector.get_columns("users")]
            print(f"[OK] users columns: {', '.join(user_cols)}")

            required = {"user_id", "name", "email", "phone", "organization_name", "password_hash", "role"}
            missing = sorted(required - set(user_cols))
            if missing:
                print(
                    "[WARN] Existing 'users' table is missing columns: "
                    f"{', '.join(missing)}. Run schema.sql or ALTER TABLE to add them."
                )
            else:
                print("[OK] Registration & login schema is fully ready!")
        except Exception as exc:
            print(f"[ERROR] Could not connect to MySQL:\n  {exc}")
            print("\nChecklist:")
            print("  1. Make sure MySQL Server is running.")
            print("  2. Create database: CREATE DATABASE IF NOT EXISTS aquatwin;")
            print("  3. Copy .env.example to .env and set your real DATABASE_URL password.")


if __name__ == "__main__":
    main()
