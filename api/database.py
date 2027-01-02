"""Save each prediction in PostgreSQL."""
import os

import psycopg
from dotenv import load_dotenv
from psycopg.types.json import Jsonb

load_dotenv()  # read the .env file if there is one

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS predictions (
    id SERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ DEFAULT now(),
    player TEXT,
    inputs JSONB NOT NULL,
    readiness_tomorrow REAL NOT NULL
)
"""

# %s are safe placeholders: values are never pasted into the SQL text
INSERT = """
INSERT INTO predictions (player, inputs, readiness_tomorrow)
VALUES (%s, %s, %s)
"""


def save_prediction(player, inputs, prediction):
    """Return True if saved, False if the database cannot be used."""
    if not os.getenv("POSTGRES_HOST"):
        return False  # no database was set up

    try:
        with psycopg.connect(
            host=os.getenv("POSTGRES_HOST"),
            port=os.getenv("POSTGRES_PORT", "5432"),
            dbname=os.getenv("POSTGRES_DB"),
            user=os.getenv("POSTGRES_USER"),
            password=os.getenv("POSTGRES_PASSWORD"),
            connect_timeout=3,
        ) as connection:
            connection.execute(CREATE_TABLE)
            connection.execute(INSERT, (player, Jsonb(inputs), prediction))
        return True
    except psycopg.Error as error:
        print("Prediction not saved:", type(error).__name__)
        return False
