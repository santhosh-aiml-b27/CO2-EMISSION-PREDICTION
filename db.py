
import mysql.connector

import os
import mysql.connector
from dotenv import load_dotenv

load_dotenv()

def get_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password=os.getenv("MYSQL_PASSWORD"),
        database="vehicle_co2_db"
    )

def test_connection():
    try:
        connection = get_connection()

        if connection.is_connected():
            print("MySQL Connected Successfully!")

        connection.close()

    except mysql.connector.Error as error:
        print("Database Connection Failed:", error)


if __name__ == "__main__":
    test_connection()
