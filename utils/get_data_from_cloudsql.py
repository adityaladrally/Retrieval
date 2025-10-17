from google.cloud.sql.connector import Connector
import os
import pandas as pd
import pyodbc
from configparser import ConfigParser
from typing import Optional, List, Tuple, Generator, Any

config_path = 'config/config.ini'

config = ConfigParser()
config.read(config_path)




def set_gcp_credentials_from_config() -> None:
    """Set GOOGLE_APPLICATION_CREDENTIALS from config if present."""
    try:
        credential_path = config['Database'].get('gcp_credential_path')
    except Exception:
        credential_path = None
    if credential_path:
        os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = credential_path


def get_connector() -> Connector:
    """Return a new Google Cloud SQL Connector instance."""
    return Connector()


def connect(connector: Connector,
            instance_connection_name: str,
            database_name: str,
            user: str,
            password: str,
            driver: str = 'pytds'):
    """Open and return a (connector, conn) tuple.

    The returned connector should be closed by the caller when finished.
    """
    conn = connector.connect(
        instance_connection_name,
        driver,
        user=user,
        password=password,
        db=database_name,
    )
    return conn


def execute_query(conn, query: str, params: Optional[tuple] = None) -> Tuple[List[tuple], List[str]]:
    """Execute the query and return (rows, column_names).

    This loads the whole resultset into memory. For large tables use
    `stream_query` instead.
    """
    cursor = conn.cursor()
    try:
        if params:
            cursor.execute(query, params)
        else:
            cursor.execute(query)
        rows = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        return rows, columns
    finally:
        try:
            cursor.close()
        except Exception:
            pass


def stream_query(conn, query: str, params: Optional[tuple] = None, chunk_size: int = 1000) -> Generator[Tuple[List[tuple], List[str]], None, None]:
    """Execute a query and yield chunks of rows (rows, columns).

    Useful for large resultsets to avoid loading everything into memory.
    """
    cursor = conn.cursor()
    try:
        if params:
            cursor.execute(query, params)
        else:
            cursor.execute(query)
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        while True:
            chunk = cursor.fetchmany(chunk_size)
            if not chunk:
                break
            yield chunk, columns
    finally:
        try:
            cursor.close()
        except Exception:
            pass


def rows_to_dataframe(rows: List[tuple], columns: List[str]) -> pd.DataFrame:
    """Convert fetched rows and column names to a pandas DataFrame."""
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns)


def close_resources(conn, connector: Connector) -> None:
    """Close the DB connection and connector (ignore errors)."""
    try:
        if conn:
            conn.close()
    except Exception:
        pass
    try:
        if connector:
            connector.close()
    except Exception:
        pass


def run_query_to_df(query: str,chunksize: int = 1000,
                    ) -> pd.DataFrame:
    """High-level helper: run a query and return a DataFrame using config values.

    Expects the following keys under [Database] in the ini file:
      - gcp_credential_path (optional)
      - cloudsql_instance
      - db_name
      - db_user
      - db_password
    """

    set_gcp_credentials_from_config()

    instance_connection_name = config['Database']['cloudsql_instance']
    database_name = config['Database']['db_name']
    user = config['Database']['db_user']
    password = config['Database']['db_password']

    connector = get_connector()
    conn = None
    try:
        conn = connect(connector, instance_connection_name, database_name, user, password)
        rows, columns = execute_query(conn, query,chunksize)
        df = rows_to_dataframe(rows, columns)
        return df
    finally:
        close_resources(conn, connector)


if __name__ == '__main__':
    # Example usage: fetch top 10 rows from MediaContactList
    example_query = "SELECT TOP 1000000 * FROM MediaContactList;"
    try:
        df = run_query_to_df(example_query)
        print(df.columns)
    except Exception as e:
        raise e

