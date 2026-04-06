"""
══════════════════════════════════════════════════════════════
 Cassandra Configuration — Connection Manager
 Provides cluster connection, session, and keyspace setup
 with retry logic for the Stock Market BDA pipeline.
══════════════════════════════════════════════════════════════
"""

import os
import time
from dotenv import load_dotenv
from cassandra.cluster import Cluster
from cassandra.policies import RetryPolicy, RoundRobinPolicy
from cassandra.query import SimpleStatement, ConsistencyLevel

# Load environment variables
load_dotenv()

# ── Constants ──
CASSANDRA_HOST = os.getenv("CASSANDRA_HOST", "localhost")
CASSANDRA_PORT = int(os.getenv("CASSANDRA_PORT", "9042"))
CASSANDRA_KEYSPACE = os.getenv("CASSANDRA_KEYSPACE", "stock_prediction")

MAX_RETRIES = 5
RETRY_DELAY_SECONDS = 10


def get_cassandra_session(keyspace: str = None):
    """
    Establish a connection to the Cassandra cluster with retry logic.

    Args:
        keyspace: Keyspace to connect to. Defaults to env CASSANDRA_KEYSPACE.

    Returns:
        tuple: (cluster, session) — caller is responsible for shutdown.
    """
    keyspace = keyspace or CASSANDRA_KEYSPACE

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            print(f"[→] Connecting to Cassandra at {CASSANDRA_HOST}:{CASSANDRA_PORT} "
                  f"(attempt {attempt}/{MAX_RETRIES})...")

            cluster = Cluster(
                contact_points=[CASSANDRA_HOST],
                port=CASSANDRA_PORT,
                load_balancing_policy=RoundRobinPolicy(),
                protocol_version=4,
                connect_timeout=30
            )

            # First connect without keyspace to ensure cluster is reachable
            session = cluster.connect()
            print(f"[✓] Connected to Cassandra cluster: {cluster.metadata.cluster_name}")

            # Create keyspace if it doesn't exist
            session.execute(f"""
                CREATE KEYSPACE IF NOT EXISTS {keyspace}
                WITH replication = {{
                    'class': 'SimpleStrategy',
                    'replication_factor': 1
                }}
            """)
            print(f"[✓] Keyspace '{keyspace}' is ready.")

            # Switch to the keyspace
            session.set_keyspace(keyspace)
            return cluster, session

        except Exception as e:
            print(f"[✗] Attempt {attempt} failed: {e}")
            if attempt < MAX_RETRIES:
                print(f"    Retrying in {RETRY_DELAY_SECONDS}s...")
                time.sleep(RETRY_DELAY_SECONDS)
            else:
                print("[✗] All connection attempts exhausted.")
                raise


def execute_query(session, query: str, parameters=None, timeout: float = 30.0):
    """
    Execute a CQL query with consistency level and timeout.

    Args:
        session:    Active Cassandra session.
        query:      CQL query string.
        parameters: Optional bind parameters.
        timeout:    Query timeout in seconds.

    Returns:
        ResultSet from the executed query.
    """
    try:
        statement = SimpleStatement(
            query,
            consistency_level=ConsistencyLevel.LOCAL_ONE
        )
        result = session.execute(statement, parameters, timeout=timeout)
        return result
    except Exception as e:
        print(f"[✗] Query execution failed: {e}")
        raise


def close_connection(cluster, session):
    """Gracefully shut down the Cassandra session and cluster."""
    try:
        if session:
            session.shutdown()
        if cluster:
            cluster.shutdown()
        print("[✓] Cassandra connection closed.")
    except Exception as e:
        print(f"[⚠] Error closing Cassandra connection: {e}")


if __name__ == "__main__":
    # Quick connectivity test
    cluster, session = get_cassandra_session()
    rows = execute_query(session, "SELECT release_version FROM system.local")
    for row in rows:
        print(f"    Cassandra version: {row.release_version}")
    close_connection(cluster, session)
