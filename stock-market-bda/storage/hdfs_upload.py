"""
══════════════════════════════════════════════════════════════
 HDFS Upload — Bronze Layer Data Uploader
 Uploads local CSV data to HDFS Bronze layer using the
 hdfs Python client with connection retry logic.
══════════════════════════════════════════════════════════════
"""

import os
import sys
import time
from dotenv import load_dotenv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

load_dotenv()

# ══════════════════════ Configuration ══════════════════════

HDFS_URL = os.getenv("HDFS_URL", "http://localhost:9870")
BRONZE_LAYER_LOCAL = os.getenv("BRONZE_LAYER_LOCAL", "./data/bronze")
BRONZE_LAYER_HDFS = os.getenv("BRONZE_LAYER_HDFS", "/user/stock/bronze")
HDFS_USER = "root"

MAX_RETRIES = 5
RETRY_DELAY = 10


def get_hdfs_client():
    """
    Create an HDFS client with connection retry logic.

    Returns:
        InsecureClient instance connected to the HDFS NameNode.
    """
    from hdfs import InsecureClient

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            client = InsecureClient(HDFS_URL, user=HDFS_USER)
            # Test connection by listing root
            client.list("/")
            print(f"[✓] Connected to HDFS at {HDFS_URL} (attempt {attempt})")
            return client
        except Exception as e:
            print(f"[✗] HDFS connection failed (attempt {attempt}/{MAX_RETRIES}): {e}")
            if attempt < MAX_RETRIES:
                print(f"    Retrying in {RETRY_DELAY}s...")
                time.sleep(RETRY_DELAY)
            else:
                raise ConnectionError(f"Could not connect to HDFS at {HDFS_URL}")


def create_hdfs_directories(client, base_path: str):
    """
    Create required HDFS directory structure.

    Args:
        client:    HDFS client instance.
        base_path: Base path on HDFS for bronze layer.
    """
    directories = [
        base_path,
        "/user/stock/silver",
        "/user/stock/gold",
        "/user/hive/warehouse/stock_db",
    ]

    for dir_path in directories:
        try:
            client.makedirs(dir_path)
            print(f"    → Created HDFS dir: {dir_path}")
        except Exception as e:
            print(f"    [⚠] Directory may exist: {dir_path} ({e})")


def upload_file(client, local_path: str, hdfs_path: str) -> bool:
    """
    Upload a single file to HDFS with retry logic.

    Args:
        client:     HDFS client.
        local_path: Path to local file.
        hdfs_path:  Target path on HDFS.

    Returns:
        True if upload succeeded, False otherwise.
    """
    for attempt in range(1, 4):  # 3 attempts per file
        try:
            # Ensure parent directory exists
            hdfs_dir = "/".join(hdfs_path.split("/")[:-1])
            client.makedirs(hdfs_dir)

            # Upload file (overwrite if exists)
            client.upload(hdfs_path, local_path, overwrite=True)
            return True
        except Exception as e:
            print(f"    [✗] Upload attempt {attempt} failed for {local_path}: {e}")
            if attempt < 3:
                time.sleep(2)

    return False


def upload_bronze_to_hdfs():
    """
    Main upload pipeline: walk local bronze directory and
    upload all CSV files to HDFS preserving partition structure.
    """
    print("═" * 60)
    print("  HDFS Upload — Bronze Layer")
    print(f"  Local  : {os.path.abspath(BRONZE_LAYER_LOCAL)}")
    print(f"  HDFS   : {BRONZE_LAYER_HDFS}")
    print(f"  HDFS   : {HDFS_URL}")
    print("═" * 60)

    # Check local directory exists
    if not os.path.exists(BRONZE_LAYER_LOCAL):
        print(f"[✗] Local directory not found: {BRONZE_LAYER_LOCAL}")
        print("    Run 'python ingestion/fetch_historical.py' first.")
        return

    # Connect to HDFS
    client = get_hdfs_client()

    # Create directory structure
    print("\n[→] Creating HDFS directories...")
    create_hdfs_directories(client, BRONZE_LAYER_HDFS)

    # Upload all files
    print("\n[→] Uploading files to HDFS...")
    uploaded = 0
    failed = 0
    total_size = 0

    for root, dirs, files in os.walk(BRONZE_LAYER_LOCAL):
        for file in files:
            if not file.endswith(".csv"):
                continue

            local_path = os.path.join(root, file)
            relative_path = os.path.relpath(local_path, BRONZE_LAYER_LOCAL)
            hdfs_path = f"{BRONZE_LAYER_HDFS}/{relative_path}".replace("\\", "/")

            file_size = os.path.getsize(local_path)

            if upload_file(client, local_path, hdfs_path):
                uploaded += 1
                total_size += file_size
                print(f"    [✓] {hdfs_path} ({file_size:,} bytes)")
            else:
                failed += 1
                print(f"    [✗] Failed: {local_path}")

    # ── Summary ──
    print("\n" + "═" * 60)
    print("  Upload Summary")
    print("═" * 60)
    print(f"  Files uploaded : {uploaded}")
    print(f"  Files failed   : {failed}")
    print(f"  Total size     : {total_size / 1024:.1f} KB")
    print(f"  HDFS location  : {BRONZE_LAYER_HDFS}")
    print("═" * 60)

    # Verify upload by listing HDFS directory
    try:
        print("\n[→] Verifying HDFS contents...")
        contents = client.list(BRONZE_LAYER_HDFS, status=True)
        for name, status in contents:
            print(f"    {name}/ " if status["type"] == "DIRECTORY" else f"    {name}")
    except Exception as e:
        print(f"[⚠] Could not verify HDFS contents: {e}")


if __name__ == "__main__":
    upload_bronze_to_hdfs()
