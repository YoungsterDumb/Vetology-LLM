
import pandas as pd
import logging
from typing import Optional, List
import os

logger = logging.getLogger(__name__)

def load_excel_data(file_path: str, limit: Optional[int] = None) -> pd.DataFrame:
    """
    Loads Excel data, handles basic validation, and applies preprocessing.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    try:
        df = pd.read_excel(file_path)
    except Exception as e:
        logger.error(f"Error reading Excel file: {e}")
        raise

    if limit:
        logger.info(f"Limiting processing to first {limit} rows.")
        df = df.head(limit)
    
    return df
