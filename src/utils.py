
import logging
import pandas as pd
import re

def setup_logging(level=logging.INFO):
    """
    Configure logging to standard output.
    """
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

def clean_dataframe_text(df: pd.DataFrame, text_columns: list) -> pd.DataFrame:
    """
    Fill NaNs and ensure text columns are strings. 
    Also strip leading/trailing whitespace.
    """
    for col in text_columns:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()
            # Remove excessive whitespace/newlines
            df[col] = df[col].apply(lambda x: re.sub(r'\s+', ' ', x))
    return df
