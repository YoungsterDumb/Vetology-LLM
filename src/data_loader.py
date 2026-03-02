import os
import pandas as pd
import logging
from typing import Optional

from src.config import (
    TARGET_CONDITIONS,
    RADIOLOGIST_REPORT_COLUMNS,
    AI_REPORT_COLUMNS,
)

logger = logging.getLogger(__name__)

# Canonical condition names for normalizing verbose Excel headers
CANONICAL_CONDITIONS = TARGET_CONDITIONS


def _normalize_column_name(col_name: str) -> str:
    """
    Normalize verbose Excel column headers to canonical condition names.

    The manual_label file has headers like:
      'bronchitisbronchitis\\n\\nThickened bronchial walls producing...'
    This extracts the canonical condition name from such headers.
    """
    if not isinstance(col_name, str):
        return str(col_name)

    first_line = col_name.split('\n')[0].strip()
    first_line_lower = first_line.lower().replace(' ', '_')

    for canonical in CANONICAL_CONDITIONS:
        if first_line_lower.startswith(canonical):
            return canonical

    return col_name


def load_excel_data(
    file_path: str,
    limit: Optional[int] = None,
) -> pd.DataFrame:
    """
    Loads Excel data, normalizes condition column names.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    try:
        df = pd.read_excel(file_path)
    except Exception as e:
        logger.error(f"Error reading Excel file: {e}")
        raise

    logger.info(f"Loaded {len(df)} rows from {file_path}")

    # Normalize condition column names (handles verbose manual_label headers)
    rename_map = {}
    for col in df.columns:
        normalized = _normalize_column_name(col)
        if normalized != col:
            rename_map[col] = normalized

    if rename_map:
        logger.info(f"Renaming {len(rename_map)} columns to canonical names")
        df = df.rename(columns=rename_map)

    # Ensure condition columns are object type for string labels
    for disease in TARGET_CONDITIONS:
        if disease in df.columns:
            df[disease] = df[disease].astype("object")

    if limit:
        logger.info(f"Limiting to first {limit} rows.")
        df = df.head(limit)

    return df


def extract_reports(
    df: pd.DataFrame,
    report_source: str = 'radiologist',
) -> list[dict]:
    """
    Extract structured report dicts from DataFrame rows.

    Returns list of dicts:
        [{"findings": "...", "conclusion": "...", "recommendation": "..."}, ...]
    """
    col_map = RADIOLOGIST_REPORT_COLUMNS if report_source == 'radiologist' else AI_REPORT_COLUMNS

    reports = []
    for _, row in df.iterrows():
        report = {}
        for key, col_name in col_map.items():
            val = row.get(col_name, "")
            report[key] = "" if pd.isna(val) else str(val).strip()
        reports.append(report)

    return reports


def load_ground_truth(
    file_path: str,
    target_conditions: list[str] | None = None,
) -> dict[str, dict[str, str]]:
    """
    Load ground truth labels from a manual label Excel file.

    The file has CaseID as the first column and condition columns with verbose
    headers that need normalization. Values are 'normal' / 'abnormal'.

    Returns:
        Dict mapping CaseID (str) -> {condition: 'normal'|'abnormal'}
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Ground truth file not found: {file_path}")

    conditions = target_conditions or TARGET_CONDITIONS

    try:
        df = pd.read_excel(file_path)
    except Exception as e:
        logger.error(f"Error reading ground truth file: {e}")
        raise

    logger.info(f"Loaded {len(df)} rows from ground truth file: {file_path}")

    # Normalize verbose column headers to canonical names
    rename_map = {}
    for col in df.columns:
        normalized = _normalize_column_name(col)
        if normalized != col:
            rename_map[col] = normalized

    if rename_map:
        logger.info(f"Renaming {len(rename_map)} ground truth columns to canonical names")
        df = df.rename(columns=rename_map)

    # Build lookup dict: CaseID -> {condition: value}
    ground_truth = {}
    for _, row in df.iterrows():
        case_id = str(row.get('CaseID', ''))
        if not case_id or case_id == 'nan':
            continue

        labels = {}
        for condition in conditions:
            if condition in df.columns:
                val = row[condition]
                if pd.isna(val):
                    labels[condition] = 'normal'
                else:
                    labels[condition] = str(val).strip().lower()
            else:
                labels[condition] = 'normal'
        ground_truth[case_id] = labels

    logger.info(f"Ground truth loaded for {len(ground_truth)} cases")
    return ground_truth
