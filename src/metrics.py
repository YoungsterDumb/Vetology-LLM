
from typing import List, Dict, Any, Tuple
import pandas as pd
import logging
from src.config import OUTPUT_COLUMNS

logger = logging.getLogger(__name__)

def calculate_confusion_matrix_metrics(df: pd.DataFrame, predictions: Dict[str, Dict[str, int]], target_conditions: List[str]) -> pd.DataFrame:
    """
    Computes confusion matrix metrics for each condition.
    """
    metrics_data = []

    for condition in target_conditions:
        # Initialize confusion matrix 
        tp = 0 # True Positive
        tn = 0 # True Negative
        fp = 0 # False Positive
        fn = 0 # False Negative

        if condition not in df.columns:
            logger.warning(f"Condition '{condition}' not found in input columns. Skipping.")
            continue

        for index, row in df.iterrows():
            case_id = str(row.get('CaseID', str(index)))
            
            # Get Ground Truth Value
            gt_val = row[condition]
            
            # Normalize Ground Truth to 0/1
            actual = 0
            if isinstance(gt_val, str):
                if gt_val.lower() == 'abnormal':
                    actual = 1
                elif gt_val.lower() == 'normal':
                    actual = 0
                else:
                    # Fallback for unexpected string values
                    try:
                        actual = int(float(gt_val))
                    except:
                        actual = 0 
            else:
                try:
                    actual = int(gt_val) 
                except:
                    actual = 0
            
            # Get Prediction
            pred = 0
            if case_id in predictions:
                p_val = predictions[case_id].get(condition, 0)
                if isinstance(p_val, str):
                    if p_val.lower() == 'abnormal':
                        pred = 1
                    elif p_val.lower() == 'normal':
                        pred = 0
                    else:
                        try:
                            pred = int(float(p_val))
                        except:
                            pred = 0
                else:
                    try:
                        pred = int(p_val)
                    except:
                        pred = 0
            
            # Update Confusion Matrix counts
            if pred == 1 and actual == 1:
                tp += 1
            elif pred == 0 and actual == 0:
                tn += 1
            elif pred == 1 and actual == 0:
                fp += 1
            elif pred == 0 and actual == 1:
                fn += 1
        
        # Calculate derived statistical metrics
        sensitivity = (tp / (tp + fn) * 100) if (tp + fn) > 0 else 0
        specificity = (tn / (tn + fp) * 100) if (tn + fp) > 0 else 0
        
        check = tp + tn + fp + fn
        pos_gt = tp + fn
        neg_gt = tn + fp
        gt_check = pos_gt + neg_gt
        
        metrics_data.append({
            'Condition': condition,
            'True Positive': tp,
            'False Negative': fn,
            'True Negative': tn,
            'False Positive': fp,
            'Sensitivity': sensitivity,
            'Specificity': specificity,
            'Check': check,
            'Positive Ground Truth': pos_gt,
            'Negative Ground Truth': neg_gt,
            'Ground Truth Check': gt_check
        })

    # Create Output DataFrame with desired columns
    output_df = pd.DataFrame(metrics_data)
    
    # Reorder or select columns to adhere to the spec
    # Ensure they exist (e.g. create if empty df)
    if not output_df.empty:
        output_df = output_df[OUTPUT_COLUMNS]
    else:
        # Return empty df with columns if no metrics calculated
        output_df = pd.DataFrame(columns=OUTPUT_COLUMNS)
        
    return output_df


def _normalize_value(val) -> int:
    """Normalize a label value to binary 0 (Normal) / 1 (Abnormal)."""
    if isinstance(val, str):
        lower = val.strip().lower()
        if lower == 'abnormal':
            return 1
        elif lower == 'normal':
            return 0
        else:
            try:
                return int(float(val))
            except (ValueError, TypeError):
                return 0
    else:
        try:
            return int(val)
        except (ValueError, TypeError):
            return 0


def calculate_input_vs_ground_truth_metrics(
    df: pd.DataFrame,
    ground_truth: dict[str, dict[str, str]],
    target_conditions: list[str],
) -> pd.DataFrame:
    """
    Compare labels from Input-Data (df) against manual ground truth labels.

    This creates a confusion matrix where:
      - "Actual" = ground truth (manual label)
      - "Predicted" = Input-Data label (from the Excel scoring file)

    Only cases that appear in BOTH the input data and ground truth are compared.

    Args:
        df: Input DataFrame with CaseID and condition columns.
        ground_truth: Dict of {CaseID: {condition: 'normal'|'abnormal'}}.
        target_conditions: List of condition names to evaluate.

    Returns:
        DataFrame with confusion matrix metrics per condition.
    """
    metrics_data = []

    for condition in target_conditions:
        tp = 0
        tn = 0
        fp = 0
        fn = 0
        matched = 0
        skipped = 0

        if condition not in df.columns:
            logger.warning(f"Condition '{condition}' not found in Input-Data columns. Skipping.")
            continue

        for _, row in df.iterrows():
            case_id = str(row.get('CaseID', ''))
            if case_id not in ground_truth:
                skipped += 1
                continue

            matched += 1

            # Input-Data label = "predicted"
            input_val = row[condition]
            pred = _normalize_value(input_val)

            # Ground truth label = "actual"
            gt_val = ground_truth[case_id].get(condition, 'normal')
            actual = _normalize_value(gt_val)

            if pred == 1 and actual == 1:
                tp += 1
            elif pred == 0 and actual == 0:
                tn += 1
            elif pred == 1 and actual == 0:
                fp += 1
            elif pred == 0 and actual == 1:
                fn += 1

        if matched == 0:
            logger.warning(f"No matching CaseIDs for '{condition}'. Skipping.")
            continue

        sensitivity = (tp / (tp + fn) * 100) if (tp + fn) > 0 else 0
        specificity = (tn / (tn + fp) * 100) if (tn + fp) > 0 else 0

        check = tp + tn + fp + fn
        pos_gt = tp + fn
        neg_gt = tn + fp
        gt_check = pos_gt + neg_gt

        metrics_data.append({
            'Condition': condition,
            'True Positive': tp,
            'False Negative': fn,
            'True Negative': tn,
            'False Positive': fp,
            'Sensitivity': sensitivity,
            'Specificity': specificity,
            'Check': check,
            'Positive Ground Truth': pos_gt,
            'Negative Ground Truth': neg_gt,
            'Ground Truth Check': gt_check,
        })

        logger.info(
            f"  {condition}: matched={matched}, skipped={skipped}, "
            f"TP={tp}, FN={fn}, TN={tn}, FP={fp}"
        )

    output_df = pd.DataFrame(metrics_data)

    if not output_df.empty:
        output_df = output_df[OUTPUT_COLUMNS]
    else:
        output_df = pd.DataFrame(columns=OUTPUT_COLUMNS)

    return output_df

