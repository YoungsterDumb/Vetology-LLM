
import os
import sys
import argparse
import time
import logging
import pandas as pd
from tqdm import tqdm

# Add the project root to sys.path to ensure imports work correctly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.config import TARGET_CONDITIONS, OUTPUT_COLUMNS
from src.utils import setup_logging
from src.data_loader import load_excel_data, extract_reports, load_ground_truth
from src.llm_api import get_llm_service
from src.metrics import calculate_confusion_matrix_metrics, calculate_input_vs_ground_truth_metrics

# Configure logging
setup_logging()
logger = logging.getLogger(__name__)


def _normalize_prediction(val) -> int:
    """Normalize a prediction value to binary 0 (Normal) / 1 (Abnormal)."""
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


def main():
    parser = argparse.ArgumentParser(description="Process radiology reports and generate confusion matrix")
    parser.add_argument("--input_file", help="Path to the input Excel file")
    parser.add_argument("--batch_size", type=int, default=10, help="Number of reports to process in one batch")
    parser.add_argument("--output_file", default="output_confusion_matrix.xlsx", help="Path to the output Excel file")
    parser.add_argument("--ground_truth_file", help="Path to the ground truth (manual label) Excel file")
    parser.add_argument("--limit", type=int, help="Limit the number of rows to process --testing")
    
    args = parser.parse_args()
    
    # Check if file exists
    if not os.path.exists(args.input_file):
        logger.error(f"Input file '{args.input_file}' not found.")
        sys.exit(1)

    try:
        # Load Data
        logger.info(f"Reading input file: {args.input_file}")
        df = load_excel_data(args.input_file, limit=args.limit)
        
        # Initialize Service
        llm_service = get_llm_service()
        
        # Extract structured reports (findings, conclusion, recommendation)
        reports = extract_reports(df)
        
        # Build case IDs list aligned with reports
        case_ids = []
        for index, row in df.iterrows():
            case_ids.append(str(row.get('CaseID', index)))

        total_rows = len(reports)
        logger.info(f"Processing {total_rows} reports with batch size {args.batch_size}...")
        
        all_predictions = {}
        
        # Process in batches 
        with tqdm(total=total_rows, desc="Processing Reports", unit="report") as pbar:
            for i in range(0, total_rows, args.batch_size):
                batch_reports = reports[i:i + args.batch_size]
                batch_ids = case_ids[i:i + args.batch_size]
                
                batch_results = llm_service.call_batch(batch_reports, TARGET_CONDITIONS)
                
                if batch_results:
                    for j, result in enumerate(batch_results):
                        if j < len(batch_ids) and isinstance(result, dict):
                            all_predictions[batch_ids[j]] = result
                        else:
                            logger.warning(f"Unexpected prediction format at index {j}: {result}")
                
                # Update progress bar, handling the last batch 
                remaining = total_rows - pbar.n
                update_amt = min(args.batch_size, remaining)
                pbar.update(update_amt)
                
                # Add a small delay to avoid Rate Limits (429)
                time.sleep(2)

        # Calculate Metrics (LLM predictions vs Input-Data labels)
        logger.info("Calculating confusion matrix metrics (LLM vs Input-Data)...")
        metrics_df = calculate_confusion_matrix_metrics(df, all_predictions, TARGET_CONDITIONS)
        
        # Write Output using ExcelWriter to support multiple sheets
        logger.info(f"Writing results to {args.output_file}...")
        with pd.ExcelWriter(args.output_file, engine='openpyxl') as writer:
            # Sheet 1: LLM vs Input-Data metrics
            metrics_df.to_excel(writer, sheet_name="LLM vs Input Metrics", index=False)
            
            # Sheet 2: Detailed AI Positive Cases
            if all_predictions:
                # Convert predictions dict to DataFrame
                preds_df = pd.DataFrame.from_dict(all_predictions, orient='index')
                preds_df.index.name = 'CaseID'
                preds_df = preds_df.reset_index()
                
                # Ensure we only check columns that are in TARGET_CONDITIONS
                existing_conditions = [c for c in TARGET_CONDITIONS if c in preds_df.columns]
                
                if existing_conditions:
                    # Normalize prediction values to 0/1 integers
                    # LLM may return "Normal"/"Abnormal" strings or 0/1 ints
                    for col in existing_conditions:
                        preds_df[col] = preds_df[col].apply(_normalize_prediction)
                    
                    # Filter for cases that have at least one Abnormal (1)
                    pos_mask = (preds_df[existing_conditions] == 1).any(axis=1)
                    pos_cases_df = preds_df[pos_mask].copy()
                    
                    # Add "Abnormal_Conditions" column listing flagged conditions per case
                    pos_cases_df['Abnormal_Conditions'] = pos_cases_df.apply(
                        lambda row: ', '.join([c for c in existing_conditions if row[c] == 1]),
                        axis=1,
                    )
                    
                    # Convert 0/1 back to Normal/Abnormal for readability in Excel
                    for col in existing_conditions:
                        pos_cases_df[col] = pos_cases_df[col].map({1: 'Abnormal', 0: 'Normal'})
                    
                    # Reorder columns: CaseID, Abnormal_Conditions, then conditions
                    ordered_cols = ['CaseID', 'Abnormal_Conditions'] + existing_conditions
                    pos_cases_df = pos_cases_df[[c for c in ordered_cols if c in pos_cases_df.columns]]
                    
                    # Write positive cases data to sheet
                    pos_cases_df.to_excel(writer, sheet_name="AI Positive Cases", index=False)
                    
                    # --- Write summary section below the data table ---
                    ws = writer.sheets["AI Positive Cases"]
                    
                    # Leave 2 blank rows after the data table
                    summary_start_row = len(pos_cases_df) + 3  # +1 header +2 blank
                    
                    # Summary header
                    ws.cell(row=summary_start_row, column=1, value="===== AI POSITIVE CASES SUMMARY =====")
                    summary_start_row += 1
                    ws.cell(row=summary_start_row, column=1, value="Total predictions:")
                    ws.cell(row=summary_start_row, column=2, value=len(preds_df))
                    summary_start_row += 1
                    ws.cell(row=summary_start_row, column=1, value="Total positive cases:")
                    ws.cell(row=summary_start_row, column=2, value=len(pos_cases_df))
                    summary_start_row += 2
                    
                    # Per-condition positive counts
                    ws.cell(row=summary_start_row, column=1, value="Condition")
                    ws.cell(row=summary_start_row, column=2, value="Positive Count")
                    summary_start_row += 1
                    
                    for col in existing_conditions:
                        count = (pos_cases_df[col] == 'Abnormal').sum()
                        if count > 0:
                            ws.cell(row=summary_start_row, column=1, value=col)
                            ws.cell(row=summary_start_row, column=2, value=count)
                            summary_start_row += 1
                    
                    logger.info(f"Saved {len(pos_cases_df)} positive AI cases + summary to 'AI Positive Cases' sheet.")
                else:
                    logger.warning("No matching condition columns found in predictions.")

            # Sheet 3: Input-Data vs Ground Truth (if provided)
            if args.ground_truth_file:
                if os.path.exists(args.ground_truth_file):
                    logger.info(f"Loading ground truth from: {args.ground_truth_file}")
                    ground_truth = load_ground_truth(args.ground_truth_file, TARGET_CONDITIONS)
                    
                    logger.info("Calculating confusion matrix metrics (Input-Data vs Ground Truth)...")
                    gt_metrics_df = calculate_input_vs_ground_truth_metrics(
                        df, ground_truth, TARGET_CONDITIONS
                    )
                    gt_metrics_df.to_excel(writer, sheet_name="Input vs Ground Truth", index=False)
                    logger.info("Input-Data vs Ground Truth confusion matrix added as sheet.")
                else:
                    logger.error(f"Ground truth file '{args.ground_truth_file}' not found.")

        logger.info(f"All processing complete. Results saved in {args.output_file}")
        
    except KeyboardInterrupt:
        logger.info("\nProcess interrupted by user.")
        sys.exit(1)
    except Exception as e:
        logger.exception(f"An unexpected error occurred: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()

