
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
from src.data_loader import load_excel_data
from src.llm_api import GeminiService
from src.metrics import calculate_confusion_matrix_metrics

# Configure logging
setup_logging()
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Process radiology reports and generate confusion matrix")
    parser.add_argument("--input_file", help="Path to the input Excel file")
    parser.add_argument("--batch_size", type=int, default=10, help="Number of reports to process in one batch")
    parser.add_argument("--output_file", default="output_confusion_matrix.xlsx", help="Path to the output Excel file")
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
        gemini_service = GeminiService()
        
        # Prepare data for processing
        all_data = []
        for index, row in df.iterrows():
            case_id = str(row.get('CaseID', index))
            text = row['ReportText']
            all_data.append({"id": case_id, "text": text})

        total_rows = len(all_data)
        logger.info(f"Processing {total_rows} reports with batch size {args.batch_size}...")
        
        all_predictions = {}
        
        # Process in batches 
        with tqdm(total=total_rows, desc="Processing Reports", unit="report") as pbar:
            for batch_results in gemini_service.process_batches(all_data, args.batch_size, TARGET_CONDITIONS):
                if batch_results:
                    for res in batch_results:
                        res_id = str(res.get('id'))
                        preds = res.get('predictions', {})
                        
                        if isinstance(preds, dict):
                            all_predictions[res_id] = preds
                        else:
                            logger.warning(f"Unexpected prediction format for ID {res_id}: {preds}")
                
                # Update progress bar, handling the last batch 
                remaining = total_rows - pbar.n
                update_amt = min(args.batch_size, remaining)
                pbar.update(update_amt)

        # Calculate Metrics
        logger.info("Calculating confusion matrix metrics...")
        metrics_df = calculate_confusion_matrix_metrics(df, all_predictions, TARGET_CONDITIONS)
        
        # Write Output
        logger.info(f"Writing output to {args.output_file}...")
        metrics_df.to_excel(args.output_file, index=False)
        logger.info("Processing complete.")
        
    except KeyboardInterrupt:
        logger.info("\nProcess interrupted by user.")
        sys.exit(1)
    except Exception as e:
        logger.exception(f"An unexpected error occurred: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
