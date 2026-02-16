
import json
import time
import logging
from typing import List, Dict, Any, Optional

import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from google.api_core import exceptions as google_exceptions

from src.config import API_KEY, MODEL_NAME, GENERATION_CONFIG

# Configure Logger
logger = logging.getLogger(__name__)

class GeminiService:
    def __init__(self):
        """
        Initialize the Gemini API_KEY and MODEL_CONFIGURATION.
        """
        genai.configure(api_key=API_KEY)
        self.model = genai.GenerativeModel(
            model_name=MODEL_NAME,
            generation_config=GENERATION_CONFIG,
        )

    @retry(
        retry=retry_if_exception_type((google_exceptions.ResourceExhausted, google_exceptions.ServiceUnavailable, google_exceptions.InternalServerError)),
        wait=wait_exponential(multiplier=1, min=4, max=60),
        stop=stop_after_attempt(5)
    )
    def _generate_content_with_retry(self, prompt: str) -> Any:
        """
        Internal method to call Gemini API with retries on specific errors.
        """
        return self.model.generate_content(prompt)

    def analyze_batch(self, batch_data: List[Dict], target_conditions: List[str]) -> List[Dict]:
        """
        Analyzes a batch of reports using Gemini to identify conditions.
        
        Args:
            batch_data: List of dicts specific to the prompts (e.g. {'id': ..., 'text': ...})
            target_conditions: List of strings representing conditions to check.
            
        Returns:
            List of dicts containing predictions. Returns empty list on failure after retries.
        """
        prompt = f"""
        You are an expert veterinary radiologist. 
        Analyze the following list of radiology reports. 
        For each report, identify the presence of the following conditions: {', '.join(target_conditions)}.
        
        Return a JSON list of objects. Each object must strictly follow this structure:
        {{
            "id": "Case ID from input",
            "predictions": {{
                "condition_name": 1 (if present/abnormal) or 0 (if absent/normal)
            }}
        }}

        You must return only valid JSON.
        Do not add explanation.
        Do not add markdown.
        Return pure JSON only.
        
        Input Reports:
        {json.dumps(batch_data)}
        """
        
        try:
            # Call API with retry logic
            response = self._generate_content_with_retry(prompt)
            
            # Parse JSON response
            text_response = response.text.strip()
            
            # Remove Markdown code blocks if present
            if text_response.startswith("```"):
                # Remove opening backticks and language identifier (e.g. ```json)
                text_response = text_response.split('\n', 1)[-1]
                # Remove closing backticks
                if text_response.endswith("```"):
                    text_response = text_response.rsplit('\n', 1)[0]
            
            try:
                # Sometimes models output trailing commas or other minor syntax errors
                # A more robust parser/repairer would be better, but basic strip is a good first step
                results = json.loads(text_response)
                
                if not isinstance(results, list):
                    logger.warning("API returned valid JSON but not a list. Returning empty list.")
                    return []
                return results
            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse JSON response: {e}")
                logger.debug(f"Raw response text: {text_response}")
                return []
                
        except Exception as e:
            logger.error(f"Error calling Gemini API after retries: {e}")
            return []
            
    def process_batches(self, data: List[Dict], batch_size: int, target_conditions: List[str]):
        """
        Orchestrates the processing of multiple batches with rate limiting.
        Yields results for each batch to allow progress tracking.
        
        Args:
            data: Complete list of data dictionaries to process.
            batch_size: Number of items per batch.
            target_conditions: List of conditions to identify.
            
        Yields:
            List of results for the processed batch.
        """
        total_items = len(data)
        for i in range(0, total_items, batch_size):
            batch = data[i:i + batch_size]
            
            # Process the batch
            results = self.analyze_batch(batch, target_conditions)
            yield results
            
            # Wait 2 sec to continue the next batch
            if i + batch_size < total_items:
                time.sleep(2)


