
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Gemini Configuration
API_KEY = os.getenv("api_key")
if not API_KEY:
    # Look for API_KEY as an alternative common env var name
    API_KEY = os.getenv("API_KEY")

if not API_KEY:
    raise ValueError("API Key not found. Please ensure .env file contains 'api_key'")

MODEL_NAME = "gemini-3-flash-preview"

# Generation Configuration
GENERATION_CONFIG = {
    "temperature": 0,
    "top_p": 0.95,
    "top_k": 64,
    "max_output_tokens": 500,
    "response_mime_type": "application/json",
}

# Target Conditions (Labels)
TARGET_CONDITIONS = [
    'perihilar_infiltrate', 'pneumonia', 'bronchitis', 'interstitial', 
    'diseased_lungs', 'hypo_plastic_trachea', 'cardiomegaly', 
    'pulmonary_nodules', 'pleural_effusion', 'rtm', 'focal_caudodorsal_lung', 
    'focal_perihilar', 'pulmonary_hypoinflation', 'right_sided_cardiomegaly', 
    'pericardial_effusion', 'bronchiectasis', 'pulmonary_vessel_enlargement', 
    'left_sided_cardiomegaly', 'thoracic_lymphadenopathy', 'esophagitis'
]

# Output Columns Format
OUTPUT_COLUMNS = [
    'Condition', 
    'True Positive',
    'False Negative', 
    'True Negative', 
    'False Positive', 
    'Sensitivity', 
    'Specificity',
    'Check', 
    'Positive Ground Truth', 
    'Negative Ground Truth', 
    'Ground Truth Check'
]
