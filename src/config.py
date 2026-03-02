import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# LLM Configuration
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")  

# API Keys
# GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Default Model Names per provider
PROVIDER_MODELS = {
    "openai": "gpt-4.1-nano",
}

MODEL_NAME = os.getenv("MODEL_NAME", PROVIDER_MODELS.get(LLM_PROVIDER, "gpt-4.1-nano"))

# Batch size for LLM calls
BATCH_SIZE = 5

# Target Conditions (Diseases)
TARGET_CONDITIONS = [
    # Thorax (Canine & Feline unique conditions)
    "perihilar_infiltrate", "pneumonia", "bronchitis", "interstitial",
    "diseased_lungs", "hypo_plastic_trachea", "cardiomegaly",
    "pulmonary_nodules", "pleural_effusion", "rtm", "focal_caudodorsal_lung",
    "focal_perihilar", "pulmonary_hypoinflation", "right_sided_cardiomegaly",
    "pericardial_effusion", "bronchiectasis", "pulmonary_vessel_enlargement",
    "left_sided_cardiomegaly", "thoracic_lymphadenopathy", "esophagitis",
    "Fe_Alveolar",

    # Canine Abdomen
    "gastritis", "ascites", "colitis", "liver_mass", "pancreatitis", 
    "microhepatia", "small_intestinal_obstruction", "splenic_mass", 
    "splenomegaly", "hepatomegaly"
]

# Text columns in the input Excel files
RADIOLOGIST_REPORT_COLUMNS = {
    'findings': 'Findings (original radiologist report)',
    'conclusion': 'Conclusions (original radiologist report)',
    'recommendation': 'Recommendations (original radiologist report)',
}

AI_REPORT_COLUMNS = {
    'findings': 'Findings (AI report)',
    'conclusion': 'Conclusions (AI report)',
    'recommendation': 'Recommendations (AI report)',
}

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
