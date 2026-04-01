import os
import time
from dotenv import load_dotenv

load_dotenv()

# Try to use Gemini API if available
_use_api = True
client = None
try:
    import google.genai as genai
    from google.genai import types
    # Get API key from environment
    API_KEY = os.getenv("GEMINI_API_KEY")
    if not API_KEY:
        raise ValueError("GEMINI_API_KEY not found in environment variables")
    client = genai.Client(api_key=API_KEY)
    # Use more stable models with better availability
    MODEL_PRIMARY = "gemini-2.0-flash-lite"
    MODEL_FALLBACK = "gemini-1.5-flash"
    print(f"[INFO] Gemini API configured successfully using google-genai")
    _use_api = True
except Exception as e:
    print(f"[WARNING] Gemini API configuration failed: {e}")
    _use_api = False
    client = None

# Cache for responses
_response_cache = {}
_cache_timestamp = {}

# Fallback knowledge base for when API is unavailable
_knowledge_base = {
    "anthracnose": "Anthracnose is a fungal disease affecting dragon fruit and guava. Symptoms include dark lesions on leaves and fruits. Management includes removing affected parts, improving air circulation, and using fungicides if needed.",
    "fruit fly": "Fruit flies are common pests in guava cultivation. They lay eggs in fruits causing internal decay. Control measures include bagging fruits, using traps, maintaining orchard hygiene, and applying organic pesticides.",
    "control": "Different fruits have different pests and diseases. Common control methods include physical removal, maintaining hygiene, using traps, and applying appropriate pesticides.",
    "disease": "Common diseases include anthracnose, stem rot, and leaf spots. Proper sanitation, good ventilation, and timely treatment are essential for disease management.",
    "treatment": "For most fungal diseases, remove infected parts, improve air circulation, and apply fungicides. For pest control, use organic or chemical pesticides as appropriate.",
    "pest": "Common pests include fruit flies and other insects. Management involves sanitation, traps, and pesticide applications when necessary.",
    "management": "Effective crop management involves regular monitoring, proper sanitation, good ventilation, timely pest and disease treatment, and following agricultural best practices.",
}

def _generate(prompt: str, use_model: str = None):
    """Try to use Gemini API if available"""
    if not _use_api or client is None:
        raise Exception("API not available")
    try:
        response = client.models.generate_content(
            model=use_model or MODEL_PRIMARY,
            contents=prompt,
        )
        return response
    except Exception as e:
        raise Exception(f"Failed to generate content: {str(e)}")


def get_chat_response(user_input):
    """
    Get chat response using Gemini API with fallback to knowledge base.
    """
    # Check cache first
    cache_key = user_input.lower().strip()
    current_time = time.time()
    
    if cache_key in _response_cache:
        cached_time = _cache_timestamp.get(cache_key, 0)
        if current_time - cached_time < 300:  # 5 minute cache
            return _response_cache[cache_key]
    
    # Try API first
    if _use_api and client is not None:
        try:
            return _get_api_response(user_input, cache_key)
        except Exception as e:
            error_msg = str(e)
            print(f"[ERROR] API failed: {error_msg}")
            # Fall back to knowledge base
            return _get_knowledge_base_response(user_input, cache_key)
    else:
        # Use knowledge base only
        return _get_knowledge_base_response(user_input, cache_key)


def _get_knowledge_base_response(user_input, cache_key):
    """Get response from local knowledge base when API is unavailable"""
    user_lower = user_input.lower()
    
    # Try to find relevant keywords
    for key, value in _knowledge_base.items():
        if key in user_lower:
            _response_cache[cache_key] = value
            _cache_timestamp[cache_key] = time.time()
            return value
    
    # Generic response if no keywords match
    generic_response = f"I don't have specific information about '{user_input}' in my knowledge base. Please try asking about: anthracnose, fruit fly, disease management, or treatment methods."
    _response_cache[cache_key] = generic_response
    _cache_timestamp[cache_key] = time.time()
    return generic_response

def _get_api_response(user_input, cache_key):
    """Get response from Gemini API"""
    system_instruction = """You are an AI assistant specialized in dragon fruit and guava disease detection and management.
    Your expertise includes:
    - Dragon fruit diseases (anthracnose, stem rot, etc.)
    - Guava diseases (anthracnose, fruit fly, etc.)
    - Disease identification and treatment recommendations
    - Organic and chemical control methods
    - Prevention strategies
    - Post-harvest management
    - Quality assessment
    
    Provide practical, actionable advice for farmers growing dragon fruit and guava in India.
    Ensure responses are clear, concise, and in the same language as the user input."""
    
    prompt = f"{system_instruction}\n\nUser Input: {user_input}\n\nAI Response:"
    
    for use_model in [MODEL_PRIMARY, MODEL_FALLBACK]:
        try:
            print(f"[DEBUG] Attempting API with model: {use_model}")
            response = _generate(prompt, use_model)
            
            # Check if response has text
            if response and hasattr(response, 'text') and response.text:
                _response_cache[cache_key] = response.text
                _cache_timestamp[cache_key] = time.time()
                print(f"[DEBUG] API Success with {use_model}")
                return response.text
            else:
                print(f"[DEBUG] Empty response from {use_model}")
                continue
        except Exception as e:
            err_str = str(e)
            print(f"[DEBUG] API Error with {use_model}: {err_str[:100]}")
            continue
    
    raise Exception("Failed to get response from Gemini API with all available models")
