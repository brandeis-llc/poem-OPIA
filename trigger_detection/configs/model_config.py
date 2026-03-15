"""
Model configuration for trigger detection silver standard generation.

This module defines the models available for LLM-based trigger generation,
optimized for local deployment with GPU constraints.
"""

# Primary model recommendations for 48GB VRAM
RECOMMENDED_MODELS = {
    # Small, fast models for testing and development
    "gemma-2b": {
        "model_id": "google/gemma-2b-it",
        "memory_gb": 4,  # Corrected from 2 for bfloat16
        "description": "2B parameter lightweight model from Google",
        "inference_speed": "extremely fast",
        "json_compliance": "good",
    },
    
    "gemma-7b": {
        "model_id": "google/gemma-1.1-7b-it",
        "memory_gb": 14,  # Corrected from 4 for bfloat16
        "description": "7B parameter efficient model with good instruction following",
        "inference_speed": "very fast",
        "json_compliance": "very good",
    },

    "gemma-3n-4b": {
        "model_id": "google/gemma-3n-E4B-it",
        "memory_gb": 8,
        "description": "4B parameter model from Google's Gemma 3 series",
        "inference_speed": "very fast",
        "json_compliance": "very good",
    },
    
    "gemma-3-12b": {
        "model_id": "google/gemma-3-12b-it",
        "memory_gb": 24,
        "description": "12B parameter model from Google's Gemma 3 series",
        "inference_speed": "fast",
        "json_compliance": "excellent",
    },
    
    "phi3-mini": {
        "model_id": "microsoft/Phi-3-mini-4k-instruct",
        "memory_gb": 8,  # Corrected from 3 for bfloat16 (3.8B params)
        "description": "3.8B parameter compact model from Microsoft",
        "inference_speed": "extremely fast",
        "json_compliance": "good",
    },
    
    "phi3-small": {
        "model_id": "microsoft/Phi-3-small-8k-instruct",
        "memory_gb": 14,  # Corrected from 8 for bfloat16 (7B params)
        "description": "7B parameter model optimized for efficiency",
        "inference_speed": "very fast", 
        "json_compliance": "very good",
    },
    
    # OpenAI's latest open-source models (2024)
    "gpt-oss-20b": {
        "model_id": "openai/gpt-oss-20b",
        "memory_gb": 40,  # Corrected from 16 for bfloat16
        "description": "20B parameter reasoning-focused model from OpenAI",
        "inference_speed": "very fast",
        "json_compliance": "excellent",
        "reasoning_capable": True,
    },
    
    "gpt-oss-120b": {
        "model_id": "openai/gpt-oss-120b", 
        "memory_gb": 240,  # Corrected from 40 for bfloat16
        "description": "120B parameter model with o4-mini level reasoning",
        "inference_speed": "moderate",
        "json_compliance": "excellent",
        "reasoning_capable": True,
    },
    
    # Medium-size quality options
    "qwen2.5-14b": {
        "model_id": "Qwen/Qwen2.5-14B-Instruct",
        "memory_gb": 28,
        "description": "14B parameter model, from Qwen 2.5 series",
        "inference_speed": "fast",
        "json_compliance": "excellent",
    },
    "qwen2.5-32b": {
        "model_id": "Qwen/Qwen2.5-32B-Instruct",
        "memory_gb": 64,  # Corrected from 25 for bfloat16
        "description": "32B parameter model, excellent for structured JSON generation",
        "inference_speed": "fast",
        "json_compliance": "excellent",
    },
    "qwen3-14b": {
        "model_id": "Qwen/Qwen3-14B",  # Switched to Instruct version
        "memory_gb": 28,  # Corrected from 20 for bfloat16
        "description": "14B parameter model with strong instruction following",
        "inference_speed": "fast",
        "json_compliance": "excellent",
    },
    
    # Maximum capability option
    "llama3.1-70b": {
        "model_id": "meta-llama/Meta-Llama-3.1-70B-Instruct", 
        "memory_gb": 140,  # Corrected from 42 for bfloat16
        "description": "70B parameter model, state-of-the-art reasoning",
        "inference_speed": "moderate",
        "json_compliance": "good",
    },
    
    # Efficient alternative
    "mistral-large": {
        "model_id": "mistralai/Mistral-Large-Instruct-2407",
        "memory_gb": 140,  # Corrected from 38; estimate for large model in bfloat16
        "description": "Large parameter count, efficient architecture",
        "inference_speed": "moderate",
        "json_compliance": "very good",
    },

    # ===== API-based models (via LiteLLM) =====
    # These require API keys set in environment variables:
    # - OPENAI_API_KEY for OpenAI models
    # - ANTHROPIC_API_KEY for Anthropic models
    # - GEMINI_API_KEY or GOOGLE_API_KEY for Google models

    "gpt-4-turbo": {
        "provider": "litellm",
        "model_id": "gpt-4-turbo-preview",
        "memory_gb": 0,  # API-based, no local memory needed
        "description": "GPT-4 Turbo via OpenAI API, 128K context",
        "inference_speed": "fast",
        "json_compliance": "excellent",
        "cost_per_1k_tokens": 0.01,  # Input cost estimate
    },

    "gpt-4": {
        "provider": "litellm",
        "model_id": "gpt-4",
        "memory_gb": 0,
        "description": "GPT-4 via OpenAI API, 8K context",
        "inference_speed": "moderate",
        "json_compliance": "excellent",
        "cost_per_1k_tokens": 0.03,
    },

    "gpt-3.5-turbo": {
        "provider": "litellm",
        "model_id": "gpt-3.5-turbo",
        "memory_gb": 0,
        "description": "GPT-3.5 Turbo via OpenAI API, fast and cheap",
        "inference_speed": "very fast",
        "json_compliance": "very good",
        "cost_per_1k_tokens": 0.0005,
    },

    "claude-sonnet": {
        "provider": "litellm",
        "model_id": "claude-3-5-sonnet-20241022",
        "memory_gb": 0,
        "description": "Claude 3.5 Sonnet via Anthropic API, excellent reasoning",
        "inference_speed": "fast",
        "json_compliance": "excellent",
        "cost_per_1k_tokens": 0.003,
    },

    "claude-opus": {
        "provider": "litellm",
        "model_id": "claude-3-opus-20240229",
        "memory_gb": 0,
        "description": "Claude 3 Opus via Anthropic API, highest quality",
        "inference_speed": "moderate",
        "json_compliance": "excellent",
        "cost_per_1k_tokens": 0.015,
    },

    "claude-haiku": {
        "provider": "litellm",
        "model_id": "claude-3-haiku-20240307",
        "memory_gb": 0,
        "description": "Claude 3 Haiku via Anthropic API, fast and cheap",
        "inference_speed": "very fast",
        "json_compliance": "very good",
        "cost_per_1k_tokens": 0.00025,
    },

    "gemini-pro": {
        "provider": "litellm",
        "model_id": "gemini/gemini-1.5-pro",
        "memory_gb": 0,
        "description": "Gemini 1.5 Pro via Google API, 1M token context",
        "inference_speed": "fast",
        "json_compliance": "excellent",
        "cost_per_1k_tokens": 0.00125,
    },

    "gemini-flash": {
        "provider": "litellm",
        "model_id": "gemini/gemini-1.5-flash",
        "memory_gb": 0,
        "description": "Gemini 1.5 Flash via Google API, fast and cheap",
        "inference_speed": "very fast",
        "json_compliance": "very good",
        "cost_per_1k_tokens": 0.000075,
    },

    # GPT-5 Series (2025)
    "gpt-5": {
        "provider": "litellm",
        "model_id": "gpt-5",
        "memory_gb": 0,
        "description": "GPT-5 base model via OpenAI API",
        "inference_speed": "fast",
        "json_compliance": "excellent",
    },

    "gpt-5-mini": {
        "provider": "litellm",
        "model_id": "gpt-5-mini",
        "memory_gb": 0,
        "description": "GPT-5 Mini via OpenAI API, smaller and faster",
        "inference_speed": "very fast",
        "json_compliance": "excellent",
    },

    "gpt-5-nano": {
        "provider": "litellm",
        "model_id": "gpt-5-nano",
        "memory_gb": 0,
        "description": "GPT-5 Nano via OpenAI API, smallest and fastest",
        "inference_speed": "extremely fast",
        "json_compliance": "excellent",
    },

    "gpt-5-pro": {
        "provider": "litellm",
        "model_id": "gpt-5-pro",
        "memory_gb": 0,
        "description": (
            "GPT-5 Pro via OpenAI API, 400K input/272K output tokens, "
            "supports web search and file search"
        ),
        "inference_speed": "moderate",
        "json_compliance": "excellent",
        "cost_per_1k_tokens": 0.015,  # $15/1M input tokens
        "context_length": 400000,
        "max_output_tokens": 272000,
    },
}

# Default model selection (changed to fit RTX A6000 48GB)
DEFAULT_MODEL = "gpt-oss-20b"

# Generation parameters optimized for trigger detection (GREEDY - most stable)
GENERATION_PARAMS = {
    "max_new_tokens": 200,  # Reduced for testing - should be enough for JSON array
    "do_sample": False,     # Use greedy decoding to avoid probability issues
    "pad_token_id": None,   # Will be set automatically by transformers
    "eos_token_id": None,   # Will be set automatically by transformers
}

# Alternative sampling parameters (if greedy doesn't work)
SAMPLING_PARAMS = {
    "max_new_tokens": 1000,
    "temperature": 1.0,  # Use neutral temperature
    "top_p": 0.95,
    "top_k": 50,
    "do_sample": True,
    "pad_token_id": None,
    "repetition_penalty": 1.1,
}

# GPT-OSS specific parameters for reasoning tasks
GPT_OSS_PARAMS = {
    "max_new_tokens": 1000,
    "do_sample": False,  # Start with greedy for stability
    "reasoning_effort": "medium",  # low/medium/high for GPT-OSS models
    "pad_token_id": None,
    "repetition_penalty": 1.1,
}

# API-based generation parameters (for LiteLLM providers)
API_GENERATION_PARAMS = {
    "max_tokens": 1000,
    "temperature": 0.1,  # Low temperature for more deterministic output
    "top_p": 0.9,
}

# Model-specific optimizations
MODEL_OPTIMIZATIONS = {
    "dtype": "bfloat16",       # Memory efficient, good performance (string format for config)
    "device_map": "cuda:0",    # Force GPU 0 instead of "auto"
    "trust_remote_code": True, # Required for some models
}

# Batch processing configuration for API models
API_BATCH_CONFIG = {
    "default_max_workers": 10,  # Default concurrent workers
    "model_overrides": {
        # Model-specific max_workers based on rate limits
        "gpt-4-turbo": 20,      # Higher rate limits
        "gpt-4": 10,            # Standard limits
        "gpt-3.5-turbo": 30,    # Very high limits
        "claude-sonnet": 5,     # Conservative (Anthropic limits)
        "claude-opus": 5,       # Conservative
        "claude-haiku": 10,     # Moderate
        "gemini-pro": 30,       # High limits
        "gemini-flash": 50,     # Very high limits (cheap/fast)
    }
}


def get_batch_config(model_name: str) -> dict:
    """
    Get batch processing configuration for a model.

    Args:
        model_name: Model name from config

    Returns:
        Dictionary with batch configuration
    """
    max_workers = API_BATCH_CONFIG["model_overrides"].get(
        model_name,
        API_BATCH_CONFIG["default_max_workers"]
    )
    return {"max_workers": max_workers}


def get_model_config(model_name: str = None) -> dict:
    """
    Get complete model configuration for generation.

    Args:
        model_name: Model key from RECOMMENDED_MODELS, defaults to DEFAULT_MODEL

    Returns:
        Dictionary containing model_id, provider, and all generation parameters
    """
    if model_name is None:
        model_name = DEFAULT_MODEL

    if model_name not in RECOMMENDED_MODELS:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Available: {list(RECOMMENDED_MODELS.keys())}"
        )

    model_info = RECOMMENDED_MODELS[model_name]
    provider = model_info.get("provider", "huggingface")

    # Select appropriate generation parameters based on provider/model type
    if provider == "litellm":
        generation_params = API_GENERATION_PARAMS
        model_optimizations = {}  # No local optimizations for API models
    elif model_name.startswith("gpt-oss"):
        generation_params = GPT_OSS_PARAMS
        model_optimizations = MODEL_OPTIMIZATIONS
    else:
        generation_params = GENERATION_PARAMS
        model_optimizations = MODEL_OPTIMIZATIONS

    config = {
        "provider": provider,
        "model_id": model_info["model_id"],
        "generation_params": generation_params,
        "model_optimizations": model_optimizations,
        "metadata": {
            "memory_gb": model_info["memory_gb"],
            "description": model_info["description"],
            "inference_speed": model_info["inference_speed"],
            "json_compliance": model_info["json_compliance"],
            "reasoning_capable": model_info.get("reasoning_capable", False),
        }
    }

    # Add cost information if available
    if "cost_per_1k_tokens" in model_info:
        config["metadata"]["cost_per_1k_tokens"] = (
            model_info["cost_per_1k_tokens"]
        )

    return config
