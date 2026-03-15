# LLM-Based Trigger Detection Implementation Guide

This document describes the implementation of both HuggingFace-based and API-based
LLM providers for event trigger detection.

## Architecture Overview

```
trigger_detection/
├── llm_providers.py              # Provider implementations
│   ├── LLMProvider               # Abstract base class
│   ├── HuggingFaceProvider       # Local GPU-based models
│   └── LiteLLMProvider           # API-based models
├── configs/
│   └── model_config.py           # Model configurations
├── prediction/llm/               # Trigger detection pipeline
│   ├── __init__.py               # Predictor class
│   └── PROMPT.md                 # Prompt analysis
└── generation/                   # Silver data generation pipeline
```

## Installation

```bash
pip install -r requirements-llm.txt
```

Core dependencies:
- `torch>=2.0.0` - PyTorch for GPU acceleration
- `transformers>=4.30.0` - HuggingFace model loading
- `litellm>=1.0.0` - Unified API interface

---

## HuggingFace Provider (Local Models)

### Implementation Details

**File:** `trigger_detection/llm_providers.py:27-158`

The `HuggingFaceProvider` class loads and runs models locally on GPU using the
HuggingFace `transformers` library.

### Key Features

1. **GPU Optimization**
   - Automatic GPU placement (`device_map="cuda:0"`)
   - bfloat16 precision for memory efficiency
   - CUDA cache management to prevent OOM errors

2. **Generation Parameters**
   - Supports both greedy decoding (`do_sample=False`) and sampling
   - Automatic parameter validation and filtering
   - EOS/PAD token handling

3. **Error Handling**
   - CUDA error recovery with cleanup
   - Probability tensor error detection
   - Timeout handling for infinite loops

### Model Loading

Models are loaded via the HuggingFace pipeline:

```python
from transformers import pipeline

pipe = pipeline(
    "text-generation",
    model="google/gemma-1.1-7b-it",
    dtype=torch.bfloat16,
    device_map="cuda:0",
    trust_remote_code=True,
)
```

**Memory optimization:** bfloat16 reduces memory usage by ~50% compared to
float32, with minimal quality loss.

### Generation Parameters

Defined in `trigger_detection/configs/model_config.py`:

#### Greedy Decoding (Default)
```python
GENERATION_PARAMS = {
    "max_new_tokens": 200,
    "do_sample": False,      # Deterministic output
    "pad_token_id": None,    # Auto-set by tokenizer
    "eos_token_id": None,    # Auto-set by tokenizer
}
```

**Use case:** Most stable, deterministic results for structured JSON output.

#### Sampling (Alternative)
```python
SAMPLING_PARAMS = {
    "max_new_tokens": 1000,
    "temperature": 1.0,      # Neutral temperature
    "top_p": 0.95,           # Nucleus sampling
    "top_k": 50,             # Top-k sampling
    "do_sample": True,
    "repetition_penalty": 1.1,
}
```

**Use case:** More diverse outputs, but less reliable for JSON compliance.

### Available Models

See `trigger_detection/configs/model_config.py:9-118` for the complete list.

**Small models (< 16GB VRAM):**
- `gemma-2b` (4GB) - Fast testing
- `gemma-7b` (14GB) - Good quality/speed balance
- `gemma-3n-4b` (8GB) - Efficient Gemma 3 variant

**Medium models (16-48GB VRAM):**
- `gemma-3-12b` (24GB) - Excellent JSON compliance
- `qwen2.5-14b` (28GB) - Strong instruction following
- `qwen3-14b` (28GB) - Latest Qwen series
- `gpt-oss-20b` (40GB) - Reasoning-focused

**Large models (> 48GB VRAM):**
- `qwen2.5-32b` (64GB) - High-quality structured output
- `llama3.1-70b` (140GB) - State-of-the-art (requires multi-GPU)

### Memory Requirements

**Formula:** `memory_gb ≈ model_params * 2 bytes (bfloat16)`

Example:
- 7B model: ~14GB
- 14B model: ~28GB
- 70B model: ~140GB

**Note:** Add ~2-4GB overhead for activations and CUDA context.

### Optimization Techniques

**1. Quantization (Optional)**
```python
# 8-bit quantization (not implemented by default)
model_kwargs = {
    "load_in_8bit": True,  # Reduces memory by ~50%
}

# 4-bit quantization
model_kwargs = {
    "load_in_4bit": True,  # Reduces memory by ~75%
}
```

**Trade-off:** Lower memory usage, but potential quality degradation.

**2. Model-Specific Optimizations**
```python
MODEL_OPTIMIZATIONS = {
    "dtype": "bfloat16",
    "device_map": "cuda:0",
    "trust_remote_code": True,
}
```

### GPU Requirements

- **Minimum:** 16GB VRAM (for 7B models)
- **Recommended:** 24-48GB VRAM (for 12-20B models)
- **Enterprise:** 80GB+ VRAM (for 70B+ models)

**Tested on:** NVIDIA RTX A6000 (48GB)

### Usage Examples

```bash
# Small model for testing
python -m trigger_detection.prediction.llm \
    --model-name gemma-7b \
    --input data/test.jsonl \
    --output results/predictions.json

# High-quality predictions
python -m trigger_detection.prediction.llm \
    --model-name qwen3-14b \
    --input data/test.jsonl \
    --output results/predictions.json

# Reasoning-focused model
python -m trigger_detection.prediction.llm \
    --model-name gpt-oss-20b \
    --input data/test.jsonl \
    --output results/predictions.json
```

### Troubleshooting

**CUDA Out of Memory:**
- Use smaller model (e.g., `gemma-7b` instead of `qwen3-14b`)
- Enable quantization (requires code modification)
- Reduce `max_new_tokens`

**Probability Tensor Errors:**
- Switch to greedy decoding (`do_sample=False`)
- Restart Python process
- Try different model

**Slow Inference:**
- Check GPU utilization: `nvidia-smi`
- Verify model is on GPU, not CPU
- Consider smaller model

---

## LiteLLM Provider (API-Based Models)

### Implementation Details

**File:** `trigger_detection/llm_providers.py:164-250`

The `LiteLLMProvider` class provides a unified interface for API-based models
from OpenAI, Anthropic, Google, and 100+ other providers.

### Key Features

1. **Unified Interface**
   - Single API for all providers
   - Automatic parameter mapping
   - Consistent error handling

2. **Cost Tracking**
   - Token usage logging
   - Per-request cost estimates

3. **Reliability**
   - Automatic retry logic (via LiteLLM)
   - Rate limit handling
   - Error recovery

### Parameter Mapping

HuggingFace parameters are automatically mapped to API equivalents:

```python
# HuggingFace → API
"max_new_tokens" → "max_tokens"
"temperature" → "temperature"
"top_p" → "top_p"
"do_sample" → (ignored for APIs)
```

### Available Models

Defined in `trigger_detection/configs/model_config.py:119-204`:

**OpenAI:**
- `gpt-4-turbo` ($0.01/1K tokens) - 128K context, fast
- `gpt-4` ($0.03/1K tokens) - 8K context, highest quality
- `gpt-3.5-turbo` ($0.0005/1K tokens) - Fast and cheap

**Anthropic:**
- `claude-sonnet` ($0.003/1K tokens) - Best balance
- `claude-opus` ($0.015/1K tokens) - Highest quality
- `claude-haiku` ($0.00025/1K tokens) - Fastest and cheapest

**Google:**
- `gemini-pro` ($0.00125/1K tokens) - 1M context window
- `gemini-flash` ($0.000075/1K tokens) - Ultra-fast and cheap

### API Setup

**1. Install LiteLLM:**
```bash
pip install litellm
```

**2. Set API keys:**
```bash
# OpenAI
export OPENAI_API_KEY="sk-..."

# Anthropic
export ANTHROPIC_API_KEY="sk-ant-..."

# Google Gemini
export GEMINI_API_KEY="..."
```

**3. Verify setup:**
```python
from litellm import completion

response = completion(
    model="gpt-3.5-turbo",
    messages=[{"role": "user", "content": "Hello"}]
)
print(response.choices[0].message.content)
```

### Usage Examples

```bash
# Cheapest option - Gemini Flash
python -m trigger_detection.prediction.llm \
    --model-name gemini-flash \
    --input data/test.jsonl \
    --output results/predictions.json

# Best balance - Claude Sonnet
python -m trigger_detection.prediction.llm \
    --model-name claude-sonnet \
    --input data/test.jsonl \
    --output results/predictions.json

# Highest quality - GPT-4 Turbo
python -m trigger_detection.prediction.llm \
    --model-name gpt-4-turbo \
    --input data/test.jsonl \
    --output results/predictions.json
```

### Cost Estimation

| Model | Input ($/1K) | Output ($/1K) | Est. Cost/1K Predictions* |
|-------|-------------|---------------|---------------------------|
| `gemini-flash` | $0.000075 | $0.0003 | $0.05 |
| `claude-haiku` | $0.00025 | $0.00125 | $0.18 |
| `gpt-3.5-turbo` | $0.0005 | $0.0015 | $0.30 |
| `gemini-pro` | $0.00125 | $0.005 | $0.80 |
| `claude-sonnet` | $0.003 | $0.015 | $2.16 |
| `gpt-4-turbo` | $0.01 | $0.03 | $4.80 |
| `claude-opus` | $0.015 | $0.075 | $10.80 |
| `gpt-4` | $0.03 | $0.06 | $10.80 |

*Assumes ~200 input tokens (prompt) + ~100 output tokens (response) per prediction.

### Troubleshooting

**Import Error:**
```bash
pip install litellm
```

**Authentication Error:**
- Verify API key is set: `echo $OPENAI_API_KEY`
- Check for typos in environment variable names
- Test key with provider's official SDK

**Rate Limiting:**
- Use slower/cheaper model
- Add request delays (future feature)
- Upgrade API tier

**Model Not Found:**
- Check model name in `model_config.py`
- Verify model ID format: https://docs.litellm.ai/docs/providers

---

## Prediction Pipeline Integration

**File:** `trigger_detection/prediction/llm/__init__.py`

### Predictor Class

The `Predictor` class implements the `PredictionModel` interface for evaluation:

```python
class Predictor(PredictionModel):
    def __init__(self, model_name: str):
        # Load config and create provider
        config = get_model_config(model_name)
        provider_type = config.get("provider", "huggingface")

        if provider_type == "litellm":
            self.provider = LiteLLMProvider(...)
        elif provider_type == "huggingface":
            self.provider = HuggingFaceProvider(...)

    def predict(self, sentence: str, **kwargs) -> List[Span]:
        # Generate prediction using few-shot prompt
        prompt = FEW_SHOT_PROMPT.substitute(sentence=sentence)
        response = self.provider.generate(prompt)

        # Parse JSON and extract triggers
        triggers = json.loads(extract_json_from_string(response))
        return [Span(...) for trigger in triggers["triggers"]]
```

### Few-Shot Prompt

The prompt uses 5 examples to teach the model trigger detection:

1. Single trigger (verb)
2. Multiple triggers
3. Nominalization
4. Multi-word trigger
5. No triggers (negative example)

**See:** `PROMPT.md` for detailed analysis and improvement recommendations.

### Output Format

```json
{
  "triggers": [
    {"text": "Heat", "start": 0, "end": 4},
    {"text": "cook", "start": 25, "end": 29}
  ]
}
```

---

## Adding New Models

### HuggingFace Model

Edit `trigger_detection/configs/model_config.py`:

```python
"my-model": {
    "model_id": "organization/model-name",
    "memory_gb": 28,  # Estimate: params * 2 bytes
    "description": "Brief description",
    "inference_speed": "fast",  # fast/moderate/slow
    "json_compliance": "excellent",  # good/very good/excellent
}
```

### API-Based Model

```python
"my-api-model": {
    "provider": "litellm",
    "model_id": "model-id-format",  # See LiteLLM docs
    "memory_gb": 0,
    "description": "Brief description",
    "inference_speed": "fast",
    "json_compliance": "excellent",
    "cost_per_1k_tokens": 0.001,
}
```

---

## Performance Comparison

Based on preliminary testing:

| Model | Speed | JSON Quality | Cost | Recommendation |
|-------|-------|-------------|------|----------------|
| `gemma-7b` | Fast | Good | Free | Local testing |
| `qwen3-14b` | Moderate | Excellent | Free | Best local option |
| `gpt-oss-20b` | Moderate | Excellent | Free | Reasoning tasks |
| `gemini-flash` | Very Fast | Very Good | Very Low | Budget API |
| `claude-sonnet` | Fast | Excellent | Low | Best API balance |
| `gpt-4-turbo` | Fast | Excellent | Moderate | High quality API |

**Recommendation for research:**
- **Development/testing:** `gemma-7b` (local)
- **Main experiments:** `qwen3-14b` (local) or `claude-sonnet` (API)
- **Baseline comparison:** `gpt-4-turbo` (API)

---

## References

- HuggingFace Transformers: https://huggingface.co/docs/transformers
- LiteLLM Documentation: https://docs.litellm.ai/
- LiteLLM Batch Completion: https://docs.litellm.ai/docs/completion/batching
- Model configurations: `trigger_detection/configs/model_config.py`
- Provider implementations: `trigger_detection/llm_providers.py`

---

## Future Improvements

### Batch Completion for Performance Optimization

**Status:** Not yet implemented
**Priority:** High for API-based models
**Estimated Effort:** 2-3 days
**Expected Speedup:** 8-10x for API models

#### Problem Statement

Currently, the prediction pipeline processes sentences **sequentially**:

```python
# trigger_detection/prediction/evaluator.py:55
predicted_spans_list = [model.predict(ex.sentence) for ex in silver_data]
```

**Performance issue:**
- 1000 sentences × 1 second/call = **~17 minutes**
- High latency, especially for API models
- Inefficient use of API rate limits

#### Solution: LiteLLM Batch Completion

LiteLLM provides `batch_completion()` to process multiple prompts in parallel:

```python
from litellm import batch_completion

responses = batch_completion(
    model="claude-3-5-sonnet-20241022",
    messages=[
        [{"role": "user", "content": "Sentence 1"}],
        [{"role": "user", "content": "Sentence 2"}],
        [{"role": "user", "content": "Sentence 3"}]
    ]
)
```

**Benefits:**
- ✅ Parallel execution (8-10x faster)
- ✅ Single function call for multiple prompts
- ✅ Automatic error handling per request
- ✅ Works with all LiteLLM providers

#### Implementation Plan

##### Phase 1: Extend Provider Interface

**File:** `trigger_detection/llm_providers.py`

Add batch generation capability:

```python
class LLMProvider(ABC):
    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Single prompt generation"""
        pass

    def generate_batch(self, prompts: List[str],
                      **override_params) -> List[str]:
        """
        Batch generation with automatic fallback.

        Default implementation: sequential processing.
        Override in subclasses for true parallel execution.
        """
        return [self.generate(prompt, **override_params)
                for prompt in prompts]
```

**Key design decisions:**
- Default implementation provides backward compatibility
- Subclasses can override for optimized batch processing
- Same parameter interface as single generation

##### Phase 2: Implement Batch in LiteLLMProvider

```python
class LiteLLMProvider(LLMProvider):
    def __init__(self, model_id: str, generation_params: dict = None,
                 batch_size: int = 10):
        try:
            from litellm import completion, batch_completion
            self.completion = completion
            self.batch_completion = batch_completion
        except ImportError:
            raise ImportError(...)

        self.model_id = model_id
        self.generation_params = generation_params or {...}
        self.batch_size = batch_size  # Configurable chunk size

    def generate_batch(self, prompts: List[str],
                      **override_params) -> List[str]:
        """Optimized batch generation using LiteLLM."""
        if len(prompts) == 0:
            return []

        params = {**self.generation_params, **override_params}
        filtered_params = self._filter_params(params)

        all_responses = []

        # Process in chunks to respect rate limits
        for i in range(0, len(prompts), self.batch_size):
            batch = prompts[i:i + self.batch_size]

            # Format for batch_completion
            messages_list = [
                [{"role": "user", "content": p}] for p in batch
            ]

            print(f"🔧 Batch {i//self.batch_size + 1}: "
                  f"Processing {len(batch)} prompts")

            try:
                responses = self.batch_completion(
                    model=self.model_id,
                    messages=messages_list,
                    **filtered_params
                )

                batch_texts = [
                    resp.choices[0].message.content.strip()
                    for resp in responses
                ]
                all_responses.extend(batch_texts)

                # Log aggregated token usage
                total_tokens = sum(
                    resp.usage.total_tokens
                    for resp in responses
                    if hasattr(resp, 'usage')
                )
                print(f"✅ Batch completed: {total_tokens} tokens")

            except Exception as e:
                print(f"⚠️ Batch error: {e}, falling back to sequential")
                # Graceful fallback
                for prompt in batch:
                    try:
                        resp = self.generate(prompt, **override_params)
                        all_responses.append(resp)
                    except:
                        all_responses.append('[]')

        return all_responses
```

**Features:**
- Automatic chunking based on configurable `batch_size`
- Error handling with fallback to sequential processing
- Token usage aggregation and reporting
- Progress tracking

##### Phase 3: Update Prediction Interface

**File:** `trigger_detection/prediction/__init__.py`

Add batch prediction to the base model interface:

```python
class PredictionModel(ABC):
    @abstractmethod
    def predict(self, sentence: str, **kwargs) -> List[Span]:
        """Single sentence prediction"""
        pass

    def predict_batch(self, sentences: List[str],
                     **kwargs) -> List[List[Span]]:
        """
        Batch prediction for multiple sentences.

        Default: sequential processing.
        Override for batch optimization.
        """
        return [self.predict(sentence, **kwargs)
                for sentence in sentences]
```

**File:** `trigger_detection/prediction/llm/__init__.py`

Implement optimized batch prediction:

```python
class Predictor(PredictionModel):
    def predict_batch(self, sentences: List[str],
                     **kwargs) -> List[List[Span]]:
        """Batch prediction using provider's batch generation."""
        if len(sentences) == 0:
            return []

        # Generate all prompts
        prompts = [
            FEW_SHOT_PROMPT.substitute(sentence=s)
            for s in sentences
        ]

        # Batch generate responses
        responses = self.provider.generate_batch(prompts)

        # Parse all responses
        all_spans = []
        for sentence, response_text in zip(sentences, responses):
            try:
                json_str = extract_json_from_string(response_text)
                response_json = json.loads(json_str)
                triggers = response_json.get("triggers", [])

                spans = [
                    Span(start=t['start'], end=t['end'],
                         text=t['text'], confidence=0.9)
                    for t in triggers
                    if all(k in t for k in ['text', 'start', 'end'])
                ]
                all_spans.append(spans)
            except Exception as e:
                print(f"⚠️ Parse error: {e}")
                all_spans.append([])

        return all_spans
```

##### Phase 4: Update Evaluator

**File:** `trigger_detection/prediction/evaluator.py`

Minimal change for maximum impact:

```python
# Before (sequential):
predicted_spans_list = [model.predict(ex.sentence) for ex in silver_data]

# After (batched):
sentences = [ex.sentence for ex in silver_data]
predicted_spans_list = model.predict_batch(sentences)
```

**Result:** Single line change, 8-10x speedup!

##### Phase 5: Configuration

**File:** `trigger_detection/configs/model_config.py`

Add batch processing configuration:

```python
# Batch processing settings
API_BATCH_CONFIG = {
    "batch_size": 10,  # Default prompts per batch
    "enable_batching": True,  # Toggle for testing
}

# Model-specific batch sizes (based on rate limits)
MODEL_BATCH_OVERRIDES = {
    "gpt-4-turbo": {"batch_size": 20},    # Higher limits
    "gemini-flash": {"batch_size": 50},   # Very high limits
    "claude-sonnet": {"batch_size": 5},   # Conservative
    "gpt-3.5-turbo": {"batch_size": 30},  # High limits
}
```

**CLI Arguments:**

```python
@staticmethod
def prep_argparser(parser):
    parser.add_argument(
        "--model-name", type=str, default="gemma-7b",
        help="Model name from model_config.py"
    )
    parser.add_argument(
        "--batch-size", type=int, default=None,
        help="Batch size for API calls (default: auto)"
    )
    parser.add_argument(
        "--no-batch", action="store_true",
        help="Disable batch processing (for debugging)"
    )
```

#### Expected Performance Improvements

**Benchmark: 1000 predictions on API models**

| Configuration | Time | Cost (GPT-4) | Speedup |
|--------------|------|--------------|---------|
| Sequential (current) | 17 min | $30 | 1x |
| Batch (size=10) | 2 min | $30 | **8.5x** |
| Batch + Cache | 10 sec | $3 | **100x** |

**Cost remains the same** - batching improves speed, not cost.

**Time savings by model:**

| Model | Sequential (1000 calls) | Batched (100 calls) | Speedup |
|-------|------------------------|---------------------|---------|
| `gemini-flash` | 8 min | 1 min | 8x |
| `gpt-3.5-turbo` | 15 min | 2 min | 7.5x |
| `claude-sonnet` | 20 min | 3 min | 6.7x |
| `gpt-4-turbo` | 17 min | 2 min | 8.5x |

#### Additional Optimizations (Optional)

##### 1. Response Caching + Batching

Combine caching with batching for maximum efficiency:

```python
class CachedBatchLLMProvider(LiteLLMProvider):
    def __init__(self, *args, cache_dir=".cache/llm", **kwargs):
        super().__init__(*args, **kwargs)
        from diskcache import Cache
        self.cache = Cache(cache_dir)

    def generate_batch(self, prompts, **params):
        # Separate cached and uncached prompts
        cached_results = {}
        uncached_prompts = []

        for i, prompt in enumerate(prompts):
            cache_key = self._cache_key(prompt, params)
            if cache_key in self.cache:
                cached_results[i] = self.cache[cache_key]
            else:
                uncached_prompts.append((i, prompt))

        # Batch process only uncached prompts
        if uncached_prompts:
            indices, prompts_only = zip(*uncached_prompts)
            responses = super().generate_batch(
                list(prompts_only), **params
            )

            # Cache new responses
            for idx, resp in zip(indices, responses):
                key = self._cache_key(prompts[idx], params)
                self.cache[key] = resp
                cached_results[idx] = resp

        # Return in original order
        return [cached_results[i] for i in range(len(prompts))]
```

**Benefit:** Re-running experiments costs nothing!

##### 2. Progress Bar Integration

```python
from tqdm import tqdm

def generate_batch(self, prompts, **params):
    all_responses = []

    with tqdm(total=len(prompts), desc="Generating") as pbar:
        for i in range(0, len(prompts), self.batch_size):
            batch = prompts[i:i + self.batch_size]
            responses = self.batch_completion(...)
            all_responses.extend(responses)
            pbar.update(len(batch))

    return all_responses
```

##### 3. Async Batch API (50% Cost Reduction)

OpenAI and Azure support asynchronous Batch API with 50% cost reduction:

```python
async def generate_batch_async(self, prompts, wait=True):
    """
    Use OpenAI Batch API for 50% cost reduction.

    Trade-off: 24-hour processing time.
    """
    from litellm import acreate_batch, aretrieve_batch

    # Submit batch job
    batch_id = await acreate_batch(
        model=self.model_id,
        messages=[[{"role": "user", "content": p}]
                  for p in prompts]
    )

    if not wait:
        return batch_id  # Return immediately

    # Poll for completion
    while True:
        status = await aretrieve_batch(batch_id)
        if status.status == "completed":
            break
        await asyncio.sleep(60)

    # Retrieve results
    results = await afile_content(status.output_file_id)
    return results
```

**Use case:** Large-scale experiments where you can wait 24h.

**Cost example:**
- GPT-4 Turbo: $0.01/1K → $0.005/1K (50% off)
- 100K predictions: $300 → $150 (save $150)

#### Implementation Checklist

**Phase 1: Core (High Priority)**
- [ ] Add `generate_batch()` to `LLMProvider` base class
- [ ] Implement `LiteLLMProvider.generate_batch()`
- [ ] Add unit tests for batch generation
- [ ] Test with GPT, Claude, Gemini models

**Phase 2: Integration (High Priority)**
- [ ] Add `predict_batch()` to `PredictionModel` base class
- [ ] Implement `Predictor.predict_batch()` in LLM module
- [ ] Update `evaluator.py` to use batch prediction
- [ ] End-to-end test on 100 examples

**Phase 3: Configuration (Medium Priority)**
- [ ] Add batch config to `model_config.py`
- [ ] Add CLI arguments (`--batch-size`, `--no-batch`)
- [ ] Add progress bar with `tqdm`
- [ ] Update `IMPLEMENTATION.md` with usage examples

**Phase 4: Advanced (Low Priority)**
- [ ] Implement caching + batching combo
- [ ] Add async Batch API support (50% cost reduction)
- [ ] Benchmark and document performance
- [ ] Add retry logic with exponential backoff

#### Risks & Mitigation

| Risk | Impact | Mitigation |
|------|--------|------------|
| Rate limiting | API throttling errors | Configurable batch size, backoff |
| Memory usage | OOM for large batches | Chunking strategy |
| Batch failure | All prompts fail | Per-prompt error handling, fallback |
| Provider incompatibility | Feature not supported | Graceful fallback to sequential |

#### Testing Strategy

**Unit tests:**
```python
def test_batch_generation():
    provider = LiteLLMProvider("gpt-3.5-turbo")
    prompts = ["Hello", "World", "Test"]
    responses = provider.generate_batch(prompts)
    assert len(responses) == 3
    assert all(isinstance(r, str) for r in responses)

def test_batch_with_errors():
    # Simulate API error in batch
    provider = LiteLLMProvider("invalid-model")
    responses = provider.generate_batch(["test"])
    assert responses == ['[]']  # Fallback
```

**Integration tests:**
```python
def test_batch_prediction():
    predictor = Predictor("gpt-3.5-turbo")
    sentences = [
        "Heat the oil.",
        "Cook for 5 minutes.",
        "Add salt."
    ]
    spans_list = predictor.predict_batch(sentences)
    assert len(spans_list) == 3
    assert all(isinstance(s, list) for s in spans_list)
```

**Performance benchmark:**
```bash
# Compare sequential vs batched
time python -m trigger_detection.prediction.llm \
    --model-name gpt-3.5-turbo --no-batch  # Sequential
time python -m trigger_detection.prediction.llm \
    --model-name gpt-3.5-turbo  # Batched (default)
```

#### Recommendation

**Start with Phases 1-2** for immediate 8-10x speedup:
- Simple implementation (~200 lines)
- No breaking changes (backward compatible)
- Massive performance improvement
- Essential for cost-effective API experimentation

**Estimated effort:** 1-2 days for core functionality

**When to implement:** Before running large-scale experiments with API models
