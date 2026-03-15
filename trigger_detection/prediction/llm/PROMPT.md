# LLM Prompt Assessment for Event Trigger Detection

## Current Prompt Overview

The prompt in `__init__.py` uses a few-shot learning approach to guide LLMs in identifying event triggers with character offsets.

## Strengths

1. **Clear structure**: Well-organized with explicit instructions and JSON output format
2. **Good basic coverage**: Examples include:
   - Single triggers ("Heat")
   - Multiple triggers ("Add", "cook")
   - Nominalizations ("boiling")
   - Multi-word triggers ("Turn on")
   - Negative case (no triggers)
3. **Proper offset specification**: Character offsets are correctly demonstrated (0-indexed, exclusive end)

## Weaknesses & Gaps

### 1. Domain Bias
All examples are cooking-related. This may cause poor generalization if actual test data comes from different domains (news, academic texts, etc.). Consider adding diverse examples:
- News: "The company announced layoffs..."
- Academic: "The study revealed significant patterns..."
- Social: "They celebrated the victory..."

### 2. Vague Event Definition
"Event or action" is underspecified. The prompt doesn't clarify:
- What linguistic/semantic theory of events is being used (ACE? FrameNet? General?)
- Whether stative events count ("exists", "contains")
- Whether mental events count ("thinks", "believes")
- How to handle nominalizations systematically

### 3. Missing Edge Cases
- **Modal/auxiliary verbs**: "will take", "can help" - which part is the trigger?
- **Light verbs**: "take a walk", "make a decision" - "take"/"make" vs. full phrase?
- **Idiomatic expressions**: "kick the bucket" - literal vs. idiomatic interpretation?
- **Negated events**: "did not arrive" - is this still a trigger?
- **Overlapping/nested events**: None demonstrated

### 4. Multi-word Trigger Ambiguity
Only one multi-word example ("Turn on"). No guidance on:
- Phrasal verbs with objects: "turn [the oven] on" vs. "turn on [the oven]"
- Compound predicates: "start to cook" - one or two triggers?
- When to combine vs. split

### 5. No Confidence Scoring
The code defaults to `confidence=0.9`, but the prompt doesn't ask the LLM to provide confidence levels. This could be useful for filtering uncertain predictions.

## Recommendations

1. **Add domain-diverse examples** (2-3 from different domains)
2. **Include edge case examples**:
   - Light verbs
   - Modal constructions
   - More multi-word triggers
3. **Consider adding explicit guidelines**:
   ```
   - Only mark the main predicate, not auxiliaries
   - Include particles with phrasal verbs
   - Use conservative judgment for ambiguous cases
   ```
4. **Optional: Request confidence scores** in the JSON output
5. **Test on your actual data domains** to identify systematic errors

## Conclusion

The current prompt is **adequate for simple procedural text** but may need enhancement for robust performance across diverse domains and complex linguistic constructions.
