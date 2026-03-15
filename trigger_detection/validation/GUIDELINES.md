# Annotation Guidelines: Event Trigger Verification

## Overview

You will verify event trigger annotations in procedural text.
Each screen shows one entity and its state changes within a sentence.
A trigger word is pre-highlighted in green — your job is to verify or correct it.

## What is an Event Trigger?

The word (or short phrase) in the sentence that **causes** the described state changes for the given entity.

Examples:
- "Cut the tofu into cubes." → trigger for tofu's shape change: **Cut**
- "Pour the custard into a bowl." → trigger for custard's location change: **Pour**
- "Turn on the stove." → trigger for stove's state change: **Turn on** (phrasal verb)

## Your Three Options

### F — Confirm
The green-highlighted word correctly describes the cause of the listed changes.
Press **F** to confirm and advance.

### Click + F — Correct
The highlighted word is wrong.
Click the correct token(s) in the sentence, then press **F**.
- You may select multiple tokens for phrasal verbs (e.g., "hold down", "turn on").
- Press **Esc** to deselect all and start over.

### X — Trash
The unit is unannotatable. Use this when:
- the sentence is a negation or advice ("Do not...", "Resist the temptation to...")
- the entity or state changes are nonsensical
- there is no plausible trigger word in the sentence for this entity

## Edge Cases

### Two-step in one sentence
"Slice the onion and put it in the pan."
- If the entity is *onion* and changes are about shape → trigger is **Slice**
- If the entity is *onion* and changes are about location → trigger is **put**
- Judge by which changes are shown, not by the overall sentence

### Light verbs
"Bring the water to a boil."
- The semantic trigger is **boil** (the state change), not "bring" (the light verb)
- Select the word that best describes *what happens* to the entity

### Phrasal verbs
"Hold down the brake pedal."
- Select both **Hold** and **down** — the particle is part of the trigger

### No clear trigger
If the sentence describes a general state ("The paint is now dry") with no action word, **trash** the unit.

## Navigation

- **F**: confirm + advance
- **X**: trash + advance
- **D**: go back (without saving)
- **G**: go forward (without saving)
- **Esc**: deselect all tokens
- **Click**: toggle token selection

Your progress is auto-saved.
You can close the browser and resume later — the tool picks up where you left off.
