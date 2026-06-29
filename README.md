# Love Island USA Post Classification

A text classification project that categorizes Reddit posts from r/LoveIslandUSA into three discussion categories. The goal is to understand what fans talk about and measure how well automated classification can handle overlapping, nuanced content.

## Community & Motivation

**Community:** r/LoveIslandUSA

Love Island USA is a popular reality TV show with an active fan community on Reddit. This subreddit provides fresh, relevant examples of naturalistic discussion about the show. The three-label taxonomy captures distinct conversation types: character-focused discussion, relationship-focused discussion, and audience reactions to production decisions. Classifying these categories reveals what fans prioritize and how well models can distinguish between overlapping sentiment domains.

## Label Taxonomy

### Contestants
**Definition:** Discussion about individual islanders' personalities, behavior, and character traits.

**Examples:**
- "I can't stand Huda anymore"
- "Amaya seems like one of the most genuine people in the villa"

### Couples
**Definition:** Discussion of romantic pairings, breakups, love triangles, and relationship dynamics.

**Examples:**
- "Nic and Cierra have the strongest connection right now"
- "I don't see Leah and Rob lasting after the show"

### Fan Reactions
**Definition:** Predictions, reactions to producer decisions, editing, and voting commentary.

**Examples:**
- "The producers are clearly giving him a favorable edit"
- "I think this couple is winning the season if they make it to the finale"

## Data Collection & Labeling

### Data Source
Examples were collected from posts and comments in r/LoveIslandUSA by sampling recent discussion threads to capture a variety of topics.

### Label Distribution
- **Fan Reactions:** 103 examples (51%)
- **Contestants:** 71 examples (36%)
- **Couples:** 27 examples (13%)
- **Total:** 201 manually labeled examples

The dataset is imbalanced, with Fan Reactions overrepresented. This imbalance impacted fine-tuning performance (see Evaluation).

### Labeling Process
All examples were manually labeled by the researcher without automated pre-labeling. This ensures high-quality gold labels but limits dataset size due to human effort constraints.

### Difficult-to-Label Examples

**1. "SEAN AND THE POLICE DEPARTMENT" → Contestants**
- **Challenge:** Cryptic title lacking explicit character discussion or relationship context
- **Decision:** Classified as Contestants because the post discusses a specific islander (Sean) and his storyline/actions, treating the unusual phrasing as referential to character
- **Learning:** Very short or cryptic posts are inherently ambiguous without full thread context

**2. "How Bryce was moving in yesterday's episode" → Contestants**
- **Challenge:** Could reference behavior (Contestants), relationship dynamics (Couples), or audience reaction to editing (Fan Reactions)
- **Decision:** Classified as Contestants because "moving" is interpreted as behavioral/character assessment
- **Learning:** Verb ambiguity (moving = behaving vs. moving = progressing in relationship) requires show knowledge to resolve

**3. "S8 Cinderella and Prince Charming" → Couples**
- **Challenge:** Could be metaphorical character commentary or relationship framing
- **Decision:** Classified as Couples because the post metaphorically describes a romantic pairing/dynamic
- **Learning:** Metaphorical language blurs character and relationship categories; fairy tale analogies typically indicate romantic interest

## Fine-Tuning Approach

### Base Model
`distilbert-base-uncased` — A lightweight, efficient transformer model that balances performance with computational constraints. DistilBERT is 40% smaller than BERT with 60% of its parameters while retaining 97% of its performance.

### Training Setup
- **Optimizer:** AdamW
- **Epochs:** 3 (limited to prevent overfitting on 200 examples)
- **Learning Rate:** 2e-5 (standard for transformer fine-tuning)
- **Batch Size:** 16 (fits T4 GPU comfortably)
- **Warmup Steps:** 50
- **Eval Strategy:** Per-epoch evaluation

### Key Hyperparameter Decision: Class Weighting
The initial training collapsed into always predicting "Fan Reactions" due to severe class imbalance (51% of training data). To address this, we implemented class weighting inversely proportional to class frequency:
- Contestants weight: ~1.4x
- Couples weight: ~3.7x
- Fan Reactions weight: ~0.97x

This forces the model to penalize misclassifications on minority classes during backpropagation, preventing the pathological "always predict majority class" behavior.

## Baseline: LLM Prompt Classification

### Baseline Approach
We established a baseline by using `llama-3.3-70b-versatile` via Groq API to classify examples using in-context learning without any fine-tuning.

### System Prompt

```
You are classifying posts from r/LoveIslandUSA.
Assign each post to exactly one of the following categories.

Contestants: Discussion about individual islanders' personalities, behavior, and character traits.
Example: "Amaya seems like one of the most genuine people in the villa"

Couples: Discussion of romantic pairings, breakups, love triangles, and relationship dynamics.
Example: "Nic and Cierra have the strongest connection right now"

Fan Reactions: Predictions, reactions to producer decisions, editing, and voting commentary.
Example: "The producers are clearly giving him a favorable edit"

Respond with ONLY the label name.
Do not explain your reasoning.

Valid labels:
Contestants
Couples
Fan Reactions
```

### Baseline Collection
The baseline was evaluated on 31 test examples (15% of the dataset, held out before training). The LLM classified each post independently with no fine-tuning on our domain.

## Evaluation Report

### Baseline Results (LLM without Fine-tuning)
- **Overall Accuracy:** 74.19%

**Per-Class Metrics:**
| Label | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| Contestants | 0.59 | 0.91 | 0.72 |
| Couples | 0.50 | 0.50 | 0.50 |
| Fan Reactions | 0.92 | 0.69 | 0.79 |

**Key Finding:** The baseline achieves reasonable overall accuracy but shows extreme per-class variability. It over-predicts Contestants (high recall, low precision), under-predicts Couples (balanced but low scores), and achieves best performance on Fan Reactions.

### Fine-Tuned Model Results (DistilBERT)
- **Overall Accuracy:** 51.61%

**Confusion Matrix (Test Set, n=31):**

| True Label | Contestants Pred | Couples Pred | Fan Reactions Pred |
|------------|------------------|---------------|--------------------|
| Contestants | 0 | 0 | 11 |
| Couples | 0 | 0 | 4 |
| Fan Reactions | 0 | 0 | 16 |

**Interpretation:** The fine-tuned model completely collapsed into always predicting "Fan Reactions." This represents a catastrophic failure despite class weighting implementation. The model achieved 51.61% accuracy purely from being right on the majority class.

### Model Comparison
| Metric | Baseline (LLM) | Fine-Tuned (DistilBERT) |
|--------|-------|---------|
| Overall Accuracy | 74.19% | 51.61% |
| Improvement | — | -22.58% |

**Critical Finding:** Fine-tuning degraded performance compared to the baseline LLM. This indicates:
1. The fine-tuned model overfit to the training distribution or collapsed due to class imbalance
2. The baseline LLM's zero-shot capability on this domain outperforms supervised learning with limited data
3. The 200-example dataset may be too small for effective DistilBERT fine-tuning on this nuanced task

### Analysis of Wrong Predictions (Fine-Tuned Model)

**Wrong Prediction #1: Predicted "Fan Reactions," True Label "Contestants"**
- **Text:** "How Bryce was moving in yesterday's episode"
- **Analysis:** The fine-tuned model predicted Fan Reactions, likely because the language about "episode" and "yesterday" triggered associations with broadcast commentary. The model failed to recognize "moving" as character description (Bryce's behavior) rather than narrative progression.
- **Root Cause:** Class collapse — the model predicts Fan Reactions regardless of content, making all errors in this category.

**Wrong Prediction #2: Predicted "Fan Reactions," True Label "Couples"**
- **Text:** "S8 Cinderella and Prince Charming"
- **Analysis:** The model predicted Fan Reactions, missing the metaphorical pairing language. A correct classifier would recognize the fairy tale analogy as framing a relationship (Couples), but the collapsed model treats all ambiguous cases as Fan Reactions.
- **Root Cause:** Loss of discriminative ability due to class imbalance despite weighting.

**Wrong Prediction #3: Predicted "Fan Reactions," True Label "Contestants"**
- **Text:** "SEAN AND THE POLICE DEPARTMENT"
- **Analysis:** This cryptic title likely triggered Fan Reactions due to its unusual structure (possibly a meme reference or internal joke). A functioning model would need show context to classify correctly; the collapsed model simply defaults to the majority class.
- **Root Cause:** The model learned no meaningful features for distinction and relies entirely on class prior.

### Sample Classifications Table

| Post | True Label | Predicted Label | Confidence | Correct | Notes |
|------|-----------|-----------------|-----------|---------|-------|
| "Amaya seems like one of the most genuine people in the villa" | Contestants | Fan Reactions | — | ✗ | Model collapses; all predictions are Fan Reactions |
| "The producers are clearly giving him a favorable edit" | Fan Reactions | Fan Reactions | — | ✓ | Correct only because it matches collapsed behavior |
| "I don't see Leah and Rob lasting after the show" | Couples | Fan Reactions | — | ✗ | Clear Couples post misclassified |

## Reflection: What the Model Learned vs. Intended

### What We Intended
A fine-tuned classifier capable of distinguishing character-focused posts (Contestants), relationship-focused posts (Couples), and audience-reaction posts (Fan Reactions) based on subtle linguistic and contextual cues.

### What the Model Actually Learned
The model learned nothing meaningful about the task. It converged on a degenerate solution: always predict "Fan Reactions." While class weighting was implemented, it was insufficient to overcome the combination of:
1. Severe class imbalance (51% of training data is Fan Reactions)
2. Overlapping label definitions (all three categories discuss show content and can mix character, relationship, and audience aspects)
3. Small dataset size (201 total examples, ~160 in training set)
4. Limited pre-trained knowledge transfer (DistilBERT sees Reddit discussion as out-of-domain text)

### Why the Baseline Outperformed Fine-Tuning
The LLM baseline (llama-3.3-70b) achieved 74% accuracy because:
- It has seen Reddit discussions during pre-training
- It can leverage the explicit label definitions and examples in the prompt
- It doesn't overfit to small training distributions
- Its broader world knowledge helps with show-specific references

The fine-tuned DistilBERT had no such advantages and suffered from the dataset's imbalance and small size.

## Specification Reflection

### One Way the Spec Helped
The detailed label-taxonomy specification with edge-case examples (Contestants vs. Couples, Contestants vs. Fan Reactions, Couples vs. Fan Reactions) was invaluable. It forced explicit thinking about boundary cases during annotation, revealed that the three categories genuinely overlap, and provided a concrete shared understanding for debugging why the model struggled. Without this, the imbalance and overlap would have appeared as black-box failures.

### One Way Implementation Diverged from Spec
The spec planned for "fine-tuned model performance evaluation" on a held-out test set. Implementation revealed that fine-tuning was ineffective due to class imbalance and dataset size constraints. Rather than iterating on hyperparameter tuning (which the spec implicitly expected), the evidence suggests that the baseline LLM approach is better for this domain and dataset. The lesson: supervised fine-tuning isn't always the right choice for small, imbalanced, nuanced datasets—sometimes zero-shot LLMs are more appropriate.

## AI Tool Usage

### Instance 1: Prompt Engineering & Classification Testing
**What I directed the AI to do:**
I asked Claude to write a system prompt for the Groq LLM baseline that would classify Love Island posts into three categories. I specified the format requirement (output ONLY the label name) and provided example posts for each category based on the planning document.

**What I revised or overrode:**
The initial prompt I created was too verbose and had formatting issues (the model couldn't parse its outputs reliably). I worked with Claude to simplify it, remove extra instructions, and make the label format match exactly with LABEL_MAP keys. We discovered that capitalization and whitespace mismatches were causing 100% parse failures—Claude helped debug this by identifying that lowercased model output didn't match title-case LABEL_MAP keys.

### Instance 2: Failure Analysis & Pattern Identification
**What I directed the AI to do:**
I planned to use Claude API to perform failure analysis on misclassified examples—send Claude batches of wrong predictions grouped by error type (Contestants vs. Couples confusion, etc.) and ask it to identify patterns explaining why the model got them wrong.

**What I overrode:**
This analysis wasn't fully executed because the fine-tuned model's complete collapse (always predicting Fan Reactions) made pattern analysis unnecessary—there was only one pattern: total failure. Instead of using Claude for failure analysis, the patterns were obvious from the confusion matrix. The planned AI-assisted failure analysis would have been useful if the model had produced varied errors; with a degenerate classifier, manual inspection sufficed.

### Annotation Assistance Disclosure
**Human labeling was used for all 201 examples.** No automated pre-labeling via LLM was performed. All labels are manual judgments by the researcher, which ensures quality but limits dataset scale.

## Project Files

- `planning.md` — Detailed project specification, label definitions, and evaluation plan
- `scrape_reddit.py` — Script to collect posts from r/LoveIslandUSA using Reddit's JSON endpoint
- `love_island_posts.csv` — Full dataset: 201 manually labeled examples with post content and researcher labels
- `evaluation_results.json` — Baseline and fine-tuned model metrics
- `README.md` — This file

## Conclusion

This project demonstrates that not all classification tasks benefit from fine-tuning on small datasets. The baseline LLM (llama-3.3-70b with in-context learning) significantly outperformed a fine-tuned DistilBERT model, achieving 74% vs. 52% accuracy. The fine-tuned model failed catastrophically due to class imbalance, overlapping label definitions, and insufficient training data. Future work should explore:
1. **Balanced dataset collection** — oversample Couples and Contestants to match Fan Reactions
2. **Larger models** — try fine-tuning on BERT-base or larger models where transfer learning is more effective
3. **Ensemble approach** — combine LLM zero-shot baseline with fine-tuned model predictions
4. **Label refinement** — reduce overlap by making Contestants, Couples, and Fan Reactions more mutually exclusive
