## Community
The community is r/LoveIslandUSA because it is a pretty popular reality TV show at the moment and will have some fresh, relevant examples for training. I also think it will just be interesting to observe what labels the posts can be categorized successfully under.

## Planning
### Labels
- Contestants: discussion about individual islanders: their personalities, behavior, etc.
    - Examples: "I can't stand Huda anymore", "Amaya seems like one of the most genuine people in the villa"
- Couples: romantic pairings, breakups, love triangles, etc.
    - Examples: "Nic and Cierra have the strongest connection right now", "I don't see Leah and Rob lasting after the show"
- Fan Reactions: predictions, reactions to producer decisions, editing, voting, etc.
    - Examples: "The producers are clearly giving him a favorable edit", "I think this couple is winning the season if they make it to the finale"

### Hard Edge Cases
The most common edge cases will probably be between different labels, as they tend to overlap a lot.

**Contestants vs. Couples:** Posts that discuss an islander's romantic behavior or relationship choices. For example, "Huda's been jumping from guy to guy too much this season" focuses on Huda as a person and her pattern of behavior, making it a Contestants label. However, "Huda and Marcus have no chemistry" focuses on the romantic pairing itself, making it a Couples label.

**Contestants vs. Fan Reactions:** Posts that discuss how an islander is being portrayed by producers or edited. For example, "Amaya's edit this season has been so unfair" focuses on production decisions, making it Fan Reactions, while "Amaya has been the most genuine person in the villa" is a direct assessment of her character, making it Contestants.

**Couples vs. Fan Reactions:** Posts that discuss a couple's relationship in the context of producer decisions or editing. For example, "I don't think Rob and Leah will last" is about the couple itself (Couples), while "The producers are clearly pushing Rob and Leah as endgame based on their confessional time" is about production's role in portraying the couple (Fan Reactions). 

### Data Collection Plan
Examples will be collected from posts and comments in r/LoveIslandUSA. Data will be gathered by sampling recent discussion threads to capture a variety of topics. The goal is to collect approximately 50 examples per label, resulting in a dataset of around 200 total examples across the four categories. If a label is somehow underrepresented after collecting 200 examples, additional targeted sampling will be performed.

### Evaluation Metrics
In addition to overall accuracy, I will examine per-class accuracy to determine whether the model performs consistently across all labels. I will also report precision, recall, and F1-score for each class, as these metrics provide a more detailed view of classification performance, especially if the dataset is imbalanced.

### Definition of Success


## AI Tool Plan
### Label Stress-Testing

**Couples vs. Fan Reactions:**
1. "If these two actually make it to the finale, I'll be shocked. The way the show keeps bringing in new islanders is a signal the producers don't see them lasting"
2. "I'm manifesting this couple—the editors keep giving them confessional moments together which definitely means production thinks they're endgame"

**Contestants vs. Fan Reactions:**
1. "Huda's been getting an unfair villain edit all season when really she's just straightforward. People hate confidence in women"

### Annotation Assistance

All examples were manually labeled by the researcher. No automated pre-labeling was used.

### Failure Analysis

**Tool:** Claude API (claude-opus-4-8 or claude-sonnet-4-6) for pattern analysis

**Process:**
1. Extract all wrong predictions (where model output ≠ human label)
2. Group by label pair (e.g., predicted Contestants but labeled Couples)
3. Send batches of failures to Claude with prompt: "These are misclassified examples. What patterns explain why the model got these wrong? Look for: ambiguous wording, overlapping definitions, missing context clues."

**Patterns to Look For:**
- **Contestants vs. Couples confusion:** Posts that discuss islander behavior within relationship context (e.g., "Huda's communication issues in her relationship")
- **Contestants vs. Fan Reactions confusion:** Posts that blend character assessment with edit commentary
- **Couples vs. Fan Reactions confusion:** Relationship predictions that cite producer decisions as evidence
- **Ambiguity in wording:** Short posts or slang that don't clearly signal which label applies
- **Missing context:** Posts that require knowledge of the show's narrative or ongoing storylines

**Verification Method:**
- Manually review ~10-15 examples from each pattern identified
- For each pattern, check: Does the AI's explanation match my understanding? Are there counter-examples?
- Document which patterns are genuinely ambiguous vs. which are prompt/definition issues
- Use findings to refine the classification prompt for future iterations

## Initial Hypothesis

The baseline performed best on contestants, achieving high recall (0.91), but its precision was lower (0.59), suggesting it tends to over-predict this class. It struggled most with couples, which had the lowest recall (0.50), meaning many couple-related posts were classified as another category. Fan reactions achieved the highest precision (0.92) but only moderate recall (0.69). My hypothesis is that the baseline frequently confuses couples with contestants or fan reactions because these categories share similar vocabulary (e.g., contestant names, relationship discussions, and audience opinions). Fine-tuning should help the model better distinguish these subtle contextual differences.

