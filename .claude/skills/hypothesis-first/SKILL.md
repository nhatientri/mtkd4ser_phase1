---
name: hypothesis-first
description: Before changing a model, training recipe, loss or data pipeline to test an idea, write a falsifiable hypothesis covering the observation that motivated it, the mechanism, a predicted effect size, whether that effect is detectable above noise, and evidence from papers that were actually searched and cited. Use at the start of every ML experiment, including each iteration of an automated experiment loop, and afterwards to record the outcome against the prediction.
---

# Hypothesis first

Project specifics (where the experiment log lives, metrics, noise levels, budgets) come from the repo's CLAUDE.md and docs. This skill gives the method.

An experiment with no written prediction can't fail, so it can't teach anything. Write the hypothesis before touching the code.

## Before the change
1. **Tried before?** Search the project's experiment log and results for the idea and close variants of it. If it was tried, say what happened, then either drop it or state what is different this time.
2. **Observation.** Say what in our own results motivated the idea: run ids, curve shapes (train–dev gap, still rising at the end, diverging), confusion-matrix cells, per-group gaps. If no observation is behind it, label the idea *speculative*.
3. **Mechanism.** In one or two sentences, explain why this change should fix that observation.
4. **Prediction.**
   - Primary metric: the direction and rough size of the change, e.g. "+1–2 pt dev recall".
   - Secondary signal: something that should also move if the mechanism is right, e.g. the train–dev gap shrinks or one class's recall rises. It separates "it worked for the stated reason" from luck.
   - Falsified if: the result that would show the idea is wrong.
5. **Detectable?** Compare the predicted effect with the noise: the baseline's seed-to-seed spread, and how much one eval example moves the metric. If the effect is smaller than the noise, plan more seeds or folds, or redesign the experiment. The `compare-results` skill has the method.
6. **Evidence.** Search with the tools available (paper search on Hugging Face or arXiv, web search). Keep it light: a few searches, 1–3 papers.
   - Read at least the abstract of every paper you cite, and link it. **Never cite from memory without finding the paper**: plausible-looking citations can be invented.
   - Note each paper's setting (dataset, model size, split type such as speaker-independent or not, compute) and how close it is to ours. A gain reported on a different kind of split or a much larger model may not carry over.
   - Label the idea:
     - **supported**: a close setting found the effect;
     - **analogous**: a related setting found it;
     - **exploratory**: nothing relevant found;
     - **contradicted**: a close setting found no effect, or harm.
   - Exploratory ideas still run. Label them and rank them below supported ideas. Don't block them and don't stop to ask.
7. **Record** the hypothesis in the project's experiment log before running:

   ```
   ### <run id> – <short idea>
   - Change: <one change only>
   - Observed: <what motivated it, with run ids>
   - Mechanism: <why it should help>
   - Prediction: <metric, direction, size>; secondary: <signal>
   - Falsified if: <result>
   - Detectable?: <predicted effect vs noise; seeds planned>
   - Evidence: <label> – <paper, year, link>: <finding>; setting <...>; similarity <high/medium/low>
   - Tried before: <run ids, or "no">
   ```

## After the run
8. Add to the same entry:
   - **Outcome vs prediction:** held, failed or partly held, with the numbers and the verdict from `compare-results`.
   - **Secondary signal:** did it move as predicted? If the metric improved but the signal didn't, the mechanism is unconfirmed even if the change is kept.
   - **Learned:** what this tells us, and what it suggests trying next. A surprise is a finding too.
