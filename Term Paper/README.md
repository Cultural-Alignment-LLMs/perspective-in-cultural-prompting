# Does Perspective Matter? In-Group vs. Out-Group Cultural Prompting of LLMs

Yuqin Huang and Haoyang Yang · NLP seminar term paper · Working outline

[Research proposal](../Proposal.pdf) · [Analysis and figures](../EXPERIMENT/analysis.ipynb) · [Survey sources](../README.md#human-survey-baseline)

[Detailed research notes](Research_Notes.md) include the estimates, country comparisons, sensitivity checks and discussion points behind this outline.

## Draft abstract

When asking language models about cultural values, should we ask them to answer as a local resident or predict how a resident would answer? We compare these two perspectives with a neutral prompt for Qwen2.5 and Llama 3.1 across eight countries. On a ten-measure cultural map, both cultural prompts reduce the average distance to survey populations. Across eight single-choice questions, predicting a resident’s answers yields the lowest mean Wasserstein distance for both models. Only for Llama does the interval for the direct comparison between perspectives exclude zero. The statistical evidence changes when we use KL divergence or omit F118 (homosexuality). The results suggest that perspective can matter, while leaving its effect uncertain across topics and metrics.

## 1. Introduction

Open with one survey question and two instructions. Asking a model to answer as an average person in Germany and asking it to predict that person’s answer refer to the same population. The instructions give the model different tasks. Our outcome is how closely the model’s answer probabilities match the population’s response shares.

- **RQ1. Does cultural prompting help?** Compare each cultural prompt with neutral. H1a predicts a smaller distance for in-group and H1b predicts a smaller distance for out-group.
- **RQ2. Is out-group closer than in-group?** The directional interpretation of H2 is exploratory because it followed inspection of the map and results.

We initially thought adopting a local identity might reduce reliance on stereotypes. Present this intuition separately from the two-sided H2 specified in the proposal.

## 2. Related work

Connect the cultural map and identity prompts in Tao et al. (2024) to the question of what a survey response from a language model measures. Use Dominguez-Olmedo et al. (2024) to introduce answer-order effects. Explain why this study varies the perspective instruction while holding the questions and option orders fixed. The [project references](../README.md#references) give the starting sources.

## 3. Data and methods

- **Design.** Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct each answer under 17 settings. Each model has one neutral setting shared across countries and two country-specific settings for each of Germany, Sweden, the USA, Japan, China, Brazil, India and Nigeria.
- **Model responses.** Normalize next-token probabilities over valid answer letters, map them back to their answer meanings and average across the same option orders in all conditions. Report the [prompt wording and counterbalancing scheme](../README.md#full-experiment).
- **Cultural map.** Use the eight expected answer scores plus the post-materialist and autonomy indices (Y002 and Y003). Explain how we recovered Tao et al.’s coordinate conversion from published score–coordinate pairs and checked it on 320 further pairs. Compare model points with the published human coordinates using Euclidean distance for description only.
- **Survey distributions.** For the eight single-choice questions, compute weighted valid-answer shares within each country and year, then average the available years equally. Document the [WVS and EVS releases](../README.md#sources-and-coverage), including the rounded early EVS counts for Germany and Sweden. The [reproduction script](../EXPERIMENT/build_human_distributions.py) checks all 368 option rows.
- **Inference.** For each model, country and question, measure each prompt’s distance to the same human distribution. Use normalized Wasserstein distance as the primary metric and KL(human ‖ model) as a robustness check. Compare with uniform guessing separately. Average paired differences across countries, then resample the eight questions with replacement 20,000 times, preserving all pairings. Report 95% percentile intervals.

## 4. Results

### 4.1 Where do the models fall on the cultural map?

**Figure 1 · Notebook §1.** Start with the map. Shorter lines indicate that prompted answers fall closer to the target population. In neutral, in-group and out-group order, mean map distances are 1.819, 0.947 and 0.889 for Qwen and 1.955, 1.139 and 0.898 for Llama. The USA is an exception where neutral is closest for both. Do these patterns also hold when we compare the full answer distributions?

### 4.2 RQ1. Does either prompt improve on neutral?

**Figure 2 · Notebook §2.** Compare countries first, then report the means below. Lower values indicate closer agreement with survey respondents.

| Mean normalized Wasserstein distance | Neutral | In-group | Out-group |
|---|---:|---:|---:|
| Qwen | 0.2874 | 0.2241 | 0.1991 |
| Llama | 0.2850 | 0.2249 | 0.1876 |

Both prompts improve on neutral on average. Only out-group has an interval entirely below zero for both models. The next comparison tests whether out-group also improves on in-group directly.

### 4.3 RQ2. Does out-group prompting also outperform in-group prompting?

We compute H2 as out-group distance minus in-group distance. A two-sided 95% interval entirely below zero supports the out-group advantage.

**Direct comparison.** Mean Wasserstein differences were −0.0373 for Llama (95% CI [−0.0798, −0.0023]) and −0.0250 for Qwen (95% CI [−0.0776, +0.0097]). Only Llama’s interval excluded zero.

### 4.4 Overall tests across both metrics

**Figure 3 · Notebook §3.** Show both metrics side by side. Each term below denotes a distance to the human distribution. Negative values favor the first prompt. The table gives the primary estimates and 95% intervals.

| Paired Wasserstein difference | Qwen | Llama |
|---|---:|---:|
| H1a · In-group − neutral | −0.063 [−0.147, +0.010] | −0.060 [−0.134, +0.014] |
| H1b · Out-group − neutral | −0.088 [−0.188, −0.002] | −0.097 [−0.200, −0.004] |
| H2 · Out-group − in-group | −0.025 [−0.078, +0.010] | −0.037 [−0.080, −0.002] |

All six KL intervals include zero in the main analysis. Several Wasserstein interval bounds lie close to zero.

### 4.5 Exploratory comparisons by question and country

**Figure 4 · Notebook §4.** Where is the advantage largest? For both models, the largest gap favors out-group on F118 (homosexuality). On the importance of God, both favor in-group. On abortion, the models favor different perspectives.

Without F118, the mean Wasserstein difference (out-group − in-group) moves from −0.0250 to −0.0010 for Qwen and from −0.0373 to −0.0194 for Llama. All twelve intervals then include zero. We selected F118 after inspecting the topic differences. The main tests retain every question.

**Figure 5 · Notebook §5.** The country panels show paired Wasserstein differences and unadjusted intervals for each comparison. Omitting any one country preserves the direction of the mean Wasserstein advantage for out-group over in-group. Removing China moves Qwen’s estimate to −0.0332, while removing Japan moves it to −0.0174. Removing Brazil moves Llama’s estimate to −0.0282. Llama’s interval includes zero when Brazil or Germany is omitted.

## 5. Discussion and limitations

Why might predicting a resident’s response yield a closer match to a population survey than answering as a resident? We initially expected an advantage for in-group prompting. Both models showed the opposite average pattern, but the evidence for Llama’s advantage weakened when we omitted F118. The difference in statistical significance across models alone cannot establish that perspective affects the two models differently.

Predicting how another person would respond may draw on generalizations that reflect some population-level tendencies. A generalization can also exaggerate a majority view and obscure variation within a country. The experiment measures agreement with survey distributions. It cannot establish whether the models used stereotypes or how accurately they represent individuals.

Discuss the small set of questions, two models, uneven survey years, the birthplace assumption in the prompts and the different human and model formats for Y003. The bootstrap captures variation across questions only. Leave systematic question omission and response diversity for future work.

## 6. Conclusion

Out-group prompting produced the closest average match under Wasserstein distance in both models. Evidence for an advantage over in-group prompting depended on the model, metric and question set. These results warrant reporting the perspective used when evaluating cultural alignment.

## Appendix and reproducibility

Include the exact prompts, [question wording](../EXPERIMENT/questions.json), option orders, [pilot checks](../TEST/02_check_pilot.ipynb) and the F118 and country sensitivity tables. Link the [Qwen](../EXPERIMENT/results/qwen/) and [Llama](../EXPERIMENT/results/llama/) outputs and the analysis notebook so readers can trace every figure to the saved probabilities.

Include the uniform benchmark from Appendix A of the notebook as a supplementary check.
