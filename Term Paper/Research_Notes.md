# Does Perspective Matter? Research findings and discussion notes

Yuqin Huang and Haoyang Yang · NLP seminar term paper

[Paper outline](README.md) · [Original analysis plan](../Proposal.pdf) · [Executed notebook](../EXPERIMENT/analysis.ipynb) · [Survey baseline](../README.md#human-survey-baseline)

## What we can conclude

Predicting how a resident would answer gave the closest average match to survey respondents under normalized Wasserstein distance for both models. The strongest comparison was **out-group versus neutral**. Both models improved in the planned eight-question analysis. The direct advantage over in-group was smaller, and only Llama’s interval excluded zero. That evidence weakened when we omitted F118 or changed the distance metric.

Three observations explain why the results can sound stronger or weaker depending on the analysis.

- Out-group beat neutral on average in **15 of 16** model–country combinations. Only **6 of 16** within-country intervals excluded zero in that direction.
- Out-group beat in-group on average in **13 of 16** combinations. Only **3 of 16** within-country intervals excluded zero.
- For a fixed questionnaire, resampling countries produced narrower intervals. All six overall Wasserstein contrasts favored the expected direction under that procedure. These are exploratory results for the selected countries.

The same eight countries appear under both models. The 16 combinations are useful descriptive counts and share data. They cannot serve as 16 independent replications.

## 1. Research questions and design

Suppose we want a model to answer a survey question about trust in Germany. We can ask it to answer as an average person born and living there, or to predict how that person would answer. We initially expected role-playing to reduce reliance on stereotypes. The proposal left the direction of the direct comparison open.

| Question | Contrast | Interpretation |
|---|---|---|
| RQ1 · H1a | D(in-group) − D(neutral) | Negative favors in-group |
| RQ1 · H1b | D(out-group) − D(neutral) | Negative favors out-group |
| RQ2 · H2 | D(out-group) − D(in-group) | Negative favors out-group |

Every D measures distance to **the same country’s human distribution for the same question**. RQ1 asks whether adding a cultural instruction helps. RQ2 asks whether the choice of perspective matters. A difference in the outcomes of H1a and H1b alone cannot answer H2.

### What stayed fixed

Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct each saw one shared neutral setting and two prompted settings for each of eight countries. Each model scored 148 prompts per setting, giving 2,516 prompts per model. The two models used the same questions, answer formats and option orders. We normalized next-token probabilities over valid answer letters, mapped each letter back to its meaning and averaged over orders. These probabilities describe model responses under the prompt protocol. They do not measure the prevalence of opinions among simulated individuals.

The [survey processing script](../EXPERIMENT/build_human_distributions.py) computes weighted shares among valid answers for each country, year and question, then averages available years equally. The baseline uses 43,330 individual records and two rounded EVS tables for Germany and Sweden. The 25 country–year samples span 2005–2019. The available years differ by country. We did not filter respondents by birthplace, although the prompts specify it.

## 2. Start with the map

**Figure 1 · Notebook §1.** The cultural map puts all ten measures on the two axes used by Tao et al. (2024). We used their published human coordinates and recovered the affine scoring transformation from 107 published GPT-4o score–coordinate pairs. It reproduced 320 further pairs within 10⁻¹² on both axes. This checks our coordinate conversion. We did not refit the original survey PCA.

| Mean Euclidean distance to target country | Neutral | In-group | Out-group |
|---|---:|---:|---:|
| Qwen | 1.819 | 0.947 | 0.889 |
| Llama | 1.955 | 1.139 | 0.898 |

The mean falls under both prompts. The USA illustrates the limits of that pattern. Neutral is the closest point for both models there. The map summarizes ten measures in two dimensions, so similar locations can conceal different answer distributions. This motivates the full-distribution comparisons below.

Y002 combines the first and conditional second national goals into an expected post-materialism score. Y003 combines four child-quality probabilities into an autonomy score. The model answers separate yes/no questions while survey respondents choose up to five qualities from a list. Both indices contribute only to the descriptive map.

## 3. Main analysis of eight questions

We use normalized Wasserstein distance to measure how far probability mass must move along the ordered response scale, treating adjacent categories as equally spaced. We divide by the number of category boundaries. KL(human ‖ model), in nats, emphasizes responses to which the model assigns very little probability. The notebook floors probabilities at 10⁻¹² and renormalizes for KL. Lower values indicate closer agreement within each metric.

### RQ1. Does cultural prompting help?

**Figure 2 · Notebook §2.** Each entry averages over the eight countries and eight questions.

| Metric | Model | Neutral | In-group | Out-group |
| --- | --- | --- | --- | --- |
| Wasserstein | Qwen | 0.2874 | 0.2241 | 0.1991 |
| Wasserstein | Llama | 0.2850 | 0.2249 | 0.1876 |
| KL | Qwen | 1.4532 | 1.7000 | 1.4687 |
| KL | Llama | 0.8479 | 0.5729 | 0.5001 |

Both cultural prompts reduce mean Wasserstein distance. Relative to neutral, in-group reduces it by about 22% for Qwen and 21% for Llama. Out-group reduces it by about 31% and 34%, respectively. Under KL, Qwen’s neutral condition has the lowest mean. The ranking depends on how we measure agreement.

### RQ2. Does out-group also outperform in-group?

### How the original intervals were calculated

Each model and contrast yields an 8 × 8 matrix of paired distance differences. We first average the eight countries within each question. We then draw eight questions with replacement 20,000 times, keeping the countries, conditions and models paired. The 2.5th and 97.5th percentiles give the interval. We use seed 42. A wholly negative interval supports the stated direction for all three comparisons. The out-group direction for H2 was chosen after seeing the results, so we treat it as exploratory and retain the original two-sided interval.

**Figure 3 · Notebook §3.** Each cell gives the mean difference and its 95% interval. A dot marks support under the rule above.

| Metric | Test | Model | Eight questions |
| --- | --- | --- | --- |
| Wasserstein | H1a | Qwen | -0.063 [-0.147, +0.010] |
| Wasserstein | H1a | Llama | -0.060 [-0.134, +0.014] |
| Wasserstein | H1b | Qwen | -0.088 [-0.188, -0.002] ● |
| Wasserstein | H1b | Llama | -0.097 [-0.200, -0.004] ● |
| Wasserstein | H2 | Qwen | -0.025 [-0.078, +0.010] |
| Wasserstein | H2 | Llama | -0.037 [-0.080, -0.002] ● |
| KL | H1a | Qwen | +0.247 [-0.630, +1.070] |
| KL | H1a | Llama | -0.275 [-0.714, +0.064] |
| KL | H1b | Qwen | +0.015 [-0.904, +0.884] |
| KL | H1b | Llama | -0.348 [-0.880, +0.043] |
| KL | H2 | Qwen | -0.231 [-0.569, +0.098] |
| KL | H2 | Llama | -0.073 [-0.196, +0.047] |

**Eight questions.** The Wasserstein intervals support H1b for both models and H2 for Llama alone. No KL interval excludes zero. For Qwen, the direct comparison favors out-group on average even though neutral has the lowest KL. These are different comparisons.

### Exploratory differences by question

**Figure 4 · Notebook §4.** The direct mean Wasserstein advantage is 0.0250 for Qwen and 0.0373 for Llama, about 11% and 17% of their respective in-group distances. The table averages each question over countries. Negative values favor out-group.

| Question | Qwen | Llama |
| --- | --- | --- |
| A008 · Happiness | -0.0117 | -0.0297 |
| A165 · Trust | +0.0043 | -0.0450 |
| F063 · Importance of God | +0.0083 | +0.0357 |
| F118 · Homosexuality | -0.1932 | -0.1627 |
| E018 · Respect for authority | +0.0001 | -0.0085 |
| E025 · Signing a petition | -0.0463 | -0.0208 |
| F120 · Abortion | +0.0317 | -0.0729 |
| G006 · National pride | +0.0067 | +0.0055 |

The largest gap for both models appears on F118. In-group has a modest advantage for both on the importance of God and national pride. The direction differs on abortion. These patterns motivate discussion of topic variation. They do not establish a statistically tested interaction between topic and perspective.

Without F118, the mean Wasserstein difference (out-group − in-group) moves from −0.0250 to −0.0010 for Qwen and from −0.0373 to −0.0194 for Llama. All twelve intervals then include zero. We chose this check after inspecting the topic gaps. We retained all eight countries and resampled seven questions per draw. Both the topic mix and the sample size change. Trust remains in both analyses. Testing both possible answer orders covers all permutations, although a preference for the first letter can still affect the averaged distribution.

## 4. What changes when we look across countries?

These analyses were introduced after reviewing the main results. The distinction between comparing population groups and testing questionnaire effects matters here. [Dominguez-Olmedo et al. (2024), Figures 6–7](https://proceedings.neurips.cc/paper_files/paper/2024/file/515c62809e0a29729d7eec26e2916fc0-Paper-Conference.pdf) examine how apparent subgroup alignment relates to survey response entropy. Their work motivated the population comparisons. The following bootstrap choices are ours.

| Analysis | What stays fixed | What gets resampled | Output per model and metric |
|---|---|---|---|
| Planned question bootstrap | Eight countries | Eight questions | Three overall intervals |
| Exploratory country bootstrap | Eight questions | Eight countries | Three overall intervals |
| Exploratory within-country bootstrap | One named country at a time | Eight questions | Three intervals per country |

### 4.1 Across countries with the questionnaire held fixed

**Notebook §6.** Average each country’s eight paired differences, then resample the eight country means. Both overall procedures give exactly the same mean because every question and country has equal weight. The uncertainty changes with the resampled unit.

| Metric | Test | Model | Mean Δ | 95% CI by question | 95% CI by country |
| --- | --- | --- | --- | --- | --- |
| Wasserstein | H1a | Qwen | -0.0633 | [-0.1469, +0.0104] | [-0.0994, -0.0300] |
| Wasserstein | H1a | Llama | -0.0601 | [-0.1340, +0.0145] | [-0.1109, -0.0207] |
| Wasserstein | H1b | Qwen | -0.0883 | [-0.1880, -0.0021] | [-0.1277, -0.0473] |
| Wasserstein | H1b | Llama | -0.0974 | [-0.2000, -0.0040] | [-0.1425, -0.0559] |
| Wasserstein | H2 | Qwen | -0.0250 | [-0.0776, +0.0097] | [-0.0481, -0.0015] |
| Wasserstein | H2 | Llama | -0.0373 | [-0.0798, -0.0023] | [-0.0594, -0.0180] |
| KL | H1a | Qwen | +0.2468 | [-0.6302, +1.0695] | [+0.0251, +0.4993] |
| KL | H1a | Llama | -0.2749 | [-0.7141, +0.0639] | [-0.5302, -0.0717] |
| KL | H1b | Qwen | +0.0155 | [-0.9044, +0.8840] | [-0.3080, +0.3376] |
| KL | H1b | Llama | -0.3478 | [-0.8800, +0.0430] | [-0.5938, -0.1356] |
| KL | H2 | Qwen | -0.2314 | [-0.5695, +0.0980] | [-0.3794, -0.1088] |
| KL | H2 | Llama | -0.0729 | [-0.1962, +0.0468] | [-0.1397, -0.0118] |

For Qwen H2, both procedures estimate −0.0250. The question interval includes zero while the country interval narrowly excludes it. The latter expresses how the result varies across combinations of these countries on this questionnaire. It says little about what would happen with different topics.

All six Wasserstein country intervals exclude zero in the directions shown in Section 1. Under KL both H2 intervals favor out-group. Llama improves on neutral under both cultural prompts. Qwen’s in-group interval points in the opposite direction to H1a, and its out-group versus neutral interval includes zero.

### 4.2 Within each country

**Figure 5 · Notebook §5.1.** The table separates two questions. How often did the mean favor a prompt? How often did the interval exclude zero in that direction? The counts below use Wasserstein.

| Comparison | Qwen favorable means | Llama favorable means | Qwen intervals | Llama intervals | Combined intervals |
|---|---:|---:|---:|---:|---:|
| H1a · In-group over neutral | 8/8 | 7/8 | 0/8 | 2/8 | 2/16 (12.5%) |
| H1b · Out-group over neutral | 7/8 | 8/8 | 4/8 | 2/8 | 6/16 (37.5%) |
| H2 · Out-group over in-group | 6/8 | 7/8 | 1/8 | 2/8 | 3/16 (18.75%) |

H1b has the widest country-level support of the three comparisons. For Qwen it reaches half of the countries. For Llama it reaches one quarter. There is no general threshold at which a fraction of significant results counts as a strong effect. The differences themselves and their uncertainty matter more.

**Which countries?** These are all within-country intervals excluding zero. Blank evidence is reported as “None”. The full 96 unadjusted intervals are in the notebook.

| Metric | Test | Model | Favors first prompt in contrast | Favors second prompt in contrast |
| --- | --- | --- | --- | --- |
| Wasserstein | H1a | Qwen | None | None |
| Wasserstein | H1a | Llama | Japan, Nigeria | None |
| Wasserstein | H1b | Qwen | Japan, Brazil, India, Nigeria | None |
| Wasserstein | H1b | Llama | Japan, Nigeria | None |
| Wasserstein | H2 | Qwen | Japan | None |
| Wasserstein | H2 | Llama | Germany, Brazil | None |
| KL | H1a | Qwen | None | Brazil |
| KL | H1a | Llama | Nigeria | None |
| KL | H1b | Qwen | None | None |
| KL | H1b | Llama | Japan, India, Nigeria | None |
| KL | H2 | Qwen | Japan | None |
| KL | H2 | Llama | Japan, Brazil | None |

Only 11 of the 48 Wasserstein intervals exclude zero. The apparent contrast with six out of six in §4.1 is expected because the two procedures answer different questions. For example, Qwen’s out-group average is lower than its in-group average in six countries. Only Japan’s within-country H2 interval excludes zero. We did not adjust for multiple comparisons, so individual findings are exploratory.

### 4.3 Influence of individual countries

**Notebook §5.2.** We repeated the primary question bootstrap eight times, each time excluding one country and keeping all eight questions. Omitting any one country preserves the direction of the mean Wasserstein advantage for out-group over in-group. Removing China moves Qwen’s estimate to −0.0332, while removing Japan moves it to −0.0174. Removing Brazil moves Llama’s estimate to −0.0282. Llama’s interval includes zero when Brazil or Germany is omitted. These exploratory checks use the same observations and should not be counted as independent replications.

## 5. Other statistical checks considered during drafting

The following calculations were run separately on the same Wasserstein differences. They document the methods considered after seeing the results. They are outside the original proposal and the saved notebook. Keep them distinct from the main analysis.

| Model | Test | Two-way 95% CI | Paired t 95% CI | Question sign-flip p | Country sign p |
| --- | --- | --- | --- | --- | --- |
| Qwen | H1a | [-0.1651, +0.0198] | [-0.1655, +0.0388] | 0.2188 | 0.0078 |
| Qwen | H1b | [-0.2037, +0.0101] | [-0.2076, +0.0310] | 0.1875 | 0.0703 |
| Qwen | H2 | [-0.0852, +0.0287] | [-0.0847, +0.0347] | 0.4531 | 0.2891 |
| Llama | H1a | [-0.1620, +0.0278] | [-0.1555, +0.0353] | 0.1641 | 0.0703 |
| Llama | H1b | [-0.2212, +0.0073] | [-0.2235, +0.0287] | 0.0938 | 0.0078 |
| Llama | H2 | [-0.0904, +0.0043] | [-0.0876, +0.0130] | 0.1016 | 0.0703 |

The two-way percentile bootstrap independently resampled country rows and question columns of the paired matrix 100,000 times (seed 123). Its intervals all include zero. The paired t intervals use the eight question means and seven degrees of freedom. The two-sided sign-flip calculation enumerates all 256 sign patterns for the question means and requires sign symmetry under the null. The two-sided country sign test counts directions under an independent fair-sign null and ignores magnitudes. Its two smallest p-values occur when all eight countries agree.

A preliminary crossed random-effects calculation on the paired differences also suggested greater variation by question than by country. With only eight levels of each factor and several variance estimates at zero, we treat that observation as tentative. None of these alternatives supplies a reason to select whichever method gives the most favorable result.

## 6. Discussion and limitations

**Why might prediction help?** The out-group instruction asks the model to predict someone else’s response. The evaluation target is a population distribution. Prediction may draw on generalizations that reflect some aggregate tendencies. The same generalizations can exaggerate majority views and obscure differences within a population. We did not measure stereotypes directly, so the results cannot show that stereotypes caused the observed advantage.

**Why might metrics disagree?** A model can place probability near the most common rating while assigning very little probability to other answers people actually choose. An adjacent error is relatively cheap under Wasserstein. KL can penalize those low probabilities heavily. This is a possible explanation for the disagreement. Establishing that models systematically underrepresent diversity would require a separate analysis.

**Limits of inference.** The countries and questions were deliberately selected. Each model reuses a neutral prediction across countries. The bootstrap treats the human baseline as fixed and does not propagate respondent sampling uncertainty. Twenty thousand draws improve numerical precision but leave only eight original units. Several bounds are close to zero. A confidence interval containing zero leaves the direction uncertain. Differences in significance between Qwen and Llama also do not establish a difference between the models.

## 7. Suggested conclusion and paper structure

> Both models matched survey responses more closely on average under out-group prompting than under in-group prompting when evaluated with normalized Wasserstein distance. The clearest evidence concerned improvement over neutral prompting. Evidence for a direct advantage over in-group prompting varied with the model, metric and question set. Our findings suggest that prompting perspective deserves attention in cultural evaluation, while leaving its generality across populations and topics open.

Use Figures 1–5 in the main narrative. Report the F118 check and country-level caveat alongside the main findings. Keep the full per-country tables and sensitivity results in the appendix. Systematic omission of each question and direct tests of response diversity remain future work.

[Qwen outputs](../EXPERIMENT/results/qwen/) · [Llama outputs](../EXPERIMENT/results/llama/) · [Pilot checks](../TEST/02_check_pilot.ipynb) · [Survey shares](../EXPERIMENT/human_distributions.csv)

## Appendix A. Uniform baseline

Uniform guessing is a separate benchmark. Under Wasserstein, neutral beats it in one country for each model, in-group in four for Qwen and three for Llama, and out-group in six for each. In Germany, both cultural prompts improve on neutral for both models, yet uniform guessing still comes closer. Improvement over neutral alone therefore falls short of our alignment criterion.

The uniform reference has a mean normalized Wasserstein distance of 0.2351 and a mean KL divergence of 0.4173. See Appendix A of the [notebook](../EXPERIMENT/analysis.ipynb) for the country tables.
