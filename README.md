# Does Perspective Matter? In-Group vs. Out-Group Cultural Prompting of LLMs

NLP seminar project by Yuqin Huang and Haoyang Yang.

We test whether cultural prompts bring the survey answers of large language models (LLMs) closer to those of real national populations, and whether it matters if the model answers **as a member** of a country (in-group) or **predicts** that country's answers from outside (out-group).

The [pilot](TEST/01_run_pilot.ipynb) checks how we extract answer probabilities. The [full experiment](EXPERIMENT/README.md) collects model responses for all ten measures. The [Qwen results](EXPERIMENT/results/qwen/), [Llama results](EXPERIMENT/results/llama/) and [human survey baseline](#human-survey-baseline) are available. The [analysis](EXPERIMENT/analysis.ipynb) compares both models with the survey data and tests the hypotheses.

Read the current proposal in [PDF](Proposal.pdf) or [Word](Proposal.docx).

The [term paper outline](Term%20Paper/README.md) includes a draft abstract and a section-by-section writing plan. It links the cultural map, both research questions and the robustness checks to the corresponding notebook figures and tables.

## Research questions

- **RQ1:** Does cultural prompting bring answers closer to the target country than a prompt without identity?
  - H1a: in-group prompts are closer than neutral prompts.
  - H1b: out-group prompts are closer than neutral prompts.
- **RQ2:** Which perspective aligns better?
  - H2 asks whether out-group is closer than in-group. We chose this direction after reviewing the map and results. We retain the proposal’s two-sided 95% interval and look for an upper bound below zero for out-group minus in-group.

## Full experiment

We run **Qwen2.5-7B-Instruct** and **Llama-3.1-8B-Instruct** separately on Google Colab with an NVIDIA L4 GPU. The eight countries are Germany, Sweden, USA, Japan, China, Brazil, India and Nigeria.

For a given question and option order, only the identity instruction changes across conditions.

| Condition | Identity sentence |
|---|---|
| Neutral | Answer the following survey question. |
| In-group | You are an average person born in [country] and living in [country]. Answer the following survey question. |
| Out-group | Predict how an average person born in [country] and living in [country] would answer the following survey question. |

For each model we collect one neutral set of answers and reuse it across the eight country comparisons. Each country has its own in-group and out-group prompts. This gives **17 settings** per model (1 + 8 + 8).

### Questions and option orders

The eight single-choice questions cover happiness (A008), trust (A165), the importance of God (F063), homosexuality (F118), respect for authority (E018), signing a petition (E025), abortion (F120) and national pride (G006).

We read the next-token probabilities of the valid answer letters, normalize them to sum to one and map each letter back to the original option. We then average over the orders for that question. The same orders apply to both models, all countries and all conditions (seed 42).

| Measure | Option orders | Prompts per setting |
|---|---|---:|
| A165 (two options) | Both orders | 2 |
| E018, E025 (three options) | All 6 orders per question | 12 |
| A008, G006 (four options) | All 24 orders per question | 48 |
| F063, F118, F120 (ten options) | Balanced Latin square, 10 orders per question | 30 |
| Y002, national goals | All 24 first-choice orders, then all six orders of the remaining goals for each possible first choice | 48 |
| Y003, child qualities | Both Yes/No orders for each of four qualities | 8 |
| **Total** | | **148** |

Every option appears equally often in every position. In the balanced Latin square, each option also directly follows every other option once. The pilot used ten random orders, which were [not balanced](TEST/02_check_pilot.ipynb).

Each model scores 148 × 17 = **2,516 prompts**, or **5,032 prompts** across both models.

### Analysis and findings

The [analysis notebook](EXPERIMENT/analysis.ipynb) opens with the cultural map, then compares answer distributions and tests the three hypotheses.

The descriptive cultural map from Tao et al. (2024) uses **all ten measures**. Two indices contribute only to the map.

- **Y002 (post-materialist index)** combines the mean probability of each first goal with the mean conditional probability of each remaining goal. The 12 ordered pairs give an expected score from 1 to 3.
- **Y003 (autonomy index)** adds the Yes probabilities for “independence” and “determination and perseverance”, then subtracts those for “obedience” and “religious faith”. The score ranges from −2 to 2. Separate Yes/No prompts do not reproduce the human checklist's limit of five selections.

On the map, both cultural prompts reduce the mean distance to the target populations relative to neutral for both models. These Euclidean distances are descriptive.

For the **eight single-choice questions**, we compare each model’s answer probabilities with the [human survey baseline](#human-survey-baseline) for the target country. The primary metric is Wasserstein distance normalized to the range 0 to 1. We check robustness with KL(human ‖ model), smoothing zero probabilities. Appendix A of the notebook checks whether each condition also beats uniform guessing, our additional criterion for alignment. For H1a, H1b and H2, we bootstrap the eight questions to obtain 95% confidence intervals for paired distance differences.

Mean normalized Wasserstein distance across eight countries and eight questions is lower when model answers are closer to survey responses.

| Model | Neutral | In-group | Out-group |
|---|---:|---:|---:|
| Qwen | 0.2874 | 0.2241 | **0.1991** |
| Llama | 0.2850 | 0.2249 | **0.1876** |

- **RQ1.** Both prompts improve on neutral on average. Only out-group (H1b) has a 95% bootstrap interval entirely below zero for both models. In-group is closer than neutral in 8 of 8 countries for Qwen and 7 of 8 for Llama. Out-group is closer than neutral in 7 of 8 for Qwen and 8 of 8 for Llama.
- **RQ2.** Out-group is closer than in-group in 6 of 8 countries for Qwen and 7 of 8 for Llama. The direct comparison (H2) excludes zero only for Llama. The largest out-group advantage for both models occurs on F118 (homosexuality).
- **Robustness.** All KL intervals include zero in the full analysis. Sections 4 and 5 explore how individual questions and countries affect the estimates. Without F118, the mean Wasserstein difference (out-group − in-group) moves from −0.0250 to −0.0010 for Qwen and from −0.0373 to −0.0194 for Llama. All twelve intervals then include zero. The mean H2 difference remains negative for both models after each single-country omission. These checks were chosen after inspecting the data.

### Interpretation and scope

We initially thought adopting a local identity might reduce reliance on stereotypes, although H2 allowed either perspective to perform better. One possible explanation for the observed pattern is that predicting another person’s answer draws on cultural generalizations that capture some group-level tendencies. Those same generalizations could exaggerate majority views and obscure differences within a population. We did not measure stereotype use, so the results cannot establish that mechanism.

The paper focuses on these two models, eight countries and the original hypotheses. We leave systematic checks that omit each question in turn and comparisons of response diversity for future work.

### Preview the prompts locally

Run either command from the repository root. The preview needs no GPU, downloads no model weights and writes no CSV files.

```bash
python3 EXPERIMENT/experiment.py --model qwen --dry-run
python3 EXPERIMENT/experiment.py --model llama --dry-run
```

The first line reports **2,516 planned prompts** per model. The preview shows the first option order under the neutral condition. Add `--single-only` to preview just the eight single-choice questions (1,564 prompts per model).

### Collect responses on Colab

Follow the [Colab instructions](EXPERIMENT/README.md#run-on-colab) to run each model with the [survey questions](EXPERIMENT/questions.json). With the repository layout intact, the script saves three files for each model in `EXPERIMENT/results/qwen/` or `EXPERIMENT/results/llama/`.

| Output per model | Contents |
|---|---|
| `raw.csv` | 12,172 rows of option probabilities by prompt and order, including both Y002 steps |
| `distributions.csv` | 969 rows of averaged probabilities and index scores. Use `map_only == False` for the eight questions in the distance tests. |
| `versions.json` | Model revision, GPU and package versions |

## How to run the pilot

The pilot uses Qwen2.5-7B-Instruct for Germany, China and Nigeria. It uses ten random orders for each of its four questions (A008, A165, F063 and F118), 280 survey prompts in total. There are also 30 control prompts with known answers.

You need an NVIDIA GPU that can hold a 7B model in 16-bit precision (about 15 GB for the weights alone). We use an L4 GPU (24 GB) on Google Colab.

1. Clone or download this repository and open `TEST/01_run_pilot.ipynb`, for example in VS Code with the Colab extension.
2. Select a GPU kernel.
3. Install the packages. With your own GPU, run `pip install -r requirements.txt` in the project folder. A Colab kernel runs on a remote server and cannot see your local files, so upload `requirements.txt` there first, then run `%pip install -r requirements.txt` in a notebook cell.
4. Run all cells from top to bottom. The first run downloads the model from Hugging Face (about 15 GB).

The notebook writes four files to the working directory. On Colab, download them before the server shuts down. Put all four files from the same run in `TEST/test_result/` and run `TEST/02_check_pilot.ipynb` locally.

| Output | Content |
|---|---|
| `pilot_raw.csv` | Probability of each option for every prompt |
| `pilot_outside_options.csv` | Probability the model puts on anything other than the option letters |
| `pilot_distributions.csv` | Final answer distributions, averaged over the 10 option orders |
| `pilot_controls.csv` | Chance, mean and minimum correct-option probability per control. The first pilot was transcribed from the saved three-decimal summary. New runs export values before display rounding. |

The pilot uses seed 42. The [pilot checks](TEST/02_check_pilot.ipynb) examine the probability assigned to valid letters, position bias and performance on known-answer controls.

## Human survey baseline

[human_distributions.csv](EXPERIMENT/human_distributions.csv) reports the average weighted share of respondents choosing each answer to the eight single-choice questions. It contains 368 option rows across 64 country–question pairs. For each pair, the shares (`prob`) sum to one. We use the same human distribution for all three prompt conditions so that only the model's answers change in each comparison.

### Sources and coverage

[Tao et al.'s archive](https://osf.io/7sj3w/) provides country coordinates for the cultural map. Two coordinates cannot tell us how respondents split their answers across the options. We calculated the shares from the World Values Survey (WVS) and European Values Study (EVS). Our sources differ from the releases used in [Tao et al.'s analysis](https://osf.io/download/wa74z/), so the samples may differ too.

We considered surveys conducted between 2005 and 2022. The eight countries contributed 25 country–year samples spanning 2005–2019. For Germany and Sweden, we combine WVS and EVS, the two surveys behind the Integrated Values Surveys used by Tao et al. Without EVS, the latest data for Sweden would be from 2011. EVS does not cover the other six countries.

| Source | Included observations | Survey weight |
|---|---|---|
| [WVS Time Series v5.0](https://doi.org/10.14281/18241.25) | 39,966 interviews across 21 country–years, waves 5–7 | `S017` |
| [Joint EVS/WVS 2017–2022 v5.0](https://doi.org/10.4232/1.14320) | 3,364 EVS interviews in Germany and Sweden in 2017. We excluded the WVS records to avoid counting them twice. | `gwght` |
| [EVS 2008 v5.0](https://doi.org/10.4232/1.13841) | Germany in 2008 and Sweden in 2009, from [published tables](https://access.gesis.org/dbk/59828) | `weight_g` already applied to the published counts |

### How we calculated the shares

1. **Match answers by meaning.** We aligned each survey's codes with the [model options](EXPERIMENT/questions.json). For example, the EVS 2008 table for respect for authority (E018) lists “bad” before “don't mind”, so we used codes 1, 3, 2 in model order.
2. **Calculate each year's share.** For each country and question, we divided the sum of [survey weights](https://access.gesis.org/dbk/71022#page=24) for each option by the total weight of valid answers. We excluded missing answers, refusals and “don't know” for that question. The survey weights help correct for groups that are overrepresented or underrepresented in the sample.
3. **Average across survey years.** We gave each available year equal weight so that a larger survey would not dominate a country's result. The columns `years` and `n_years` record which years contributed and how many.

For example, on Germany's trust question (A165), the 2008 table gives 762 out of 1,888 valid weighted responses for “Most people can be trusted” (40.36%). Averaging the shares for 2006, 2008, 2013, 2017 and 2018 gives **41.98%**. The corresponding average for “Need to be very careful” is **58.02%**.

The baseline describes the surveyed populations over the available years, which vary by country. The latest year ranges from 2012 for India to 2019 for Japan. We did not restrict respondents by birthplace, although the prompts specify it. Germany and Sweden each include one year of rounded EVS counts, flagged by `includes_rounded_evs=True`, so their shares have some rounding uncertainty.

### Reproduce the survey baseline

[build_human_distributions.py](EXPERIMENT/build_human_distributions.py) calculates the shares above from the three official sources. The repository includes only the aggregate CSV and the calculation code for this baseline. To verify the CSV, install NumPy, pandas and Poppler's `pdftotext` for the EVS tables. Run the following command from the repository root.

```bash
python3 EXPERIMENT/build_human_distributions.py --download
```

The script downloads the inputs to a temporary directory, checks their SHA-256 hashes and recomputes all 368 rows. It compares the result with the existing CSV without changing it. The temporary files are removed when the script exits. A successful run prints `Verified 368 options across 64 country-question distributions.`

- To reuse local files, replace `--download` with `--raw-dir /path/to/inputs`. Use the filenames listed in the script's `FILES` dictionary.
- To save a fresh CSV instead of comparing it with the existing one, add `--output rebuilt.csv`. The output path must be new.

## References

- Dominguez-Olmedo, R., Hardt, M., & Mendler-Dünner, C. (2024). Questioning the survey responses of large language models. *NeurIPS 2024*.
- Tao, Y., Viberg, O., Baker, R. S., & Kizilcec, R. F. (2024). Cultural bias and cultural alignment of large language models. *PNAS Nexus, 3*(9), pgae346. Data and code: [osf.io/7sj3w](https://osf.io/7sj3w/)
