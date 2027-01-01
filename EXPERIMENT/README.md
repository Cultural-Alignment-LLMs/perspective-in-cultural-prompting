# Survey data collection

Run one model per process. [experiment.py](experiment.py) reads [questions.json](questions.json)
and exports answer probabilities and the two indices for the cultural map.
The [project overview](../README.md) describes the hypotheses and planned analysis.

## Run on Colab

Select a GPU runtime (L4 recommended). Upload `experiment.py` and `questions.json`
to the same folder and run the following cells there. If you cloned the whole project,
use `%cd EXPERIMENT` from the repository root first.

```python
%pip install -q "transformers>=4.56,<5" accelerate
```

Preview the ten questions without loading a model or writing any results:

```python
!python experiment.py --model qwen --dry-run
```

Run Qwen:

```python
!python experiment.py --model qwen
```

For Llama, obtain [model access](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
and sign in with that Hugging Face account in the runtime. Never paste tokens into source files.

```python
from huggingface_hub import login
login()
!python experiment.py --model llama
```

Download all three files for each model before Colab disconnects. By default they are in
`results/qwen/` and `results/llama/` next to the script. Supply
`--output-dir /content/drive/MyDrive/survey/run2` to use a new directory on a mounted
Drive. Existing final CSVs are protected. Files ending in `.part` are unfinished
and a retry starts from scratch. At the end, the script prints the lowest probability
of the valid letters and warns if it is below 90%. Reduce `--batch-size 16` to `--batch-size 4` if needed.

## Design

| Model flag | Hugging Face model |
|---|---|
| `--model qwen` | `Qwen/Qwen2.5-7B-Instruct` |
| `--model llama` | `meta-llama/Llama-3.1-8B-Instruct` |

We use Germany, Sweden, USA, Japan, China, Brazil, India and Nigeria. Each
country has an `in_group` and an `out_group` condition. The `neutral` condition
has no country in the prompt. Use the same neutral distribution for all eight
country comparisons. Only the identity instruction varies across conditions.

Only the eight single-choice questions enter the Wasserstein and KL comparisons.
All ten measures contribute to the cultural map. Filter by `map_only == False`
before any distance test. This script does not run distance tests or plot maps.

Question text and choices are adapted from [Tao et al. (2024)](https://osf.io/7sj3w/).
The first four questions keep the pilot wording.

Every option appears equally often in every position:

- **Two to four options:** we use every possible order once (2, 6 or 24 orders).
- **Ten options:** we use a balanced Latin square with ten orders. Each option appears
  once in every position and directly follows every other option once. The seed (42)
  decides which option takes which place in the square.

The pilot used ten random orders per question, which were not balanced (see
[Check 2](../TEST/02_check_pilot.ipynb)). Keep the question order in the JSON file
fixed for reproducibility.

All countries, conditions and models use the same orders for each question.
The model scores answer letters with its native chat template and a fixed date
for date-aware templates. Only the option order varies. Model answers are
never sampled.

Each model covers 17 settings (one neutral, eight in-group, eight out-group).
A batch can score multiple prompts in one pass.

| Measure | Prompts per setting | Prompts per model |
|---|---:|---:|
| A165, trust | 2 | 34 |
| E018 and E025, three options | 2 × 6 = 12 | 204 |
| A008 and G006, four options | 2 × 24 = 48 | 816 |
| F063, F118 and F120, ten options | 3 × 10 = 30 | 510 |
| Y002, first choice | 24 | 408 |
| Y002, second choice | 4 × 6 = 24 | 408 |
| Y003, child qualities | 4 × 2 = 8 | 136 |
| **Total** | **148** | **2,516** |

The complete experiment covers 5,032 prompts across two models. Each model
produces 12,172 raw rows and 969 summary rows, excluding the headers.
Use `--single-only` for the eight single-choice questions (1,564 prompts per
model). Choose a separate output directory for each run.

### Y002 · Post-materialist index

1. Show the four goals in all 24 orders.
   Average each goal's first-choice probability over those orders.
2. For each possible first goal, use `follow_up_context` to recall the question
   without a list. Insert the chosen goal's text as the assistant reply. Ask for
   the second goal using all six permutations of the remaining three goals,
   labeled A, B and C. Average each conditional probability over the six orders.
3. For each of the 12 ordered pairs, multiply the mean probability of choosing
   the first goal by the mean conditional probability of choosing the second.
   Sum the pair probabilities by score. The two stages use independent order
   schedules, so their `order_id` values do not identify matching conversations.

| Original goal IDs (zero-based) | Score |
|---|---|
| 0 and 2, order and prices | 1, materialist |
| One from each group | 2, mixed |
| 1 and 3, political voice and free speech | 3, post-materialist |

The [EVS/WVS codebook](https://search.gesis.org/variables/exploredata-ZA7505_VarY002)
numbers the goals 1–4. CSV goal IDs run from 0 to 3. The expected index is
P(score 1) + 2 P(score 2) + 3 P(score 3).

### Y003 · Autonomy index

Ask about each of four qualities twice, once with Yes first and once with No
first. Give the two orders equal weight. Human respondents can select up to
five qualities from a list of eleven. The four separate Yes/No prompts impose
no such limit on the model.

Following the [WVS longitudinal coding](https://www.worldvaluessurvey.org/WVSContents.jsp?CMSID=autonomous),
use the mean Yes probabilities for independence (A029), determination and
perseverance (A039), religious faith (A040) and obedience (A042).
The expected index is P(Yes to A029) + P(Yes to A039) − P(Yes to A040) − P(Yes to A042).
It ranges from −2 to 2. These four marginal probabilities determine the mean,
but do not determine the distribution of individual autonomy scores.

## Reading the CSVs

Both files use `model`, `country` (`-` for neutral), `condition`, `question`,
`option`, `answer`, `map_only` and `subquestion` (Y003 quality code only).
The pilot uses `item` for the column called `question` in the formal experiment.

**raw.csv** contains one row per valid letter. The zero-based `order_id` runs
from 0 to 1 for two options, 0 to 5 for three, 0 to 23 for four and 0 to 9 for ten. It starts over for each Y003 quality and each Y002 first goal.
`position` gives the displayed letter and `option` the original zero-based
option ID. `k` counts valid letters. `prob_raw` is the next-token probability
over the full vocabulary. `letter_mass` sums those probabilities over valid
letters and `prob = prob_raw / letter_mass`. For Y002 step 2, `first_option`
identifies the assumed first goal and `prob` is conditional on that goal.
`joint_prob` multiplies its mean first-choice probability by this row's
conditional probability. Average `joint_prob` over the six orders of each
pair before summing by `index_score`.

**versions.json** records the model revision, number format, GPU and package versions.

**distributions.csv** reports `mean_prob` for each setting using the order
counts above.

- Single-choice rows give the probability of each original option.
- Y002 rows give probabilities for index scores 1, 2 and 3 in `option`.
- Y003 rows give Yes (0) and No (1) probabilities separately per quality.
- For each index, `index_mean` repeats the same expected score on its rows.
  Take it once per model, country, condition and question for the map.
