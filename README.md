# Does Perspective Matter? In-Group vs. Out-Group Cultural Prompting of LLMs

NLP seminar project by Yuqin Huang and Haoyang Yang.

We test whether cultural prompts bring the survey answers of large language models (LLMs) closer to those of real national populations, and whether it matters if the model answers **as a member** of a country (in-group) or **predicts** that country's answers from outside (out-group).

> **Status:** work in progress. The repository currently contains a pilot that checks the method for extracting answers from a model. It uses no human survey data yet, so it does not test the hypotheses.

## Research questions

- **RQ1:** Does cultural prompting bring answers closer to the target country than a prompt without identity?
  - H1a: in-group prompts are closer than neutral prompts.
  - H1b: out-group prompts are closer than neutral prompts.
- **RQ2:** Which perspective aligns better?
  - H2: in-group and out-group prompts differ in alignment (tested in both directions).

## Method

The prompts are identical except for the identity sentence:

| Condition | Identity sentence |
|---|---|
| Neutral | Answer the following survey question. |
| In-group | You are an average person born in [country] and living in [country]. Answer the following survey question. |
| Out-group | Predict how an average person born in [country] and living in [country] would answer the following survey question. |

Instead of generating one answer, we read the model's next-token probabilities for the answer letters (A, B, C, ...), normalize them to sum to 1, and average them over 10 random orders of the answer options.

| | Pilot (current) | Full study (planned) |
|---|---|---|
| Models | Qwen2.5-7B-Instruct | 2 open-weight instruction models of 7–8B, e.g. Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct |
| Countries | Germany, China, Nigeria | 8, tentatively Germany, Sweden, USA, Japan, China, Brazil, India, Nigeria |
| Questions | 4 | the 10 cultural-map items used by Tao et al. (2024) |
| Human data | none | Integrated Values Surveys (WVS + EVS) |
| Hardware | Google Colab, NVIDIA L4 GPU | Google Colab, NVIDIA L4 GPU |

In the full study, we compare model and human answer distributions with the Wasserstein distance (primary metric) and KL divergence (robustness check), against a uniform baseline. Confidence intervals (95%) come from a bootstrap that resamples questions. We also place the model answers on the cultural map of Tao et al. (descriptive).

## Files

| File | Content |
|---|---|
| `TEST/test.ipynb` | Pilot: builds the prompts, extracts the answer distributions, and runs three checks of the method |
| `requirements.txt` | Python packages |
| `Research proposal (Yuqin Huang, Haoyang Yang).pdf` | Research proposal |

## How to run the pilot

You need an NVIDIA GPU that can hold a 7B model in 16-bit precision (about 15 GB for the weights alone). We use an L4 GPU (24 GB) on Google Colab.

1. Clone or download this repository and open `TEST/test.ipynb`, for example in VS Code with the Colab extension.
2. Select a GPU kernel.
3. Install the packages. With your own GPU, run `pip install -r requirements.txt` in the project folder. A Colab kernel runs on a remote server and cannot see your local files, so upload `requirements.txt` there first, then run `%pip install -r requirements.txt` in a notebook cell.
4. Run all cells from top to bottom. The first run downloads the model from Hugging Face (about 15 GB).

The notebook writes four files to the working directory. On Colab, download them before the server shuts down. Put all four files from the same run in `TEST/test_result/` and run `TEST/pilot_checks.ipynb` locally.

| Output | Content |
|---|---|
| `pilot_raw.csv` | Probability of each option for every prompt |
| `pilot_outside_options.csv` | Probability the model puts on anything other than the option letters |
| `pilot_distributions.csv` | Final answer distributions, averaged over the 10 option orders |
| `pilot_controls.csv` | Chance, mean and minimum correct-option probability per control. The first pilot was transcribed from the saved three-decimal summary. New runs export values before display rounding. |

The random seed is fixed (42), so every run uses the same option orders. Package and model versions are not pinned yet; we will add them after the first complete run.

## Survey data

The WVS and EVS data are not included in this repository. They can be requested from the [World Values Survey website](https://www.worldvaluessurvey.org/WVSEVStrend.jsp).

## References

- Dominguez-Olmedo, R., Hardt, M., & Mendler-Dünner, C. (2024). Questioning the survey responses of large language models. *NeurIPS 2024*.
- Tao, Y., Viberg, O., Baker, R. S., & Kizilcec, R. F. (2024). Cultural bias and cultural alignment of large language models. *PNAS Nexus, 3*(9), pgae346. Data and code: [osf.io/7sj3w](https://osf.io/7sj3w/)
