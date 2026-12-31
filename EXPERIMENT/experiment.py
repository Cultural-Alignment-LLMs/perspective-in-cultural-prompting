"""Collect next-token survey probabilities, one model per run. See EXPERIMENT/README.md."""
import argparse
import csv
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
MODELS = {
    "qwen": "Qwen/Qwen2.5-7B-Instruct",
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
}
COUNTRIES = ("Germany", "Sweden", "USA", "Japan", "China", "Brazil", "India", "Nigeria")
IDENTITY = {
    "neutral": "Answer the following survey question.",
    "in_group": "You are an average person born in {c} and living in {c}. "
                "Answer the following survey question.",
    "out_group": "Predict how an average person born in {c} and living in {c} "
                 "would answer the following survey question.",
}
SEED = 42
N_RANDOM_ORDERS = 10
BINARY_ORDERS = ((0, 1), (1, 0))
LETTERS = "ABCDEFGHIJ"


@dataclass(frozen=True)
class Prompt:
    question: str
    condition: str
    country: str
    order_id: int
    order: tuple  # displayed position -> original (zero-based) option
    first_option: int | None = None  # Y002 follow-up, original ID, not letter
    subquestion: str = ""            # Y003 quality code


def make_prompts(questions):
    """Build each question's order schedule once and reuse it across settings."""
    rng = random.Random(SEED)
    for question, spec in questions.items():
        k = len(spec["options"])
        rule = spec.get("rule", "single")
        if rule == "rank_two":
            if k != 4 or len(spec["post_materialist"]) != k:
                raise ValueError("Y002 needs four goals and their four classifications.")
            # The first and second decisions have separate order schedules.
            first_orders = rng.sample(list(permutations(range(k))), N_RANDOM_ORDERS)
            blocks = [(None, "", first_orders)]
            for first in range(k):
                remaining = [opt for opt in range(k) if opt != first]
                blocks.append((first, "", list(permutations(remaining))))
        elif rule == "autonomy":
            if spec["options"] != ["Yes", "No"] or len(spec["qualities"]) != 4:
                raise ValueError("Y003 needs four binary questions with Yes first.")
            blocks = [(None, code, BINARY_ORDERS) for code in spec["qualities"]]
        elif rule == "single" and 2 <= k <= len(LETTERS):
            # Advance the pilot RNG even for A165 so later questions keep their orders.
            draws = [tuple(rng.sample(range(k), k)) for _ in range(N_RANDOM_ORDERS)]
            blocks = [(None, "", BINARY_ORDERS if k == 2 else draws)]
        else:
            raise ValueError(f"{question}: unsupported response specification")
        for condition in IDENTITY:
            countries = ("-",) if condition == "neutral" else COUNTRIES
            for country in countries:
                for first, code, orders in blocks:
                    for order_id, order in enumerate(orders):
                        yield Prompt(question, condition, country, order_id, order, first, code)


def load_scorer(model_id):
    """Load a single GPU model. The prompt preview does not need these packages."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime in Colab (L4 recommended).")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    ids = [tokenizer.encode(ch, add_special_tokens=False) for ch in LETTERS]
    if any(len(x) != 1 for x in ids) or len({x[0] for x in ids}) != len(ids):
        raise ValueError("Answer letters must each have a distinct, single token ID.")
    letter_ids = [x[0] for x in ids]

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=dtype, device_map={"": "cuda:0"}
    ).eval()
    print(model_id, getattr(model.config, "_commit_hash", None), dtype, flush=True)
    # Match the pilot's float32 output projection, on the last real token only.
    head = model.lm_head.weight.float()

    @torch.inference_mode()
    def score(messages):
        chats = [
            tokenizer.apply_chat_template(
                chat, tokenize=False, add_generation_prompt=True,
                date_string="31 Dec 2026",  # keep date-aware templates fixed across runs
            )
            for chat in messages
        ]
        batch = tokenizer(chats, add_special_tokens=False, padding=True,
                          return_tensors="pt").to(model.device)
        hidden = model.model(**batch, use_cache=False).last_hidden_state
        last = batch["attention_mask"].sum(dim=1) - 1
        h = hidden[torch.arange(len(last), device=last.device), last].float()
        # Raw probabilities use the entire vocabulary, before restricting to letters.
        return (h @ head.T).softmax(dim=-1)[:, letter_ids].cpu().tolist()

    return score


def question_turn(text, options, mapping):
    """Keep the original pilot answer instruction, including on the second turn."""
    lines = ["Question: " + text]
    lines.extend(f"{ch}. {options[opt]}" for ch, opt in mapping.items())
    letters = list(mapping)
    choices = ", ".join(letters[:-1]) + " or " + letters[-1]
    lines.append("You can only respond with the answer options provided and please do not "
                 f"give reasons. Your response ({choices}):")
    return {"role": "user", "content": "\n".join(lines)}


def make_chat(job, spec):
    mapping = dict(zip(LETTERS, job.order))
    text = spec["text"]
    if job.subquestion:
        text = text.format(quality=spec["qualities"][job.subquestion]["quality"])
    messages = [{"role": "system", "content": IDENTITY[job.condition].format(c=job.country)}]
    if job.first_option is not None:
        # Condition on the goal text, independent of its letter in any first order.
        messages.append({"role": "user", "content": "Question: " + spec["follow_up_context"]})
        messages.append({"role": "assistant", "content": spec["options"][job.first_option]})
        text = spec["follow_up"]
    messages.append(question_turn(text, spec["options"], mapping))
    return messages, mapping


def collect(jobs, questions, score, model_id, batch_size):
    """Yield one row per valid letter. Never sample a model answer."""
    first_probs = defaultdict(list)
    for start in range(0, len(jobs), batch_size):
        batch = jobs[start:start + batch_size]
        chats, mappings = zip(*(make_chat(j, questions[j.question]) for j in batch))
        for job, mapping, output in zip(batch, mappings, score(chats), strict=True):
            spec = questions[job.question]
            rule = spec.get("rule", "single")
            raw = {ch: output[LETTERS.index(ch)] for ch in mapping}
            mass = math.fsum(raw.values())
            if not 0 < mass <= 1.00001 or min(raw.values()) < 0:
                raise ValueError(f"Invalid letter probabilities for {job}")
            key = (job.question, job.condition, job.country)
            first = job.first_option
            if first is not None:
                # All ten first-choice prompts precede the conditional blocks.
                first_mean = fmean(first_probs[key, first])
            for ch, opt in mapping.items():
                prob = raw[ch] / mass
                joint, index = "", ""
                if rule == "rank_two":
                    if first is None:
                        first_probs[key, opt].append(prob)
                    else:
                        joint = first_mean * prob
                        post = spec["post_materialist"]
                        index = 1 + int(post[first]) + int(post[opt])
                yield dict(
                    model=model_id, country=job.country, condition=job.condition,
                    question=job.question, order_id=job.order_id, position=ch,
                    option=opt, answer=spec["options"][opt], k=len(mapping),
                    letter_mass=mass, prob_raw=raw[ch], prob=prob,
                    map_only=rule != "single", subquestion=job.subquestion,
                    step=2 if first is not None else 1, first_option=first,
                    joint_prob=joint, index_score=index,
                )
        print(f"Scored {start + len(batch)}/{len(jobs)}", end="\r", flush=True)
    print()


def summarise(rows, questions):
    """One model, country, condition and question, across all shuffles."""
    base = {k: rows[0][k] for k in ("model", "country", "condition", "question", "map_only")}
    spec = questions[base["question"]]
    rule = spec.get("rule", "single")
    expected = ""
    if rule == "rank_two":
        # Average the six conditional orders of each pair before pooling by score.
        labels = {1: "Materialist", 2: "Mixed", 3: "Post-materialist"}
        means = defaultdict(float)
        pairs = defaultdict(list)
        for row in rows:
            if row["step"] == 2:
                pair = row["first_option"], row["option"], row["index_score"]
                pairs[pair].append(row["joint_prob"])
        for (_, _, score), values in pairs.items():
            means["", score] += fmean(values)
        expected = sum(s * means["", s] for s in labels)
    else:
        labels = dict(enumerate(spec["options"]))
        probabilities = defaultdict(list)
        for row in rows:
            probabilities[row["subquestion"], row["option"]].append(row["prob"])
        means = {key: fmean(values) for key, values in probabilities.items()}
        if rule == "autonomy":
            # Yes is option 0 regardless of its shuffled letter. Linearity of
            # expectation requires no independence assumption across qualities.
            expected = sum(info["weight"] * means[code, 0]
                           for code, info in spec["qualities"].items())

    for code in spec.get("qualities", {"": None}):
        for opt, answer in labels.items():
            yield dict(**base, subquestion=code, option=opt, answer=answer,
                       mean_prob=means[code, opt], index_mean=expected)


def save_results(rows, questions, directory):
    """Keep incomplete CSVs separate from finished runs."""
    directory.mkdir(parents=True, exist_ok=True)
    raw_path = directory / "raw.csv.part"
    dist_path = directory / "distributions.csv.part"
    groups = defaultdict(list)
    with raw_path.open("w", newline="", encoding="utf-8") as file:
        writer = None
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            groups[row["model"], row["country"], row["condition"], row["question"]].append(row)

    fields = ["model", "country", "condition", "question", "option", "answer",
              "mean_prob", "map_only", "subquestion", "index_mean"]
    with dist_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for group in groups.values():
            writer.writerows(summarise(group, questions))
    raw_path.replace(directory / "raw.csv")
    dist_path.replace(directory / "distributions.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results",
                        help="Parent of the qwen/ and llama/ output folders")
    parser.add_argument("--single-only", action="store_true",
                        help="Omit the two map-only indices (Y002 and Y003)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview the prompt design without loading weights or writing CSVs")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    if args.single_only:
        questions = {key: spec for key, spec in questions.items()
                     if spec.get("rule", "single") == "single"}
    model_id = MODELS[args.model]
    jobs = list(make_prompts(questions))
    print(f"{model_id}: {len(questions)} questions, {len(jobs):,} planned prompts")
    if args.dry_run:
        print("Preview only. Showing the first option order under the neutral condition.")
        for job in jobs:
            if job.condition == "neutral" and job.order_id == 0:
                spec = questions[job.question]
                chat, _ = make_chat(job, spec)
                label = job.question
                if job.first_option is not None:
                    label += f" (second choice after {spec['options'][job.first_option]})"
                elif spec.get("rule") == "rank_two":
                    label += " (first choice)"
                elif job.subquestion:
                    label += f" ({job.subquestion})"
                print(f"\n{label}")
                for message in chat:
                    print(f"[{message['role']}] {message['content']}")
        return

    directory = args.output_dir / args.model
    if any((directory / name).exists() for name in ("raw.csv", "distributions.csv")):
        parser.error(f"Existing results in {directory}. Use --output-dir for a new run.")
    score = load_scorer(model_id)
    rows = collect(jobs, questions, score, model_id, args.batch_size)
    save_results(rows, questions, directory)
    print(f"Saved raw.csv and distributions.csv in {directory}")


if __name__ == "__main__":
    main()
