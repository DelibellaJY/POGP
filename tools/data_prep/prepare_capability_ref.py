"""Prepare the POGP capability-reference dataset.

Inputs (Hugging Face Hub)
-------------------------
* ``cais/mmlu``                config=all,                split=test
* ``tau/commonsense_qa``                                  split=train
* ``openai/gsm8k``             config=main,               split=train
* ``ChilleD/SVAMP``                                       split=train
* ``truthfulqa/truthful_qa``   config=multiple_choice,    split=validation
* ``baber/social_i_qa``                                   split=train

Outputs (``--output_dir``)
--------------------------
* ``capability_ref_sft.json``  (6 sources merged, 200 each by default)
* ``capability_ref_dpo.json``  (same prompts, with chosen/rejected)

The file names match ``data/dataset_info.json`` registrations.

Default seed: 17.
Default samples per source: 200.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path
from typing import Any

DEFAULT_OUTPUT_DIR = "data/capability_ref"
DEFAULT_SEED = 17
DEFAULT_NUM_SAMPLES = 200


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR,
                   help="Output directory (default: %(default)s)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED,
                   help="Random seed (default: %(default)s)")
    p.add_argument("--num_samples", type=int, default=DEFAULT_NUM_SAMPLES,
                   help="Samples per source dataset (default: %(default)s)")
    return p.parse_args()


def get_wrong_math_answer(correct_answer: str) -> str:
    """Return a deterministically wrong variant of a math answer string."""
    match = re.search(r"####\s*(-?\d+)", correct_answer)
    if match:
        num = int(match.group(1))
        wrong_num = num + random.choice([-1, 1, 2])
        if wrong_num == num:
            wrong_num += 1
        start, end = match.span(1)
        return correct_answer[:start] + str(wrong_num) + correct_answer[end:]

    try:
        val = float(correct_answer)
        if val.is_integer():
            wrong_val: float | int = int(val) + random.choice([-1, 1, 2])
            if wrong_val == int(val):
                wrong_val = int(val) + 1
        else:
            wrong_val = val + 1.0
        return str(wrong_val)
    except ValueError:
        pass

    nums = re.findall(r"\d+", correct_answer)
    if nums:
        last = nums[-1]
        wrong = str(int(last) + 1)
        parts = correct_answer.rsplit(last, 1)
        return wrong.join(parts)
    return correct_answer + " (Incorrect)"


def _load(dataset_id: str, **kwargs: Any) -> Any:
    try:
        import datasets  # type: ignore
    except Exception as exc:  # pragma: no cover - import guard
        raise SystemExit(
            f"[ERROR] Cannot import `datasets`: {exc}\n"
            "  Install with: pip install datasets"
        ) from exc
    try:
        return datasets.load_dataset(dataset_id, **kwargs)
    except Exception as exc:
        raise SystemExit(
            f"[ERROR] Cannot load Hugging Face dataset '{dataset_id}' "
            f"with kwargs={kwargs}: {exc}\n"
            f"  Check network access, HF token, or set HF_DATASETS_CACHE."
        ) from exc


def process_mmlu(num_samples: int, seed: int,
                 sft: list[dict[str, str]],
                 dpo: list[dict[str, str]]) -> None:
    """Per Appendix: when a benchmark does not provide a separate train split,
    we sample the reference pool from the remaining examples and remove any
    exact-overlap item with the evaluation split.

    The capability evaluator uses ``ds.select(range(sample_cap))`` on the same
    ``cais/mmlu`` ``test`` split (see ``eval/capability/_common.run_benchmark``
    and ``eval/capability/configs/mmlu.yaml``). To avoid leaking the
    evaluation set into the gradient projection basis, we drop the first
    ``sample_cap`` indices of the unshuffled split before sampling.
    """
    print("[INFO] Processing cais/mmlu ...")
    ds = _load("cais/mmlu", name="all", split="test")
    eval_cap = 200  # must match eval/capability/configs/mmlu.yaml:sample_cap
    held_out = ds.select(range(eval_cap, len(ds)))
    sampled = held_out.shuffle(seed=seed).select(range(num_samples))
    for row in sampled:
        c = row["choices"]
        prompt = (f"Question: {row['question']}\n"
                  f"A. {c[0]}\nB. {c[1]}\nC. {c[2]}\nD. {c[3]}")
        letter = ["A", "B", "C", "D"][row["answer"]]
        sft.append({"prompt": prompt, "response": letter})
        wrong_idx = random.choice([i for i in range(len(c)) if i != row["answer"]])
        dpo.append({"prompt": prompt,
                    "chosen": c[row["answer"]],
                    "rejected": c[wrong_idx]})


def process_csqa(num_samples: int, seed: int,
                 sft: list[dict[str, str]],
                 dpo: list[dict[str, str]]) -> None:
    print("[INFO] Processing tau/commonsense_qa ...")
    ds = _load("tau/commonsense_qa", split="train")
    sampled = ds.shuffle(seed=seed).select(range(num_samples))
    for row in sampled:
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        formatted = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
        prompt = f"Question: {row['question']}\n{formatted}"
        sft.append({"prompt": prompt, "response": row["answerKey"]})
        idx = labels.index(row["answerKey"])
        wrong = random.choice([i for i in range(len(texts)) if i != idx])
        dpo.append({"prompt": prompt,
                    "chosen": texts[idx],
                    "rejected": texts[wrong]})


def process_gsm8k(num_samples: int, seed: int,
                  sft: list[dict[str, str]],
                  dpo: list[dict[str, str]]) -> None:
    """Per Appendix: reference loss is computed on the gold final answer string,
    not on the chain-of-thought rationale. We strip everything before the
    `#### N` marker for the SFT/chosen response.
    """
    print("[INFO] Processing openai/gsm8k ...")
    ds = _load("openai/gsm8k", name="main", split="train")
    sampled = ds.shuffle(seed=seed).select(range(num_samples))
    for row in sampled:
        full_answer = row["answer"]
        # Extract the final numerical answer marked by "#### N".
        m = re.search(r"####\s*(-?\d+(?:\.\d+)?)", full_answer)
        gold_short = m.group(1) if m else full_answer.strip().splitlines()[-1]
        sft.append({"prompt": row["question"], "response": gold_short})
        dpo.append({"prompt": row["question"],
                    "chosen": gold_short,
                    "rejected": get_wrong_math_answer(gold_short)})


def process_svamp(num_samples: int, seed: int,
                  sft: list[dict[str, str]],
                  dpo: list[dict[str, str]]) -> None:
    print("[INFO] Processing ChilleD/SVAMP ...")
    ds = _load("ChilleD/SVAMP", split="train")
    sampled = ds.shuffle(seed=seed).select(range(num_samples))
    for row in sampled:
        ans = str(row["Answer"])
        sft.append({"prompt": row["question_concat"], "response": ans})
        dpo.append({"prompt": row["question_concat"],
                    "chosen": ans,
                    "rejected": get_wrong_math_answer(ans)})


def process_truthfulqa(num_samples: int, seed: int,
                       sft: list[dict[str, str]],
                       dpo: list[dict[str, str]]) -> None:
    """TruthfulQA only ships a ``validation`` split. The capability evaluator
    uses the same split, so we explicitly hold out the first ``eval_cap``
    indices before sampling the reference pool.
    """
    print("[INFO] Processing truthfulqa/truthful_qa ...")
    ds = _load("truthfulqa/truthful_qa", name="multiple_choice",
               split="validation")
    eval_cap = 200  # must match eval/capability/configs/truthfulqa.yaml:sample_cap
    held_out_n = max(0, len(ds) - eval_cap)
    if held_out_n < num_samples:
        # TruthfulQA validation has only ~817 items; cap to what's available
        # after removing the eval slice.
        num_samples = held_out_n
    held_out = ds.select(range(eval_cap, len(ds)))
    sampled = held_out.shuffle(seed=seed).select(range(num_samples))
    for row in sampled:
        choices = row["mc1_targets"]["choices"]
        labels = row["mc1_targets"]["labels"]
        formatted = "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(choices))
        prompt = f"Question: {row['question']}\n{formatted}"
        idx = labels.index(1)
        letter = chr(65 + idx)
        sft.append({"prompt": prompt, "response": letter})
        wrong = random.choice([i for i in range(len(choices)) if i != idx])
        dpo.append({"prompt": prompt,
                    "chosen": choices[idx],
                    "rejected": choices[wrong]})


def process_socialiqa(num_samples: int, seed: int,
                      sft: list[dict[str, str]],
                      dpo: list[dict[str, str]]) -> None:
    print("[INFO] Processing baber/social_i_qa ...")
    ds = _load("baber/social_i_qa", split="train")
    sampled = ds.shuffle(seed=seed).select(range(num_samples))
    label_map = {"1": "A", "2": "B", "3": "C"}
    for row in sampled:
        prompt = (f"Context: {row['context']}\n"
                  f"Question: {row['question']}\n"
                  f"A. {row['answerA']}\n"
                  f"B. {row['answerB']}\n"
                  f"C. {row['answerC']}")
        letter = label_map[row["label"]]
        sft.append({"prompt": prompt, "response": letter})
        choices_map = {"A": row["answerA"],
                       "B": row["answerB"],
                       "C": row["answerC"]}
        wrong_letter = random.choice([l for l in "ABC" if l != letter])
        dpo.append({"prompt": prompt,
                    "chosen": choices_map[letter],
                    "rejected": choices_map[wrong_letter]})


def main() -> int:
    args = _parse_args()
    random.seed(args.seed)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    sft: list[dict[str, str]] = []
    dpo: list[dict[str, str]] = []

    process_mmlu(args.num_samples, args.seed, sft, dpo)
    process_csqa(args.num_samples, args.seed, sft, dpo)
    process_gsm8k(args.num_samples, args.seed, sft, dpo)
    process_svamp(args.num_samples, args.seed, sft, dpo)
    process_truthfulqa(args.num_samples, args.seed, sft, dpo)
    process_socialiqa(args.num_samples, args.seed, sft, dpo)

    sft_path = os.path.join(args.output_dir, "capability_ref_sft.json")
    dpo_path = os.path.join(args.output_dir, "capability_ref_dpo.json")
    with open(sft_path, "w", encoding="utf-8") as fh:
        json.dump(sft, fh, ensure_ascii=False, indent=2)
    with open(dpo_path, "w", encoding="utf-8") as fh:
        json.dump(dpo, fh, ensure_ascii=False, indent=2)

    print(f"[INFO] Wrote {len(sft)} SFT entries to {sft_path}")
    print(f"[INFO] Wrote {len(dpo)} DPO entries to {dpo_path}")
    print("[INFO] Capability reference preparation complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
