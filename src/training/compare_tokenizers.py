import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoConfig

DATA_PATH = "data/processed/transformer/train.csv"

MODELS = [
    "bert-base-multilingual-cased",
    "xlm-roberta-base",
    "fgaim/tiroberta-base",
]

df = pd.read_csv(DATA_PATH, sep=";", encoding="utf-8-sig")
texts = (
    df["text"]
    .dropna()
    .sample(n=min(2000, len(df)), random_state=42)
    .astype(str)
    .tolist()
)

for model_name in MODELS:
    print(f"\n{'=' * 65}")
    print("MODEL:", model_name)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    config = AutoConfig.from_pretrained(model_name)

    lengths = []
    unknown_examples = 0
    unknown_tokens = 0
    content_tokens = 0

    for text in texts:
        ids = tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
        )["input_ids"]

        # [UNK] is itself a "special" token, so keep it when stripping
        # special tokens; otherwise the unknown-token rate is always 0.
        special_ids = set(tokenizer.all_special_ids) - {tokenizer.unk_token_id}
        content_ids = [i for i in ids if i not in special_ids]

        lengths.append(len(ids))
        content_tokens += len(content_ids)

        if tokenizer.unk_token_id is not None:
            count = sum(i == tokenizer.unk_token_id for i in content_ids)
            unknown_tokens += count
            if count:
                unknown_examples += 1

    print("Architecture:", config.model_type)
    print("Vocabulary size:", tokenizer.vocab_size)
    print("Examples:", len(texts))
    print("Mean token length:", round(float(np.mean(lengths)), 2))
    print("Median token length:", int(np.median(lengths)))
    print("95th percentile:", int(np.percentile(lengths, 95)))
    print("Maximum token length:", max(lengths))
    print("Examples with unknown tokens:",
          f"{unknown_examples}/{len(texts)}")
    print("Unknown-token rate:",
          f"{unknown_tokens / max(content_tokens, 1):.2%}")

