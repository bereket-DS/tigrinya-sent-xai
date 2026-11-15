from pathlib import Path
import pandas as pd
from transformers import AutoTokenizer

MODEL_NAME = "fgaim/tiroberta-base"
DATA_PATH = Path("data/processed/transformer/train.csv")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
df = pd.read_csv(DATA_PATH, sep=";", encoding="utf-8-sig")

print("Model:", MODEL_NAME)
print("Training examples:", len(df))
print("Tokenizer vocabulary size:", tokenizer.vocab_size)

# Inspect a small sample of actual Tigrinya texts.
sample = df["text"].dropna().sample(
    n=min(10, len(df)), random_state=42
)

token_lengths = []
unknown_counts = []

for i, text in enumerate(sample, start=1):
    encoded = tokenizer(
        str(text),
        add_special_tokens=True,
        truncation=False,
    )

    tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"])
    token_lengths.append(len(encoded["input_ids"]))
    unknown_counts.append(tokens.count(tokenizer.unk_token))

    print(f"\nExample {i}")
    print("Text:", text)
    print("Token count:", len(tokens))
    print("Tokens:", tokens)

print("\n--- Summary ---")
print("Mean token count:", round(sum(token_lengths) / len(token_lengths), 2))
print("Maximum token count:", max(token_lengths))
print("Examples with [UNK]:", sum(count > 0 for count in unknown_counts))
