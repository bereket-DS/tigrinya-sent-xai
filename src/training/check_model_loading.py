from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

MODELS = [
    "bert-base-multilingual-cased",
    "fgaim/tiroberta-base",
]

for name in MODELS:
    print(f"\n{'=' * 60}")
    print(f"Checking: {name}")

    try:
        tokenizer = AutoTokenizer.from_pretrained(name)
        config = AutoConfig.from_pretrained(name)

        model = AutoModelForSequenceClassification.from_pretrained(
            name,
            num_labels=2,
        )

        print("Architecture:", config.model_type)
        print("Tokenizer loaded:", tokenizer.__class__.__name__)
        print("Model loaded:", model.__class__.__name__)
        print("Parameters:", f"{sum(p.numel() for p in model.parameters()):,}")
        print("Maximum positions:", config.max_position_embeddings)
        print("READY")
        del model

    except Exception as exc:
        print("FAILED:", repr(exc))
