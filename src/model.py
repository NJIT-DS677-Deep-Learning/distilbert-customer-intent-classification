
import torch
import torch.nn as nn

from transformers import AutoModel


MODEL_NAME = "distilbert/distilbert-base-uncased"


class DualHeadDistilBERT(nn.Module):
    """Multi-task DistilBERT for category and intent classification."""

    def __init__(
        self,
        num_categories=11,
        num_intents=27,
        dropout=0.1,
        model_name=MODEL_NAME
    ):
        super().__init__()

        # Shared pretrained transformer encoder
        self.encoder = AutoModel.from_pretrained(
            model_name
        )

        hidden_size = self.encoder.config.hidden_size

        # Shared dropout layer
        self.dropout = nn.Dropout(dropout)

        # Category classification head
        self.category_classifier = nn.Linear(
            hidden_size,
            num_categories
        )

        # Intent classification head
        self.intent_classifier = nn.Linear(
            hidden_size,
            num_intents
        )

        # Classification loss
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(
        self,
        input_ids,
        attention_mask,
        category_labels=None,
        intent_labels=None
    ):

        # Generate contextual token representations
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # Extract the first token representation
        pooled_output = outputs.last_hidden_state[:, 0, :]

        pooled_output = self.dropout(pooled_output)

        # Generate predictions from both heads
        category_logits = self.category_classifier(
            pooled_output
        )

        intent_logits = self.intent_classifier(
            pooled_output
        )

        result = {
            "category_logits": category_logits,
            "intent_logits": intent_logits
        }

        # Calculate combined loss during training
        if (
            category_labels is not None
            and intent_labels is not None
        ):

            category_loss = self.loss_fn(
                category_logits,
                category_labels
            )

            intent_loss = self.loss_fn(
                intent_logits,
                intent_labels
            )

            total_loss = (
                0.5 * category_loss
                + 0.5 * intent_loss
            )

            result["loss"] = total_loss
            result["category_loss"] = category_loss
            result["intent_loss"] = intent_loss

        return result


def get_device():
    """Select the best available computing device."""

    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def count_parameters(model):
    """Count total and trainable model parameters."""

    total = sum(
        p.numel() for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return total, trainable


def test_model():
    """Verify the architecture with sample inputs."""

    from transformers import AutoTokenizer

    device = get_device()

    print("\nMODEL CONFIGURATION")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Pretrained model: {MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = DualHeadDistilBERT().to(device)

    total, trainable = count_parameters(model)

    print(f"Total parameters: {total:,}")
    print(f"Trainable parameters: {trainable:,}")

    messages = [
        "I need to cancel my order.",
        "How can I reset my password?"
    ]

    inputs = tokenizer(
        messages,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    model.eval()

    with torch.no_grad():

        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        )

    print("\nFORWARD PASS TEST")
    print("=" * 60)

    print(
        "Input shape:",
        inputs["input_ids"].shape
    )

    print(
        "Category logits shape:",
        outputs["category_logits"].shape
    )

    print(
        "Intent logits shape:",
        outputs["intent_logits"].shape
    )

    assert outputs["category_logits"].shape == (2, 11)
    assert outputs["intent_logits"].shape == (2, 27)

    print("\nMODEL ARCHITECTURE TEST PASSED")
    print("=" * 60)


if __name__ == "__main__":
    test_model()
