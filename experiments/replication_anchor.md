# Replication Anchor: DistilBERT Customer Intent Classification

## Objective

The objective of this replication anchor is to establish a reference point for evaluating the performance of our dual-head DistilBERT model on the Bitext Customer Support Dataset.

## Academic Foundation

Sanh et al. (2019) introduced DistilBERT as a compressed version of BERT that uses knowledge distillation to reduce model size and computational requirements while retaining much of BERT's language understanding capability.

Our implementation extends the pretrained DistilBERT encoder by introducing two classification heads for simultaneous customer category and intent classification.

## External Reference Benchmark

A publicly available DistilBERT customer support intent classifier published by Kaave19 on Hugging Face uses the Bitext Customer Support Dataset for 27-class intent classification.

The model reports a test accuracy of 99.81% and a test macro F1-score of 99.81%.

## Experimental Configuration

- Dataset: Bitext Customer Support LLM Chatbot Training Dataset
- Original dataset size: 26,872 records
- Cleaned dataset size: 24,274 records
- Training records: 19,419
- Validation records: 2,427
- Testing records: 2,428
- Category classes: 11
- Intent classes: 27
- Pretrained encoder: distilbert-base-uncased
- Classification heads: 2
- Epochs: 3
- Batch size: 16
- Learning rate: 2e-5
- Maximum sequence length: 128
- Random seed: 42
- Optimizer: AdamW
- Computing environment: NJIT Wulver HPC
- SLURM job ID: 1778301

## Results

| Metric | External DistilBERT | Our Dual-Head DistilBERT |
|---|---:|---:|
| Intent accuracy | 99.81% | 99.92% |
| Intent macro F1 | 99.81% | 99.89% |

Our model achieved an intent macro F1-score approximately 0.08 percentage points higher than the external reference.

## Discussion

The results demonstrate that our dual-head implementation achieves performance consistent with another publicly available DistilBERT model trained on the same dataset. Additionally, our implementation performs category classification alongside intent classification.

However, the external model card does not provide sufficient details about its preprocessing procedure, dataset splits, or training hyperparameters. Therefore, this comparison establishes a dataset-level performance reference rather than an exact experimental replication.

The unusually high performance of both models may also reflect the structured and template-based nature of the Bitext dataset. Although identical customer messages were removed during preprocessing, similarities between training and testing messages may remain.

The subsequent perturbation study will investigate whether model performance remains consistent when customer messages are paraphrased while preserving their original intent.

## References

1. Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. https://arxiv.org/abs/1910.01108

2. Kaave19. DistilBERT Customer Support Intent Classifier. Hugging Face. https://huggingface.co/Kaave19/distilbert-customer-support-intent

3. Bitext. Bitext Customer Support LLM Chatbot Training Dataset. https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset