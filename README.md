# Customer Support Intent Classification Using Dual-Head DistilBERT

**NJIT | DS677 Deep Learning | Fall 2026**

## Research Claim

I claim that fine-tuned DistilBERT achieves a macro F1-score at least 5 percentage points higher than a TF-IDF + logistic regression baseline for customer intent classification, and we will test this claim on the Bitext Customer Support Dataset.

## Project Overview

This project investigates the effectiveness of fine-tuned DistilBERT for customer support classification. The implementation uses a shared pretrained DistilBERT encoder with two classification heads to predict both the broader customer support category and the specific customer intent.

The project compares DistilBERT with a traditional TF-IDF and logistic regression baseline and examines how both models respond to changes in customer language through a controlled paraphrasing experiment.

## Dataset

[Bitext Customer Support Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)

| Dataset Property | Value |
|---|---:|
| Original records | 26,872 |
| Records after preprocessing | 24,274 |
| Training records | 19,419 |
| Validation records | 2,427 |
| Test records | 2,428 |
| Category classes | 11 |
| Intent classes | 27 |
| Random seed | 42 |

Preprocessing includes whitespace normalization, duplicate removal, label encoding, and stratified dataset splitting.

## Model Architecture

### Baseline

- TF-IDF vectorization
- Unigram and bigram features
- Independent logistic regression classifiers for category and intent
- Regularization parameter selection using validation macro F1

### Dual-Head DistilBERT

- Pretrained DistilBERT encoder
- Shared contextual representation
- Category classification head with 11 output classes
- Intent classification head with 27 output classes
- Combined cross-entropy loss with equal task weighting
- 66,392,102 trainable parameters

## Training Configuration

| Parameter | Value |
|---|---|
| Pretrained model | distilbert-base-uncased |
| Epochs | 3 |
| Batch size | 16 |
| Learning rate | 2e-5 |
| Maximum sequence length | 128 |
| Dropout | 0.1 |
| Optimizer | AdamW |
| Weight decay | 0.01 |
| Random seed | 42 |
| Checkpoint selection | Validation intent macro F1 |

DistilBERT training was conducted using NJIT's Wulver HPC GPU resources through a SLURM batch job.

## Experimental Results

### Original Held-Out Test Dataset

| Metric | TF-IDF + Logistic Regression | DistilBERT |
|---|---:|---:|
| Category accuracy | 99.79% | 100.00% |
| Category macro F1 | 99.84% | 100.00% |
| Intent accuracy | 99.38% | 99.92% |
| Intent macro F1 | 99.32% | 99.89% |

DistilBERT achieved an approximately 0.57-percentage-point improvement in intent macro F1.

The original five-percentage-point claim was not supported.

### Perturbation Study

A stratified sample of 270 held-out customer messages was selected, with 10 examples per intent class. ChatGPT generated paraphrases intended to preserve the original intent while modifying vocabulary and sentence structure.

Both models were evaluated without additional training.

| Metric | TF-IDF + Logistic Regression | DistilBERT |
|---|---:|---:|
| Original intent macro F1 | 97.77% | 99.63% |
| Paraphrased intent macro F1 | 57.31% | 84.90% |
| Intent macro F1 degradation | 40.46 pp | 14.73 pp |
| Original category macro F1 | 99.39% | 100.00% |
| Paraphrased category macro F1 | 69.74% | 86.97% |
| Paraphrased intent errors | 106 | 40 |

DistilBERT demonstrated a 27.59-percentage-point intent macro F1 advantage on paraphrased messages and experienced 25.73 percentage points less degradation.

These results remain provisional because the AI-generated paraphrases have not completed independent human semantic review.

## Repository Structure

```text
distilbert-customer-intent-classification/
├── src/
│   ├── data_preprocessing.py
│   ├── baseline.py
│   ├── model.py
│   └── train.py
├── experiments/
│   ├── figures/
│   ├── results/
│   ├── perturbation_data/
│   ├── wulver/
│   │   ├── logs/
│   │   └── train.slurm
│   ├── prepare_perturbation.py
│   ├── perturbation.py
│   ├── replication_anchor.md
│   └── analysis.md
├── demo/
│   └── customer_intent_demo.ipynb
├── report/
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/NJIT-DS677-Deep-Learning/distilbert-customer-intent-classification.git

cd distilbert-customer-intent-classification
```

Create the Python environment:

```bash
conda create -n distilbert-project python=3.11 -y

conda activate distilbert-project

python -m pip install -r requirements.txt
```

## Run the Interactive Demo

The trained model artifacts are available through the project's GitHub Release.

[Download trained model artifacts — v1.0.0](https://github.com/NJIT-DS677-Deep-Learning/distilbert-customer-intent-classification/releases/tag/v1.0.0)

Download `customer_intent_models.tar.gz` and extract it into the repository root:

```bash
tar -xzf customer_intent_models.tar.gz
```

Alternatively, using GitHub CLI:

```bash
gh release download v1.0.0 \
    --pattern "customer_intent_models.tar.gz"

tar -xzf customer_intent_models.tar.gz
```

The extracted archive provides the trained baseline models, DistilBERT checkpoint, tokenizer, and model configuration.

Launch Jupyter:

```bash
python -m pip install ipykernel ipywidgets

jupyter notebook demo/customer_intent_demo.ipynb
```

Execute the notebook cells to compare category and intent predictions from both models using example messages or custom customer requests.

Retraining is not required for the demo. Internet access or a cached pretrained DistilBERT encoder may be required during model initialization.

## Reproduce the Experiments

### Dataset Preprocessing

```bash
python src/data_preprocessing.py
```

### Baseline Training

```bash
python src/baseline.py
```

### DistilBERT Training

```bash
python src/train.py \
    --epochs 3 \
    --batch-size 16 \
    --learning-rate 2e-5 \
    --max-length 128 \
    --dropout 0.1 \
    --seed 42
```

### Wulver GPU Training

Configure the SLURM account and environment settings in `experiments/wulver/train.slurm` for the authorized user.

```bash
mkdir -p experiments/wulver/logs

sbatch experiments/wulver/train.slurm
```

The original training job was completed on Wulver under job ID 1778301.

### Perturbation Evaluation

With both trained model artifacts and the processed dataset available, run:

```bash
python experiments/perturbation.py
```

The completed paraphrase dataset is provided in `experiments/perturbation_data/perturbation_sample.csv`.

## Results and Documentation

- [Experimental results](experiments/results/)
- [Experimental figures](experiments/figures/)
- [Replication anchor](experiments/replication_anchor.md)
- [Experimental analysis and limitations](experiments/analysis.md)
- [Wulver batch scripts and logs](experiments/wulver/)
- [Interactive demonstration](demo/customer_intent_demo.ipynb)
- [Project report](report/)

## Limitations and Future Work

The unusually high performance on the original dataset suggests a possible ceiling effect associated with its template-based structure. Exact duplicate removal does not eliminate potential similarities between training and test messages.

Additional limitations include the use of a single training seed, a limited perturbation sample, and AI-generated paraphrases pending independent semantic review.

Future work could investigate naturally collected customer messages, human-generated paraphrases, template-disjoint dataset splits, multiple training seeds, and confidence-based escalation to human customer support agents.

## Conclusion

Although the original research claim was not supported, DistilBERT demonstrated substantially greater robustness than the traditional baseline when customer messages were paraphrased.

The findings emphasize the importance of evaluating deep learning models beyond conventional held-out test performance.

## References

- Sanh, V., Debut, L., Chaumond, J., and Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. https://arxiv.org/abs/1910.01108
- Bitext Customer Support Dataset. https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset
- Pretrained DistilBERT. https://huggingface.co/distilbert/distilbert-base-uncased