# Experimental Analysis and Findings

## 1. Original Claim

I claim that fine-tuned DistilBERT achieves a macro F1-score at least 5 percentage points higher than a TF-IDF + logistic regression baseline for customer intent classification, and we will test this claim on the Bitext Customer Support Dataset.

## 2. Original Test Performance

Both models were evaluated using the held-out test dataset of 2,428 customer messages.

| Model | Category Macro F1 | Intent Macro F1 |
|---|---:|---:|
| TF-IDF + Logistic Regression | 99.84% | 99.32% |
| Dual-head DistilBERT | 100.00% | 99.89% |

DistilBERT achieved an intent macro F1 improvement of approximately 0.57 percentage points. Therefore, the original claim was not supported.

The baseline's performance also introduced a ceiling effect. With an existing macro F1 of 99.32%, the maximum possible improvement was approximately 0.68 percentage points.

## 3. Perturbation Study

A stratified sample of 270 messages was selected from the held-out test dataset using random seed 42. Each of the 27 intent classes contributed 10 messages.

ChatGPT generated paraphrases intended to preserve the original meaning while changing vocabulary and sentence structure. Both trained models were evaluated on the original and paraphrased messages without additional training.

### Intent Classification

| Model | Original Macro F1 | Paraphrased Macro F1 | F1 Degradation |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | 97.77% | 57.31% | 40.46 pp |
| Dual-head DistilBERT | 99.63% | 84.90% | 14.73 pp |

DistilBERT achieved a 27.59-percentage-point macro F1 advantage on paraphrased messages and experienced 25.73 percentage points less performance degradation.

### Category Classification

| Model | Original Macro F1 | Paraphrased Macro F1 | F1 Degradation |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | 99.39% | 69.74% | 29.65 pp |
| Dual-head DistilBERT | 100.00% | 86.97% | 13.03 pp |

DistilBERT demonstrated greater robustness at both classification levels.

## 4. Per-Intent Analysis

DistilBERT correctly classified all 10 paraphrased messages in 12 intent classes, compared with four classes for the baseline.

The largest accuracy improvements were:

| Intent | Baseline | DistilBERT | Improvement |
|---|---:|---:|---:|
| edit_account | 20% | 100% | 80 pp |
| get_invoice | 10% | 90% | 80 pp |
| complaint | 20% | 80% | 60 pp |
| set_up_shipping_address | 0% | 60% | 60 pp |
| track_refund | 40% | 90% | 50 pp |
| recover_password | 50% | 100% | 50 pp |
| newsletter_subscription | 50% | 100% | 50 pp |

These findings are consistent with the benefits of contextual language representations when customer messages contain unfamiliar expressions.

## 5. Failure Analysis

Despite its stronger performance, DistilBERT misclassified 40 paraphrased messages, compared with 106 for the baseline. This represents approximately 62.3% fewer intent classification errors.

DistilBERT's most difficult paraphrased intent classes included cancel_order, delivery_options, check_refund_policy, and set_up_shipping_address.

### Example 1: Unfamiliar Expressions

Sample P003 replaced "canceling purchase" with "calling off purchase." DistilBERT correctly classified the original message as cancel_order but classified the paraphrased message as track_order.

### Example 2: Related Intent Classes

Sample P023 replaced "updating the shipping address" with "change where my shipment is sent." The model incorrectly predicted delivery_options instead of change_shipping_address.

### Example 3: Ambiguous Language

Sample P035 replaced "cancellation penalty" with "Cost of backing out." The model predicted registration_problems instead of check_cancellation_fee. The paraphrase's reduced specificity may have contributed to the error.

These examples suggest that contextual representations improve robustness but do not eliminate difficulties associated with unfamiliar expressions, overlapping intent classes, and ambiguous language.

## 6. Limitations

- The original dataset contains template-based customer messages, potentially contributing to unusually high classification performance.
- Exact duplicate removal does not guarantee the absence of near-duplicate sentence structures across dataset splits.
- The perturbation study included only 270 messages, with 10 examples per intent.
- Paraphrases were AI-generated and remained pending independent human semantic review at the time of evaluation.
- Only one training seed was evaluated.
- The experiment compares complete model architectures and does not isolate contextual representations as the sole cause of improved robustness.
- The results should not be interpreted as verified performance on naturally collected customer conversations.

## 7. Conclusion and Future Work

The original five-percentage-point improvement claim was not supported on the unmodified test dataset. However, the perturbation experiment revealed a substantial performance advantage for DistilBERT when customer messages were expressed differently.

Future work could investigate human-generated paraphrases, naturally collected customer messages, template-disjoint dataset splits, multiple training seeds, and additional linguistic perturbations. Confidence-based classification and human-agent escalation could also be explored for ambiguous customer requests.

The findings highlight the importance of evaluating classification models beyond conventional held-out test accuracy.