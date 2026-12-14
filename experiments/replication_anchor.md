# Replication Anchor

## 1. Objective

The objective of this replication anchor is to establish a reference performance level for DistilBERT on the Bitext Customer Support Dataset and compare it with our independently implemented dual-head classification model.

## 2. Original Architecture Reference

Sanh, V., Debut, L., Chaumond, J., and Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter.

Paper: https://arxiv.org/abs/1910.01108

Our implementation extends the pretrained DistilBERT encoder by adding two classification heads for customer support category and intent prediction.

## 3. External Performance Reference

Model: Kaave19/distilbert-customer-support-intent

Source: https://huggingface.co/Kaave19/distilbert-customer-support-intent

The external model uses DistilBERT for 27 class customer support intent classification and identifies the Bitext Customer Support Dataset as its training dataset.

Its model card reports the following evaluation results:

- Test accuracy: 99.81%
- Test macro F1: 99.81%
- Test weighted F1: 99.81%

## 4. Independent Experimental Results

Our implementation uses a shared DistilBERT encoder with separate category and intent classification heads.

After preprocessing and duplicate removal, the dataset contained 24,274 customer messages. The dataset was divided into stratified training, validation, and test sets using random seed 42.

Our model was trained for three epochs using Wulver's GPU computing resources. The best checkpoint was selected using validation intent macro F1.

| Metric | External DistilBERT | Our Dual-head DistilBERT |
|---|---:|---:|
| Intent classes | 27 | 27 |
| Test accuracy | 99.81% | 99.92% |
| Test macro F1 | 99.81% | 99.89% |

Our model achieved an approximately 0.08 percentage point higher intent macro F1 than the external reported result.

## 5. Interpretation and Limitations

Our experimental results are consistent with the high classification performance reported by another DistilBERT implementation using the Bitext dataset.

However, the external model card does not provide sufficient information to establish identical preprocessing, dataset splits, hyperparameters, or training conditions. Its results are self reported and are not presented as a peer reviewed benchmark.

Consequently, this comparison establishes a reference performance anchor rather than an exact reproduction of the external experiment. The numerical difference cannot establish that our architecture is superior under equivalent experimental conditions.

The controlled comparison with our TF-IDF and logistic regression baseline remains the primary evaluation of our original research claim.

## 6. Conclusion

Our independent experiment establishes a test intent macro F1 of 99.89% for dual-head DistilBERT on our processed Bitext dataset and held-out test split.

The reference comparison suggests that near perfect performance on the original dataset is achievable with DistilBERT. Our perturbation experiment extends this evaluation by examining whether this performance is maintained when customer messages are paraphrased.