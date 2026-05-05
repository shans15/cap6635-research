# Few-Shot and Zero-Shot LLM Classification of Financial Relief Proxy Labels Under Cross-Product Domain Shift in CFPB Complaints

**Sarthak Hans** — Department of Electrical Engineering and Computer Science, Florida Atlantic University

---

## Problem

The Consumer Financial Protection Bureau (CFPB) receives hundreds of thousands of consumer financial complaint narratives each year. This paper tackles two challenges in automatically classifying these complaints:

1. **Severe class imbalance** — 93.5% of mortgage complaints are resolved with explanation only, making standard accuracy metrics misleading.
2. **Cross-product domain shift** — models trained on credit card complaints may not generalize to mortgage complaints due to differences in vocabulary, complaint patterns, and regulatory context.

The goal is to classify complaint narratives into three financial relief proxy labels — *low distress* (explanation only), *moderate distress* (non-monetary relief), and *high distress* (monetary relief) — using only credit card data for training and mortgage data for testing.

---

## What Was Discovered

- Classical TF-IDF models (Naive Bayes, Logistic Regression, LinearSVC) achieve misleadingly high accuracy (up to 93.5%) on imbalanced mortgage data but collapse on minority relief classes.
- Under balanced evaluation, **Claude Haiku (zero-shot) outperforms all classical models** with macro F1 of 0.348 vs. 0.344 for Logistic Regression.
- A **binary reformulation** (any relief vs. explanation only) reveals a sharper LLM advantage: Claude few-shot reaches a relief-class F1 of **0.702** vs. 0.404 for Logistic Regression.
- A few-shot domain ablation shows **negligible difference** between using credit card vs. mortgage examples (ΔF1 = −0.001), suggesting proxy-label ambiguity is a bigger bottleneck than domain vocabulary mismatch.
- **State-level fairness analysis** reveals geographic performance disparities of up to 17 macro F1 points across U.S. states.

LLMs are not a universal replacement for classical models on fine-grained proxy-label classification, but provide meaningful advantages for broader binary relief detection.
