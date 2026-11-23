**Student Name:** Winifred Imade Ogbeiwi

**Student ID:** 70126

## 1. Problem Statement

Lawyers spend hundreds of hours manually reviewing contracts and sorting clauses. This project builds a lightweight, AI system to automatically classify contract text snippets into legal categories (e.g., termination, liability, governing law) so legal teams can search and audit documents instantly without sending sensitive data to external servers.

## 2. Dataset

* **Dataset Name:** LEDGAR (LexGLUE benchmark)
* **Source:** Hugging Face (`coastalcph/lex_glue`, subset `ledgar`)
* **License:** CC BY 4.0
* **Size & Structure:** 80,000 total provisions (60,000 train, 10,000 validation, 10,000 test).
* **Inputs & Outputs:** Input contract text passages mapped to 100 legal provision categories.
* **Known Biases:** Dataset consists strictly of English-language SEC corporate filing

## 3. Success Metric

* **Primary Metric:** Micro F1 score ($\ge 80\%$) and overall classification accuracy.
* **Secondary Metric:** Median single-sample inference latency (over 100 runs) and final model binary size on disk.


## 4. Deployment Constraints

* **Inference Latency:** $\le 50\text{ ms}$ per single sample (batch size = 1).

* **Model Size:** $\le 5\text{ MB}$ saved file size on disk.


## 5. Planned Optimization Strategy

* **Quantization & Distillation:** Knowledge distillation from a fine-tuned BERT baseline into a lightweight student model (or TF-IDF feature extractor + MLP), followed by 8-bit dynamic integer quantization (INT8) to satisfy the sub-5 MB memory footprint and sub-50 ms latency threshold.