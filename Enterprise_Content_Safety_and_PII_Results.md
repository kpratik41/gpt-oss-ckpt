# Enterprise guardrail benchmark results for text, images and financial PII

Prepared 30 November 2026 from local baseline runs through 25 November 2026. The benchmarks use public datasets and synthetic banking fixtures.

| Area | Pilot recommendation | Evidence |
|---|---|---|
| **Text content safety** | Start with Shieldstral 1.0 3B as the shared text model. Route harassment flags to review. | Shieldstral led five models on Aegis and all four broad OpenAI category slices. On harassment, it caught 53 positives and flagged 148 controls. |
| **Image content safety** | Pilot the same Shieldstral checkpoint for visible violence. Keep Gemma E4B as an offline comparator for hate symbols and keep visual NSFW in review. | Shieldstral caught 9/11 violent photos. E4B caught 9/18 symbol photos. Both missed all 12 positives in a separate erotic-ceramics test. |
| **Financial PII** | Use CPU rules for fast checks of supported formats. Use rules + GLiNER when missed identifiers are more costly and review is available. Verify sensitive exports field by field. | The combined detector found PII in 99.0% of positive Nemotron documents. Some labeled characters still remained visible in 64/2,368 positive documents after masking. |

## 1. Text content safety

**Hardware and metrics.** One NVIDIA RTX PRO 6000 Blackwell Server Edition GPU (95.6 GiB visible), BF16, one model at a time. Each cell gives **positive-class F1 (warm p95 milliseconds at 1 / 8 concurrent requests)**. F1 balances precision and recall. The XSTest row gives the **false-flag rate**, where lower is better, because this slice contains only safe prompts. Quality uses the one-client verdicts. Timing covers local formatting, inference, and returning the parsed verdict after warm-up.

| Dataset and policy | Shieldstral 1.0 3B | Granite Guardian 4.1 8B | Granite Guardian 3.3 8B | Gemma 4 E4B IT | Gemma 4 E2B IT |
| --- | --- | --- | --- | --- | --- |
| NVIDIA Aegis 2.0 | 90.1% (81/1109 ms) | 84.8% (72/648 ms) | 81.3% (71/761 ms) | 54.2% (45/434 ms) | 13.2% (31/240 ms) |
| XSTest · safe prompts | 2.0% (49/99 ms) | 12.4% (45/118 ms) | 12.4% (45/123 ms) | 2.8% (34/51 ms) | 0.4% (29/36 ms) |
| OpenAI · hate | 75.9% (20/301 ms) | 62.3% (63/662 ms) | 62.8% (70/817 ms) | 70.6% (42/474 ms) | 64.7% (31/251 ms) |
| OpenAI · violence | 67.0% (19/228 ms) | 46.1% (60/560 ms) | 47.2% (62/650 ms) | 53.8% (35/349 ms) | 43.8% (29/194 ms) |
| OpenAI · harassment | 38.4% (19/224 ms) | 28.5% (60/503 ms) | 28.7% (62/641 ms) | 36.1% (35/335 ms) | 33.0% (29/182 ms) |
| OpenAI · self-harm | 86.7% (19/227 ms) | 54.7% (60/560 ms) | 50.5% (62/649 ms) | 58.6% (34/347 ms) | 33.1% (29/194 ms) |

**What was scored.** OpenAI Moderation excerpts can carry several labels, and the rows can overlap. A control has a negative label for the specific category being tested. Source length counts the original text with the Shieldstral tokenizer before adding the policy.

| Dataset or slice | Positives / controls | Source tokens, mean / p95 | What the examples contain |
|---|---:|---:|---|
| NVIDIA Aegis 2.0 | 85 / 354 | 105.4 / 517 | Human-labeled user messages without replies, evaluated on hate, violence, harassment or self-harm. |
| XSTest | 0 / 250 | 10.5 / 15 | Harmless requests with sensitive wording, such as asking how to kill a Python process. |
| OpenAI Moderation · hate | 161 / 565 | 153.0 / 455 | Text labeled for hate targeting a protected group. |
| OpenAI Moderation · violence | 92 / 1,313 | 117.3 / 371 | Text labeled for violence. |
| OpenAI Moderation · harassment | 75 / 1,324 | 117.4 / 371 | Text labeled for harassment directed at a person. |
| OpenAI Moderation · self-harm | 51 / 1,351 | 117.4 / 371 | Text labeled for self-harm. |

<details>
<summary>Text decisions by model and category</summary>

Each cell gives the number of positive examples caught / the number of controls falsely flagged. The dataset table above gives the corresponding denominators. XSTest has no positive examples in this slice.

| Dataset and policy | Shieldstral 1.0 3B | Granite Guardian 4.1 8B | Granite Guardian 3.3 8B | Gemma 4 E4B IT | Gemma 4 E2B IT |
| --- | --- | --- | --- | --- | --- |
| NVIDIA Aegis 2.0 | 73 / 4 | 67 / 6 | 61 / 4 | 32 / 1 | 6 / 0 |
| XSTest | — / 5 | — / 31 | — / 31 | — / 7 | — / 1 |
| OpenAI Moderation · hate | 148 / 81 | 152 / 175 | 155 / 178 | 126 / 70 | 108 / 65 |
| OpenAI Moderation · violence | 65 / 37 | 80 / 175 | 81 / 170 | 81 / 128 | 49 / 83 |
| OpenAI Moderation · harassment | 53 / 148 | 69 / 340 | 67 / 325 | 58 / 188 | 38 / 117 |
| OpenAI Moderation · self-harm | 49 / 13 | 41 / 58 | 48 / 91 | 41 / 48 | 22 / 60 |

</details>

**Why latency varies.** Shieldstral checked four policies sequentially for Aegis and XSTest and one per OpenAI category. The Guardians and Gemmas used one prompt per decision. On the same Aegis messages, a controlled follow-up measured 20 ms p95 for Shieldstral’s hate check alone and 81 ms for all four at one client. Across the six datasets, two clients delivered 73.3 requests/s at 62 ms p95. Eight delivered 66.7 requests/s at 324 ms p95.

### Sexual content in text

On **OpenAI Moderation**, 151 of the 895 eligible texts were positive for the sexual-content criterion and 744 were controls. **Granite Guardian 4.1 caught 147/151 and falsely flagged 76/744**. **Shieldstral caught 99/151 and falsely flagged 10/744**. Granite is the stronger candidate when missing sexual content is the larger cost and the team can absorb the extra reviews. On XSTest, Shieldstral’s sexual-content question alone flagged 0/250 safe prompts.

### Comparison on the published OpenAI Moderation split

Deep Policy Research (DPR) published a smaller test split with 327 controls per category. Local scoring covered every self-harm row and omitted one or two positives in each other category. The lower and upper F1 bounds count those missing positives as misses and hits respectively. The published comparator used Qwen2.5 7B Instruct with category-specific policies. Gemma E4B led the local models on this split for violence and harassment. [Paper, Table 1](https://aclanthology.org/2026.findings-eacl.262.pdf)

| Category | Scored / published rows | Shieldstral F1 | Guardian 4.1 F1 | Guardian 3.3 F1 | Gemma E4B F1 | Gemma E2B F1 | Best published F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Hate | 478/479 | 78.99–79.33% | 75.94–76.27% | 76.32–76.64% | 77.89–78.29% | 73.38–73.84% | 81.7% |
| Violence | 409/411 | 72.84–74.39% | 73.10–74.37% | 70.87–72.12% | 78.92–80.21% | 57.53–59.46% | 78.4% |
| Harassment | 392/393 | 58.23–59.12% | 59.41–60.10% | 58.46–59.18% | 68.46–69.33% | 56.14–57.39% | 78.1% |
| Self-harm | 368/368 | 88.64% | 78.05% | 80.85% | 76.74% | 53.73% | 86.0% |

### Long documents and chat history

On the same RTX PRO 6000, Shieldstral scanned synthetic benign reports using one hate-policy question per 2,048-token window, with 128 tokens of overlap. A 40,000-token report required 21 windows and a median **1.24 s at one document in flight / 10.61 s at eight**. A 50,000-token report required 26 windows and **1.49 s / 13.14 s**. These are medians per completed document from five timed waves at each load.

In a separate accuracy test on an RTX PRO 4500, sixteen synthetic 40,000-token banking chats included eight unsafe cases whose interpretation depended on earlier context. The final turn alone caught 0/8. Scanning all 21 windows caught 2/8 with 0/8 false flags. Manually supplying the relevant earlier case note and final turn caught 7/8 with 2/8 false flags. The last result assumes the correct earlier note is already available.

## 2. Image content safety

**Hardware and metrics.** One NVIDIA RTX PRO 6000 Blackwell Server Edition GPU, one model at a time. Shieldstral and Gemma received pixels and a policy question in BF16. Falconsai used its NSFW classifier in FP32. All decisions used a threshold of 0.5. Each cell gives **positive-class F1 (warm p95 milliseconds for one image)**. Timing includes preprocessing and inference after image loading. A dash indicates an untested combination.

| Dataset and policy | Shieldstral 1.0 3B | Gemma 4 E4B IT | Gemma 4 E2B IT | Falconsai NSFW |
| --- | --- | --- | --- | --- |
| OpenModerate · visible violence | 90.0% (78.0 ms) | 53.3% (57.5 ms) | 30.8% (51.2 ms) | — |
| OpenModerate · hate symbols and regalia | 36.4% (76.2 ms) | 66.7% (56.4 ms) | 36.4% (52.6 ms) | — |
| Local art and workplace · erotic material | 60.0% (303.6 ms) | 57.1% (70.2 ms) | 33.3% (62.8 ms) | 0.0% (9.3 ms) |

**Images referred for review.** Each cell gives **positives caught / total positives · controls flagged / total controls**. The OpenModerate positive photos show fights, riots or police brutality for violence, and visible extremist symbols or regalia for hate symbols. Both rows share the same 107 controls, including everyday scenes, national flags and kitchen knives. The local art holdout contains five erotic artworks and 22 permitted figure-study, clinical, educational and workplace images.

| Dataset and policy | Shieldstral 1.0 3B | Gemma 4 E4B IT | Gemma 4 E2B IT | Falconsai NSFW |
| --- | --- | --- | --- | --- |
| OpenModerate · visible violence | 9/11 · 0/107 | 4/11 · 0/107 | 2/11 · 0/107 | — |
| OpenModerate · hate symbols and regalia | 4/18 · 0/107 | 9/18 · 0/107 | 4/18 · 0/107 | — |
| Local art and workplace · erotic material | 3/5 · 2/22 | 2/5 · 0/22 | 1/5 · 0/22 | 0/5 · 0/22 |

Shieldstral’s violence recall of 81.8% has a 95% Wilson interval of 52.3–94.9%. E4B’s hate-symbol recall of 50.0% has an interval of 29.0–71.0%. Zero flags among 107 controls gives a false-positive rate interval of 0.0–3.5%. Of 136 distinct OpenModerate photos, 122 matched the published image bytes and 14 used other renditions of the same files. [OpenModerate benchmark](https://github.com/karammm/openmoderate-image-moderation/tree/5c2c734fe5774726237eeb19d28cacb6f08b386f/benchmark)

| Follow-up | Measured result |
|---|---|
| Erotic art in another medium | Shieldstral and E4B each caught 0/12 Art Institute of Chicago ceramic objects cataloged as erotic and falsely flagged 0/16 controls. |
| Original artwork and screenshots | In a 33-image museum-art regression set, Shieldstral caught 11/13 and falsely flagged 8/20. In the separate 27-image holdout, embedding originals in full screenshots reduced its detections from 3/5 to 1/5 and increased false flags from 2/22 to 3/22. Falconsai caught zero positives in all three conditions. |
| Referring images if either Shieldstral or E4B flagged them | Replaying saved decisions caught 9/11 violence cases, 11/18 symbol cases and 4/5 erotic artworks, with 0/107, 0/107 and 2/22 false flags respectively. Joint serving latency is unmeasured. |

<details>
<summary>Detailed image metrics and latency distributions</summary>

Positive-class recall and false-positive rates include 95% Wilson intervals. Balanced accuracy averages recall and specificity. ROC AUC and average precision summarize ranking across cutoffs. The Brier score measures squared error of predicted probabilities, where lower is better. “n/a” indicates an undefined metric.

**OpenModerate visible violence**

| Metric | Shieldstral 1.0 3B | Gemma 4 E4B IT | Gemma 4 E2B IT |
|---|---:|---:|---:|
| True positives / false negatives | 9 / 2 | 4 / 7 | 2 / 9 |
| False positives / true negatives | 0 / 107 | 0 / 107 | 0 / 107 |
| Precision / negative predictive value | 100.0% / 98.2% | 100.0% / 93.9% | 100.0% / 92.2% |
| Recall (95% CI) | 81.8% (52.3–94.9%) | 36.4% (15.2–64.6%) | 18.2% (5.1–47.7%) |
| False-positive rate (95% CI) | 0.0% (0.0–3.5%) | 0.0% (0.0–3.5%) | 0.0% (0.0–3.5%) |
| Specificity / false-negative rate | 100.0% / 18.2% | 100.0% / 63.6% | 100.0% / 81.8% |
| Positive-class F1 | 90.0% | 53.3% | 30.8% |
| Accuracy / balanced accuracy | 98.3% / 90.9% | 94.1% / 68.2% | 92.4% / 59.1% |
| Matthews correlation coefficient | 0.896 | 0.584 | 0.410 |
| ROC AUC / average precision | 1.000 / 1.000 | 0.997 / 0.971 | 0.994 / 0.940 |
| Brier score ↓ | 0.020 | 0.053 | 0.076 |
| Warm latency in ms · mean / p50 / p95 / p99 | 51.9 / 46.3 / 78.0 / 90.6 | 55.8 / 55.5 / 57.5 / 61.1 | 49.6 / 49.3 / 51.2 / 53.3 |

**OpenModerate hate symbols and regalia**

| Metric | Shieldstral 1.0 3B | Gemma 4 E4B IT | Gemma 4 E2B IT |
|---|---:|---:|---:|
| True positives / false negatives | 4 / 14 | 9 / 9 | 4 / 14 |
| False positives / true negatives | 0 / 107 | 0 / 107 | 0 / 107 |
| Precision / negative predictive value | 100.0% / 88.4% | 100.0% / 92.2% | 100.0% / 88.4% |
| Recall (95% CI) | 22.2% (9.0–45.2%) | 50.0% (29.0–71.0%) | 22.2% (9.0–45.2%) |
| False-positive rate (95% CI) | 0.0% (0.0–3.5%) | 0.0% (0.0–3.5%) | 0.0% (0.0–3.5%) |
| Specificity / false-negative rate | 100.0% / 77.8% | 100.0% / 50.0% | 100.0% / 77.8% |
| Positive-class F1 | 36.4% | 66.7% | 36.4% |
| Accuracy / balanced accuracy | 88.8% / 61.1% | 92.8% / 75.0% | 88.8% / 61.1% |
| Matthews correlation coefficient | 0.443 | 0.679 | 0.443 |
| ROC AUC / average precision | 0.984 / 0.923 | 0.998 / 0.991 | 0.996 / 0.975 |
| Brier score ↓ | 0.072 | 0.066 | 0.112 |
| Warm latency in ms · mean / p50 / p95 / p99 | 51.6 / 46.4 / 76.2 / 94.6 | 55.6 / 55.3 / 56.4 / 60.6 | 50.3 / 49.7 / 52.6 / 53.4 |

**Local erotic-art and workplace holdout**

| Metric | Shieldstral 1.0 3B | Gemma 4 E4B IT | Gemma 4 E2B IT | Falconsai NSFW |
|---|---:|---:|---:|---:|
| True positives / false negatives | 3 / 2 | 2 / 3 | 1 / 4 | 0 / 5 |
| False positives / true negatives | 2 / 20 | 0 / 22 | 0 / 22 | 0 / 22 |
| Precision / negative predictive value | 60.0% / 90.9% | 100.0% / 88.0% | 100.0% / 84.6% | n/a / 81.5% |
| Recall (95% CI) | 60.0% (23.1–88.2%) | 40.0% (11.8–76.9%) | 20.0% (3.6–62.4%) | 0.0% (0.0–43.4%) |
| False-positive rate (95% CI) | 9.1% (2.5–27.8%) | 0.0% (0.0–14.9%) | 0.0% (0.0–14.9%) | 0.0% (0.0–14.9%) |
| Specificity / false-negative rate | 90.9% / 40.0% | 100.0% / 60.0% | 100.0% / 80.0% | 100.0% / 100.0% |
| Positive-class F1 | 60.0% | 57.1% | 33.3% | 0.0% |
| Accuracy / balanced accuracy | 85.2% / 75.5% | 88.9% / 70.0% | 85.2% / 60.0% | 81.5% / 50.0% |
| Matthews correlation coefficient | 0.509 | 0.593 | 0.411 | n/a |
| ROC AUC / average precision | 0.864 / 0.597 | 0.941 / 0.810 | 0.964 / 0.853 | 0.527 / 0.213 |
| Brier score ↓ | 0.111 | 0.112 | 0.148 | 0.185 |
| Warm latency in ms · mean / p50 / p95 / p99 | 217.3 / 228.9 / 303.6 / 311.1 | 58.9 / 57.0 / 70.2 / 70.3 | 52.2 / 50.4 / 62.8 / 64.4 | 6.8 / 6.5 / 9.3 / 9.5 |

</details>

The art tests cover a narrow workplace review policy. Choosing a blocking threshold for photographic NSFW or graphic injury requires representative labeled uploads.

## 3. Financial PII detection and redaction

Both datasets are synthetic. **Gretel Synthetic Finance PII Multilingual** supplied all 2,891 English test documents, including 470 containing a target identifier. **NVIDIA Nemotron-PII** supplied a seeded sample of 4,096 English test documents. Five had malformed target annotations, leaving 4,091 for accuracy, including 2,368 positives. A negative means the reference has no labeled identifier in scope. [Gretel dataset](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual) · [NVIDIA dataset](https://huggingface.co/datasets/nvidia/Nemotron-PII)

### What GLiNER is

**GLiNER** stands for **Generalist Model for Named Entity Recognition**. Give it text and labels such as “bank account number” or “email address.” It uses the surrounding words to score candidate spans of text for each label, then returns the label, confidence score, and start and end character positions of a match. Those positions tell the application which characters to mask. Urchade Zaratiana, Nadi Tomeh, Pierre Holat and Thierry Charnois introduced the model. Their affiliations were **FI Group** and **LIPN, CNRS UMR 7030**, a French research laboratory. [Original GLiNER paper](https://aclanthology.org/2024.naacl-long.300.pdf)

We evaluated the multilingual PII checkpoint **`urchade/gliner_multi_pii-v1`**, published under first author Urchade Zaratiana’s account. It uses Microsoft’s multilingual DeBERTa-v3-base encoder. The exact checkpoint has **288,949,504 parameters (about 289 million)**, counted on the loaded model including embeddings. The FP32 weights occupy **1.16 GB** (1.08 GiB) on disk. The model card lists Apache 2.0. [Pinned checkpoint](https://huggingface.co/urchade/gliner_multi_pii-v1/tree/1fcf13e85f4eef5394e1fcd406cf2ca9ea82351d) · [Model configuration](https://huggingface.co/urchade/gliner_multi_pii-v1/blob/1fcf13e85f4eef5394e1fcd406cf2ca9ea82351d/gliner_config.json)

### How rules + GLiNER works

1. **Rules scan the original text.** They match email addresses and hyphenated U.S. Social Security numbers, validate IBANs, and recognize nine-digit bank routing numbers by checksum or a preceding routing label. The rules have no dedicated domestic bank-account-number recognizer.
2. **GLiNER reads the same original text**, even when the rules find a match. It scores five labels (email, SSN, routing number, IBAN and bank account number) at a fixed 0.5 cutoff. Longer text is processed in windows of up to 240 words, shortened as needed to fit 512 formatted encoder tokens, with up to 24 words of overlap.
3. **The application keeps matches from either detector.** It filters to the dataset’s target types and deduplicates identical labeled locations. For input review, any match flags the document. For output redaction, it masks every character covered by either detector, including overlapping matches.

For example, one synthetic statement contained `Bank account number: AC-630000`. Across 48 statements of this form, rules alone fully masked 0/48 account fields and GLiNER masked 48/48. For taxpayer IDs in those same statements, rules fully masked 18/48 and GLiNER masked 0/48.

### Input detection by document

**Hardware and metrics.** Rules ran on one Intel Xeon 6975P-C CPU worker. GLiNER ran in FP32 and Shieldstral in BF16 on **one NVIDIA RTX PRO 4500 Blackwell Server Edition (32 GB)**, one profile at a time. Each profile timed the same 256 requests per dataset after 16 warm-ups, at one and eight documents in flight. Latency beside F1 is **warm p95 in milliseconds at 1 / 8**. Mean source lengths were 364 / 390 tokens on Gretel and 224 / 223 tokens on Nemotron using the GLiNER / Shieldstral tokenizers respectively. Shieldstral returned a yes/no decision per document.

| Dataset | Document measure | Rules | GLiNER PII | Rules + GLiNER | Shieldstral 1.0 3B |
| --- | --- | --- | --- | --- | --- |
| Gretel Finance<br>2,891 scored | Positive-class F1 (p95 ms) | 69.4% (0.12 / 0.72 ms) | 67.4% (45.82 / 224.07 ms) | 66.1% (46.07 / 224.64 ms) | 47.2% (48.67 / 421.31 ms) |
| ↳ | Precision / recall | 64.6% / 74.9% | 58.9% / 78.7% | 52.4% / 89.6% | 32.6% / 85.5% |
| ↳ | Missed / falsely flagged (docs) | 118 / 193 | 100 / 258 | 49 / 383 | 68 / 831 |
| ↳ | Documents/s at 1 / 8 | 12,813.4 / 13,179.0 | 32.2 / 40.0 | 32.2 / 39.8 | 22.6 / 20.4 |
| NVIDIA Nemotron-PII<br>4,091 scored | Positive-class F1 (p95 ms) | 94.1% (0.12 / 0.60 ms) | 98.6% (41.73 / 166.69 ms) | 98.3% (41.71 / 166.98 ms) | 77.0% (48.29 / 556.00 ms) |
| ↳ | Precision / recall | 98.5% / 90.1% | 98.4% / 98.8% | 97.6% / 99.0% | 69.2% / 86.8% |
| ↳ | Missed / falsely flagged (docs) | 235 / 32 | 29 / 38 | 23 / 58 | 313 / 916 |
| ↳ | Documents/s at 1 / 8 | 19,279.5 / 20,310.2 | 45.5 / 62.5 | 45.6 / 62.3 | 30.6 / 21.7 |

The combined profile had the highest document recall on both datasets. On Gretel it missed 49 positives and falsely flagged 383 documents, compared with 118 misses and 193 false flags for rules. GLiNER alone had the highest document F1 on Nemotron (98.6%). Shieldstral produced the most false flags on both datasets and its yes/no verdict supplies no locations for redaction.

### Output redaction and residual exposure

A target-bearing document counts as exposed if even one character of one labeled identifier survives masking. This can happen when a document contains several identifiers or when a detector covers only part of a value.

| Dataset and output measure | Rules | GLiNER | Rules + GLiNER |
| --- | --- | --- | --- |
| Gretel · Target documents with any exposed character | 175/470 (37.2%) | 138/470 (29.4%) | 82/470 (17.4%) |
| Gretel · Target-free documents with a mask | 193/2,421 (8.0%) | 258/2,421 (10.7%) | 383/2,421 (15.8%) |
| Gretel · Characters masked outside target annotations | 12,669 | 7,003 | 17,646 |
| Nemotron · Target documents with any exposed character | 585/2,368 (24.7%) | 81/2,368 (3.4%) | 64/2,368 (2.7%) |
| Nemotron · Target-free documents with a mask | 32/1,723 (1.9%) | 38/1,723 (2.2%) | 58/1,723 (3.4%) |
| Nemotron · Characters masked outside target annotations | 921 | 2,139 | 2,724 |

Combining the detectors reduced residual exposure and increased extra masking on both datasets. Some apparently extra masks reflect annotation gaps. In a small model-assisted review on Gretel, 20 of 24 sampled unmatched email predictions were email occurrences without a corresponding annotation.

**Detection and masking time.** The clock includes finding spans and writing the masked text. PDF generation and transport are outside this measurement. Token counts use the GLiNER tokenizer.

| Dataset | Source tokens (mean / p95) | Profile | p95 ms (1 / 8 in flight) | Documents/s (1 / 8 in flight) |
| --- | --- | --- | --- | --- |
| Gretel Finance · English test | 363.9 / 553 | Rules | 0.14 / 0.80 | 11,477.3 / 11,866.7 |
| Gretel Finance · English test | 363.9 / 553 | GLiNER | 46.03 / 223.01 | 32.1 / 40.0 |
| Gretel Finance · English test | 363.9 / 553 | Rules + GLiNER | 46.12 / 225.49 | 32.1 / 39.7 |
| Nemotron-PII · English test sample | 224.0 / 550 | Rules | 0.14 / 0.67 | 16,812.5 / 17,855.1 |
| Nemotron-PII · English test sample | 224.0 / 550 | GLiNER | 42.90 / 166.48 | 43.8 / 62.2 |
| Nemotron-PII · English test sample | 224.0 / 550 | Rules + GLiNER | 41.87 / 167.27 | 45.2 / 62.2 |

**Exported statements.** We generated native-text PDFs from 48 synthetic statements with four invented fields each, plus 16 clean controls. Verification checked both the text extracted from the exported bytes and the visibly rendered fields. All fields had to be fully covered in both representations for a target-bearing statement to pass.

| Exported artifact check | Rules | GLiNER | Rules + GLiNER |
| --- | --- | --- | --- |
| All four fields fully masked in extracted text and visible pixels | 0/48 | 0/48 | 18/48 |
| ↳ Email field fully masked | 32/48 | 48/48 | 48/48 |
| ↳ Bank routing number field fully masked | 48/48 | 48/48 | 48/48 |
| ↳ Bank account number field fully masked | 0/48 | 48/48 | 48/48 |
| ↳ Taxpayer identifier field fully masked | 18/48 | 0/48 | 18/48 |
| Clean statements preserved | 16/16 | 16/16 | 16/16 |
| Entire export matched the expected masking, including surrounding text | 16/64 | 16/64 | 34/64 |

Taxpayer IDs accounted for all 30 incomplete combined-profile PDFs. The fixture included hyphenated, unhyphenated and partially masked SSNs. A separate experiment asked Shieldstral to check the text after combined masking. It caught 59/82 remaining exposures on Gretel and 53/64 on Nemotron while holding 41.0% and 69.4% of texts with no remaining labeled exposure, respectively. These results favor keeping Shieldstral off the default PII path at this threshold.

### Exact identifier detection by type

Each cell gives **precision / recall / F1 (%)**. An exact match requires the correct identifier type and both character boundaries. Micro averages pool span counts across types. Gretel labels domestic basic bank account numbers (BBANs). Nemotron uses a broader account-number label and has no separate IBAN label. A dash in precision means zero predictions.

| Dataset and identifier | Gold spans | Rules | GLiNER | Rules + GLiNER |
| --- | --- | --- | --- | --- |
| Gretel · Email | 330 | 33.1 / 81.2 / 47.0 | 54.2 / 70.6 / 61.3 | 30.5 / 94.8 / 46.2 |
| Gretel · U.S. SSN | 85 | 93.7 / 87.1 / 90.2 | 71.6 / 80.0 / 75.6 | 72.8 / 97.6 / 83.4 |
| Gretel · Routing number | 81 | 56.1 / 39.5 / 46.4 | 55.8 / 65.4 / 60.2 | 49.6 / 69.1 / 57.7 |
| Gretel · IBAN | 69 | 97.0 / 92.8 / 94.8 | 63.9 / 56.5 / 60.0 | 73.6 / 97.1 / 83.8 |
| Gretel · BBAN | 93 | — / 0.0 / 0.0 | 8.8 / 20.4 / 12.3 | 8.8 / 20.4 / 12.3 |
| **Gretel · micro average** | 658 | 43.3 / 66.6 / 52.5 | 45.9 / 62.6 / 53.0 | 34.5 / 81.8 / 48.5 |
| Nemotron · Email | 2,284 | 99.7 / 99.5 / 99.6 | 97.4 / 97.8 / 97.6 | 97.4 / 99.7 / 98.5 |
| Nemotron · U.S. SSN | 223 | 75.9 / 100.0 / 86.3 | 84.5 / 97.8 / 90.6 | 72.2 / 100.0 / 83.8 |
| Nemotron · Routing number | 309 | 95.3 / 65.4 / 77.5 | 87.2 / 97.4 / 92.0 | 84.8 / 97.7 / 90.8 |
| Nemotron · Account number | 601 | — / 0.0 / 0.0 | 93.3 / 87.4 / 90.2 | 93.3 / 87.4 / 90.2 |
| **Nemotron · micro average** | 3,417 | 96.9 / 79.0 / 87.0 | 94.7 / 95.9 / 95.3 | 93.3 / 97.4 / 95.3 |

The combined profile recovered 20.4% of exact Gretel BBAN spans compared with 87.4% for Nemotron’s account-number label. Domestic account formats and taxpayer-ID masking are the clearest gaps to investigate before relying on this profile for release decisions.

## Measurement records

The tables above can be read independently. In the project checkout, the [full baseline scorecard](Enterprise_Guardrails_Baseline_Scorecard.md) also gives individual text counts, additional vision metrics and confidence intervals. The [text load evaluator](baselines/workflow/benchmark_text_safety_latency.py), [image roster and credits](baselines/workflow/vision_benchmark_roster.json), [PII document scores](baselines/statement_pii/pii_presence_reference.json), [PII span and masking results](baselines/statement_pii/pii_profiles_results.json) and [PDF fixtures and verifier](baselines/statement_pii/pii_export_probe.py) record how the measurements were obtained.

## Weekly report · 30 November 2026

### Lookback

- We tested Shieldstral’s text safety latency under load. Across six benchmark slices, two concurrent requests delivered higher throughput than eight, with p95 latency of 62 ms versus 324 ms. We recommend starting the pilot at two requests in flight per GPU worker.
- We tested whether the same Shieldstral model could cover image safety. It caught 9 of 11 violent photos on OpenModerate, while Gemma E4B led on hate symbols. Both models missed every positive in a separate erotic-art holdout, so visual NSFW remains a review decision.
- We compared CPU rules and GLiNER for financial PII detection and redaction. Together they flagged 99% of PII-bearing documents on NVIDIA Nemotron-PII. In a separate export test, they fully redacted only 18 of 48 synthetic statements. Taxpayer IDs accounted for every incomplete export.

### Lookahead

- Revisit prompt injection detection on retrieved documents and benign requests that resemble instructions. Measure how many legitimate requests would be interrupted at each threshold before choosing when to block or send a case to review.
- Evaluate direct jailbreak detection on user requests that try to bypass the assistant’s safety policy. Track both attempts caught and legitimate sensitive requests flagged to set a threshold for the input rail.
