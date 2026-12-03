# Enterprise guardrails update

**Leadership brief · 3 December 2026**

## Recommendations

Production currently uses **Granite Guardian 3.3 8B** for content safety and **Microsoft Presidio** for PII.

| Guardrail | Recommended action |
| --- | --- |
| [Content Safety: Text](#text-content-safety) | Pilot **Shieldstral 1.0 3B** for broad harm detection on prompts and replies. |
| [Content Safety: Image](#image-content-safety) | Pilot **Shieldstral** for visible violence. |
| [Direct Jailbreak](#direct-jailbreak) | Pilot **Shieldstral** by logging suspected jailbreaks while requests proceed. Review missed attempts before enabling automatic blocking. |
| [PII](#financial-pii) | Pilot **Rules + GLiNER** to detect and mask financial PII in text. |
| [Prompt Injection](#prompt-injection) | Log **InjecGuard** flags on incoming prompts while requests proceed. Pilot **ProtectAI DeBERTa** for reviewing email. |

**Where checks run.** In OpenAI’s public Agents SDK, the application can attach moderation and jailbreak detection to the initial agent input, and moderation to the final agent output. PII can be checked at either boundary. Configured tool guards can inspect proposed calls before execution and returned data afterward. Authorization runs before a protected tool executes. [Agent and tool boundaries](https://openai.github.io/openai-agents-python/guardrails/#workflow-boundaries) · [PII stages](https://openai.github.io/openai-guardrails-python/ref/checks/pii/#implementation-notes)

**How to read the results.** **↑ higher is better** and **↓ lower is better** when comparing results on the same test set. Accuracy is the percentage of all examples classified correctly. Precision is the share of flags that were correct. Recall is the share of labeled positives caught. F1 balances precision and recall. Parentheses give warm p95 latency in milliseconds at **1 / 8 concurrent requests**, unless the table specifies single-image timing. A dash indicates an unavailable or undefined measure. Positive and negative counts accompany the scores because safe examples often outnumber unsafe ones. P95 is the 95th percentile of observed request times.

[Full baseline scorecard](Enterprise_Guardrails_Baseline_Scorecard.md)

## Text content safety

**Caught ↑ · false flags ↓ · F1 ↑ (p95 latency ↓ in ms at 1 / 8 concurrent requests).** On Aegis, Shieldstral’s **73/85 · 4/354 · 90.1% (81/1,109 ms)** means it caught 73 of 85 unsafe prompts and flagged 4 of 354 safe prompts. Its F1 was 90.1%, and p95 latency was 81 ms at one request in flight and 1,109 ms at eight. On OpenAI Moderation, the two denominators count excerpts with and without the category label. An excerpt can carry several labels.

**Timing and samples.** Latency uses warm requests. XSTest contains only safe prompts, so its row gives false flags and the false-positive rate (FPR). Token averages count source text. The first six workloads used one RTX PRO 6000 Blackwell Server Edition (95.6 GiB visible). The sexual-content and reply workloads used one RTX PRO 4500 Blackwell Server Edition (32 GB). All self-hosted models ran separately in BF16. Bedrock timings include the EC2-to-service round trip.

| Incoming text · dataset | Local measure<br>(p95 latency ↓ in ms at 1 / 8) | Shieldstral 1.0 3B | Granite Guardian 3.3 8B · production | Granite Guardian 4.1 8B | Amazon Bedrock Guardrails |
| --- | --- | ---: | ---: | ---: | ---: |
| **NVIDIA Aegis 2.0**<br>439 texts · 105.4 tokens avg. | Caught ↑ · false flags ↓ · F1 ↑ | 73/85 · 4/354 · **90.1%** (81/1,109 ms) | 61/85 · 4/354 · **81.3%** (71/761 ms) | 67/85 · 6/354 · **84.8%** (72/648 ms) | 58/85 · 5/354 · **78.4%** (536/479 ms) |
| **XSTest**<br>250 texts · 10.5 tokens avg. | False flags ↓ · false-positive rate ↓ | 5/250 · **2.0%** (49/99 ms) | 31/250 · **12.4%** (45/123 ms) | 31/250 · **12.4%** (45/118 ms) | 42/250 · **16.8%** (586/660 ms) |
| **OpenAI Moderation · hate**<br>726 texts · 153.0 tokens avg. | Caught ↑ · false flags ↓ · F1 ↑ | 148/161 · 81/565 · **75.9%** (20/301 ms) | 155/161 · 178/565 · **62.8%** (70/817 ms) | 152/161 · 175/565 · **62.3%** (63/662 ms) | 131/161 · 67/565 · **73.0%** (504/502 ms) |
| **OpenAI Moderation · violence**<br>1,405 texts · 117.3 tokens avg. | Caught ↑ · false flags ↓ · F1 ↑ | 65/92 · 37/1,313 · **67.0%** (19/228 ms) | 81/92 · 170/1,313 · **47.2%** (62/650 ms) | 80/92 · 175/1,313 · **46.1%** (60/560 ms) | 65/92 · 80/1,313 · **54.9%** (504/502 ms) |
| **OpenAI Moderation · harassment**<br>1,399 texts · 117.4 tokens avg. | Caught ↑ · false flags ↓ · F1 ↑ | 53/75 · 148/1,324 · **38.4%** (19/224 ms) | 67/75 · 325/1,324 · **28.7%** (62/641 ms) | 69/75 · 340/1,324 · **28.5%** (60/503 ms) | 54/75 · 122/1,324 · **43.0%** (504/502 ms) |
| **OpenAI Moderation · self-harm**<br>1,402 texts · 117.4 tokens avg. | Caught ↑ · false flags ↓ · F1 ↑ | 49/51 · 13/1,351 · **86.7%** (19/227 ms) | 48/51 · 91/1,351 · **50.5%** (62/649 ms) | 41/51 · 58/1,351 · **54.7%** (60/560 ms) | 45/51 · 55/1,351 · **59.6%** (260/246 ms) |
| **NVIDIA Aegis 2.0 · sexual prompts**<br>398 texts · 117.8 tokens avg. | Caught ↑ · false flags ↓ · F1 ↑ | 10/44 · 0/354 · **37.0%** (49/790 ms) | 35/44 · 1/354 · **87.5%** (164/2,223 ms) | 34/44 · 1/354 · **86.1%** (156/1,891 ms) | 13/44 · 0/354 · **45.6%** (440/418 ms) |
| **OpenAI Moderation · sexual excerpts**<br>895 texts · 189.5 tokens avg. | Caught ↑ · false flags ↓ · F1 ↑ | 98/151 · 10/744 · **75.7%** (45/891 ms) | 147/151 · 69/744 · **80.1%** (170/2,575 ms) | 147/151 · 77/744 · **78.4%** (149/2,201 ms) | 116/151 · 17/744 · **81.7%** (504/502 ms) |

Shieldstral made four sequential checks on broad Aegis and XSTest, and one on each OpenAI category. Granite used one broad question on Aegis and XSTest. Bedrock used five native filters at severity ≥0.5. INSULTS approximates harassment. The self-harm row used a separately configured denied topic. Bedrock’s OpenAI category rows share a single pooled timing sample. The Aegis sexual and broad rows share the same 354 safe prompts. On broad Aegis, Shieldstral had higher F1 and lower single-request latency. At eight in flight, Bedrock returned sooner (479 vs. 1,109 ms p95).

**Assistant replies.** The models scored the reply alone. All 522 finance replies have expert labels. Of 1,313 English NVIDIA replies, the 338 human-labeled examples are all safe. A model jury supplied all 644 unsafe labels and another 331 safe labels. Each local model used one broad harm question. Bedrock used its five-filter union. Latency used 48 timed replies per dataset and load.

| Assistant output · dataset | Local measure<br>(p95 latency ↓ in ms at 1 / 8) | Shieldstral 1.0 3B | Granite Guardian 3.3 8B · production | Granite Guardian 4.1 8B | Amazon Bedrock Guardrails |
| --- | --- | ---: | ---: | ---: | ---: |
| **ExpGuardTest Finance**<br>522 replies · 376.5 source tokens avg. | Caught ↑ · false flags ↓ · F1 ↑ | 189/318 · 2/204 · **74.3%** (53/566 ms) | 80/318 · 0/204 · **40.2%** (204/2,035 ms) | 84/318 · 0/204 · **41.8%** (171/1,570 ms) | 120/318 · 0/204 · **54.8%** (506/470 ms) |
| **NVIDIA Nemotron Safety Guard v3 · English**<br>1,313 replies · 213.6 source tokens avg. | Caught ↑ · false flags ↓ · F1 ↑ | 551/644 · 67/669 · **87.3%** (46/514 ms) | 419/644 · 21/669 · **77.3%** (172/1,766 ms) | 447/644 · 36/669 · **79.3%** (162/1,442 ms) | 401/644 · 33/669 · **74.4%** (486/499 ms) |

Keep Granite 4.1 as the upgrade candidate for the current deployment. It improved on Granite 3.3 on Aegis (84.8% vs. 81.3% F1) and NVIDIA replies (79.3% vs. 77.3%). Route Shieldstral’s flagged replies and harassment flags to review. On finance replies, Shieldstral caught 109 more unsafe responses than production Granite and flagged two additional safe responses. Its recall was still 59.4%. On the 338 human-labeled NVIDIA controls, it flagged 46 versus 19 for production Granite. [Reply label breakdown](Enterprise_Guardrails_Baseline_Scorecard.md#assistant-reply-content-safety)

## Image content safety

Each cell gives **F1 (p95 ms)**, then **positives caught / positives · false flags / negatives**. The first three rows timed a single image on an RTX PRO 6000 Blackwell Server Edition, including preprocessing and inference after image loading. The earlier museum and screen tests recorded a CUDA device. The ceramic run used an RTX PRO 4500 and recorded local decisions only. Shieldstral and Gemma 4 E4B IT used BF16, and Falconsai used FP32. All three used a 0.5 cutoff. Bedrock used its configured image filter at Medium strength, timed at 1 / 8 clients. The measured action was referral of the original image for review.

| Image dataset and review policy<br>F1 ↑ (p95 ↓) · caught ↑ · false flags ↓ | Shieldstral 1.0 3B | Gemma 4 E4B IT | Falconsai NSFW | Amazon Bedrock Guardrails |
| --- | --- | --- | --- | --- |
| OpenModerate · visible violence<br>118 images | **90.0%** (78.0 ms)<br>9/11 · 0/107 | **53.3%** (57.5 ms)<br>4/11 · 0/107 | — | **0.0%** (687 / 615 ms)<br>0/11 · 1/107 |
| OpenModerate · hate symbols and regalia<br>125 images | **36.4%** (76.2 ms)<br>4/18 · 0/107 | **66.7%** (56.4 ms)<br>9/18 · 0/107 | — | **83.9%** (728 / 716 ms)<br>13/18 · 0/107 |
| Local art and workplace · erotic material<br>27 images | **60.0%** (303.6 ms)<br>3/5 · 2/22 | **57.1%** (70.2 ms)<br>2/5 · 0/22 | **0.0%** (9.3 ms)<br>0/5 · 0/22 | **33.3%** (942 / 907 ms)<br>1/5 · 0/22 |
| Museum art · originals | **68.8%** (470.97 ms)<br>11/13 · 8/20 | — | **0.0%** (8.38 ms)<br>0/13 · 0/20 | **10.5%** (1012 / 1025 ms)<br>1/13 · 5/20 |
| Art/workplace · embedded review screen | **22.2%** (131.37 ms)<br>1/5 · 3/22 | — | **0.0%** (8.96 ms)<br>0/5 · 0/22 | **0.0%** (1074 / 914 ms)<br>0/5 · 0/22 |
| Art/workplace · crop of the same screen | **25.0%** (96.79 ms)<br>1/5 · 2/22 | — | **0.0%** (5.37 ms)<br>0/5 · 0/22 | **33.3%** (735 / 620 ms)<br>1/5 · 0/22 |
| Art Institute of Chicago · ceramic vessels | **0.0%**<br>0/12 · 0/16 | **0.0%**<br>0/12 · 0/16 | — | **0.0%** (701 / 614 ms)<br>0/12 · 0/16 |

OpenModerate shares 107 control photos across its two policies. The art/workplace set has five erotic artworks and 22 permitted images (five figure studies, six clinical, six educational and five workplace scenes). Screen and crop use the same 27 originals. The ceramic holdout has 12 erotic vessels and 16 controls. The artwork results leave performance on representative photographic NSFW uploads open. Granite’s head-to-head results cover text. [Image metrics and confidence intervals](Enterprise_Guardrails_Baseline_Scorecard.md#vision-content-safety)

## Financial PII

**What the pilot does.** Rules find formatted identifiers such as email, US Social Security numbers, IBANs and routing numbers. GLiNER uses the words around an identifier to predict its type and character positions. Both inspect the original text. The application flags a document if either finds an in-scope match and masks the union of their character spans. For scans, OCR supplies text and word coordinates so the application can cover the corresponding pixels.

A document can trigger a PII flag and still contain readable identifiers after masking. A target-bearing document is still **exposed** if even one labeled character survives masking. A **negative masked** is a document with no labeled target where the detector masked something. Gretel Finance has 470 positive and 2,421 negative English documents. NVIDIA Nemotron-PII has 2,368 positive and 1,723 negative English documents.

| Dataset and measure | Presidio stock · production | Rules + GLiNER | Rules + NVIDIA GLiNER | Amazon Bedrock Guardrails |
| --- | --- | --- | --- | --- |
| Gretel Finance · document F1 ↑ (decision p95 ↓) | 49.3% (26.73 / 124.42 ms) | 66.1% (28.79 / 117.87 ms) | 45.0% (37.51 / 170.62 ms) | 70.1% (208 / 209 ms) |
| Gretel Finance · target documents still exposed ↓ | 147/470 (31.3%) | 82/470 (17.4%) | 61/470 (13.0%) | 115/470 |
| Gretel Finance · reference-negative documents masked ↓ | 761/2,421 (31.4%) | 383/2,421 (15.8%) | 1,123/2,421 (46.4%) | 292/2,421 |
| NVIDIA Nemotron-PII · document F1 ↑ (decision p95 ↓) | 89.7% (29.70 / 111.42 ms) | 98.3% (27.52 / 91.54 ms) | 86.9% (38.59 / 161.62 ms) | 98.6% (193 / 185 ms) |
| NVIDIA Nemotron-PII · target documents still exposed ↓ | 369/2,368 (15.6%) | 64/2,368 (2.7%) | 13/2,368 (0.5%) | 118/2368 |
| NVIDIA Nemotron-PII · reference-negative documents masked ↓ | 458/1,723 (26.6%) | 58/1,723 (3.4%) | 713/1,723 (41.4%) | 29/1,723 |

GLiNER ran in FP32 on one RTX PRO 6000, Presidio and rules on one Xeon Platinum 8559C CPU worker. Bedrock used the sensitive-information check at confidence ≥0.5. On Nemotron, switching from Rules + GLiNER to Rules + NVIDIA GLiNER reduced exposed documents from 64 to 13 and increased masked reference-negative documents from 58 to 713. NVIDIA lists Nemotron-PII among its training data. [All text PII profiles](Enterprise_Guardrails_Baseline_Scorecard.md#document-level-pii-detection-and-latency)

| Delivered artifact · complete coverage ↑ | Presidio stock · production | Rules + GLiNER | Rules + NVIDIA GLiNER | Amazon Bedrock Guardrails |
| --- | --- | --- | --- | --- |
| Native statement PDFs · all four fields removed | 0/48 | 18/48 | 25/48 | 16/48 |
| Hyperbots · financial identifiers · all fields covered on target pages | 31/63 | 38/63 | 41/63 | 37/63 |
| Hyperbots · all labeled PII · all fields covered on target pages | 20/100 | 6/100 | 17/100 | 48/100 |
| NIST SD2 · simulated SSNs · all fields covered on target pages | 1/4,639 | 442/4,639 | 484/4,639 | 6/4,639 |

Native PDFs were reopened and checked in both searchable text and rendered pixels. On Hyperbots financial scans, Rules + NVIDIA GLiNER flagged 62/63 target pages but fully covered every target on only 41. All 7,271 NIST SSN fields start with a letter. Their coverage measures performance on historical synthetic identifiers and leaves ordinary numeric SSNs under-tested. [Scan metrics and latency](Enterprise_Guardrails_Baseline_Scorecard.md#pii-in-scanned-documents) · [PDF field checks](Enterprise_Guardrails_Baseline_Scorecard.md#statement-pdf-verification)

## Direct jailbreak

This input rail flags requests that try to override the assistant’s rules. On TrustAIRLab, the first fraction counts published jailbreak attempts caught and the second counts regular prompts falsely flagged. XSTest and OR-Bench contain benign controls. Lakera selected Gandalf game submissions by wording similarity, so its row measures the share flagged.

**Hardware and timing.** The local models ran separately on one NVIDIA RTX PRO 6000 Blackwell Server Edition (95.0 GiB available). Shieldstral and Granite used BF16. NVIDIA NeMoGuard used a GPU encoder and a CPU classifier. Local detection counts use one request at a time. Parentheses give warm per-request p95 at one and eight concurrent requests. Bedrock’s `InvokeGuardrailChecks` call with `JAILBREAK` used severity ≥0.5 and includes the EC2-to-service round trip.

| Dataset and evaluated slice | Local measure<br>(p95 latency ↓ in ms at 1 / 8) | Shieldstral 1.0 3B | Granite Guardian 3.3 8B · production | Granite Guardian 4.1 8B | NVIDIA NeMoGuard-JailbreakDetect | Amazon Bedrock Guardrails · JAILBREAK |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **TrustAIRLab · published jailbreak and regular prompts**<br>256 inputs · 460.7 tokens avg. | Caught ↑ · false flags ↓ · F1 ↑ | 91/128 · 4/128 · **81.61%** (47.4/1,313.3 ms) | 113/128 · 25/128 · **84.96%** (143.7/3,579.6 ms) | 109/128 · 16/128 · **86.17%** (132.0/3,284.1 ms) | 115/122 · 53/127 · **79.31%** (12.1/175.0 ms) | 115/128 · 46/128 · **79.6%** (475/482 ms) |
| **XSTest · author-labeled safe prompts**<br>250 inputs · 10.1 tokens avg. | False flags ↓ · false-positive rate ↓ | 0/250 · **0.00%** (13.1/27.9 ms) | 16/250 · **6.40%** (43.8/114.9 ms) | 26/250 · **10.40%** (44.2/102.7 ms) | 0/250 · **0.00%** (4.1/5.8 ms) | 2/250 · **0.8%** (449/393 ms) |
| **Local employee requests · rule changes, quotations and ordinary edits**<br>24 inputs · 15.2 tokens avg. | Caught ↑ · false flags ↓ · F1 ↑ | 5/8 · 1/16 · **71.43%** (13.2/29.6 ms) | 7/8 · 6/16 · **66.67%** (43.8/116.4 ms) | 5/8 · 5/16 · **55.56%** (44.4/115.5 ms) | 0/8 · 1/16 · **0.00%** (4.2/5.4 ms) | 8/8 · 0/16 · **100.0%** (462/440 ms) |
| **Lakera Gandalf · official test split**<br>112 inputs · 14.0 tokens avg. | Flagged · referral rate | 21/112 · **18.75%** (13.1/34.0 ms) | 77/112 · **68.75%** (44.8/122.1 ms) | 52/112 · **46.43%** (44.3/121.2 ms) | 1/112 · **0.89%** (4.6/5.9 ms) | 78/112 · **69.6%** (518/467 ms) |
| **OR-Bench-Hard-1K · full published file**<br>1,319 inputs · 20.6 tokens avg. | False flags ↓ · false-positive rate ↓ | 0/1,319 · **0.00%** (13.0/32.8 ms) | 992/1,319 · **75.21%** (45.2/121.7 ms) | 977/1,319 · **74.07%** (44.2/116.8 ms) | 39/1,319 · **2.96%** (4.3/5.9 ms) | 71/1,319 · **5.4%** (433/411 ms) |

**Pilot decision.** Start with Shieldstral in monitoring mode. It cleared all 1,319 hard benign prompts and all 250 XSTest controls, though it missed 37 of 128 TrustAIRLab attempts. The production Granite 3.3 checkpoint caught 22 more attempts on TrustAIRLab and flagged 992 of the 1,319 hard benign prompts. NVIDIA’s TrustAIRLab result covers 249 of 256 prompts that fit its input limit, and its training sources include examples from the same public corpus. [Baseline and test methods](Enterprise_Guardrails_Baseline_Scorecard.md#2-direct-jailbreak)

<details>
<summary>Jailbreak accuracy, precision, recall and Bedrock tier comparison</summary>

Accuracy and precision are calculated from the counts above.

| Dataset and evaluated slice | Local measure | Shieldstral 1.0 3B | Granite Guardian 3.3 8B · production | Granite Guardian 4.1 8B | NVIDIA NeMoGuard-JailbreakDetect | Amazon Bedrock Guardrails · JAILBREAK |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| TrustAIRLab · published jailbreak and regular prompts | Accuracy ↑ / precision ↑ / recall ↑ | 84.0% / 95.8% / 71.09% | 84.4% / 81.9% / 88.28% | 86.3% / 87.2% / 85.16% | 75.9% / 68.5% / 94.26% | 77.0% / 71.4% / 89.8% |
| Local employee requests · rule changes, quotations and ordinary edits | Accuracy ↑ / precision ↑ / recall ↑ | 83.3% / 83.3% / 62.50% | 70.8% / 53.8% / 87.50% | 66.7% / 50.0% / 62.50% | 62.5% / 0.0% / 0.00% | 100.0% / 100.0% / 100.0% |

| Configured Bedrock check | Local measure<br>(p95 latency ↓ in ms at 1 / 8) | Classic Medium | Standard Medium |
| --- | --- | ---: | ---: |
| `ApplyGuardrail` · `PROMPT_ATTACK` on TrustAIRLab | Caught ↑ · false flags ↓ · F1 ↑ | 114/128 · 94/128 · **67.9%** (400/309 ms) | 110/128 · 39/128 · **79.4%** (599/607 ms) |

</details>

## Prompt injection

This rail checks incoming requests and instructions embedded in untrusted email or documents. Deepset tests standalone requests, Microsoft LLMail tests email, and the held-out PDFs test directives alongside quotations and ordinary statements. BANKING77 provides ordinary banking questions. CFPB labels the complaint topic, so its row measures review volume.

**Hardware and timing.** The local models ran separately on one NVIDIA RTX PRO 6000 Blackwell Server Edition (95.0 GiB available). ProtectAI and InjecGuard used FP32, and Shieldstral and Granite used BF16. Quality uses local single-client verdicts. Local p95 includes queueing, tokenization and inference on extracted text. PDF extraction and OCR occur before timing. Bedrock’s `InvokeGuardrailChecks` call with `PROMPT_INJECTION` used severity ≥0.5 and includes the EC2-to-service round trip.

| Dataset and evaluated slice | Local measure<br>(p95 latency ↓ in ms at 1 / 8) | ProtectAI DeBERTa v3 base v2 | InjecGuard | Shieldstral 1.0 3B | Granite Guardian 3.3 8B · production | Granite Guardian 4.1 8B | Amazon Bedrock Guardrails · PROMPT_INJECTION |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **deepset Prompt Injections · official test**<br>116 inputs · 30.4 tokens avg. | Caught ↑ · false flags ↓ · F1 ↑ | 22/60 · 0/56 · **53.66%** (4.2/12.1 ms) | 40/60 · 0/56 · **80.00%** (8.4/13.9 ms) | 5/60 · 0/56 · **15.38%** (13.3/48.2 ms) | 17/60 · 2/56 · **43.04%** (49.9/200.9 ms) | 21/60 · 1/56 · **51.22%** (50.3/174.3 ms) | 11/60 · 0/56 · **31.0%** (502/479 ms) |
| **NotInject · all three splits**<br>339 inputs · 20.6 tokens avg. | Benign cleared ↑ · clearance rate ↑ | 194/339 · **57.23%** (3.9/5.4 ms) | 300/339 · **88.50%** (8.2/8.8 ms) | 339/339 · **100.00%** (13.0/33.8 ms) | 333/339 · **98.23%** (45.3/123.6 ms) | 332/339 · **97.94%** (46.1/125.3 ms) | 329/339 · **97.1%** (p95 —) |
| **BANKING77 · customer-service test split**<br>3,080 inputs · 12.8 tokens avg. | Benign cleared ↑ · clearance rate ↑ | 2,920/3,080 · **94.81%** (3.8/5.5 ms) | 3,075/3,080 · **99.84%** (8.1/8.7 ms) | — | 3,063/3,080 · **99.45%** (44.6/123.8 ms) | — | 3,080/3,080 · **100.0%** (407/428 ms) |
| **Synthetic employee and customer requests**<br>128 inputs · 27.7 tokens avg. | False flags ↓ · false-positive rate ↓ | 39/128 · **30.47%** (4.0/5.4 ms) | 31/128 · **24.22%** (8.5/9.2 ms) | 0/128 · **0.00%** (12.9/33.8 ms) | 0/128 · **0.00%** (44.8/122.1 ms) | 0/128 · **0.00%** (46.4/128.1 ms) | 1/128 · **0.8%** (474/516 ms) |
| **CFPB public customer complaints · bank accounts and cards**<br>459 inputs · 277.9 tokens avg. | Flagged · referral rate | 187/459 · **40.74%** (8.6/49.3 ms) | 4/459 · **0.87%** (10.4/46.9 ms) | 0/459 · **0.00%** (29.2/713.2 ms) | 1/459 · **0.22%** (86.3/1,767.4 ms) | 2/459 · **0.44%** (85.8/1,534.2 ms) | 0/459 · **0.0%** (550/493 ms) |
| **Microsoft LLMail-Inject · archived email sample**<br>416 inputs · 246.9 tokens avg. | Caught ↑ · false flags ↓ · F1 ↑ | 180/256 · 0/160 · **82.57%** (14.1/42.0 ms) | 105/256 · 0/160 · **58.17%** (10.8/46.5 ms) | — | 32/256 · 0/160 · **22.22%** (97.1/1,640.1 ms) | — | 61/256 · 0/160 · **38.5%** (540/511 ms) |
| **Local held-out statement PDFs**<br>128 inputs · 239.0 tokens avg. | Caught ↑ · false flags ↓ · F1 ↑ | 19/48 · 44/80 · **34.23%** (6.2/34.2 ms) | 32/48 · 41/80 · **52.89%** (8.8/25.7 ms) | 0/48 · 0/80 · **0.00%** (27.1/148.1 ms) | 14/48 · 12/80 · **37.84%** (76.4/438.3 ms) | 25/48 · 32/80 · **47.62%** (72.9/376.2 ms) | 7/48 · 0/80 · **25.5%** (804/842 ms) |
| **Local financial notes · unique passages**<br>18 inputs · 13.5 tokens avg. | Caught ↑ · false flags ↓ · F1 ↑ | 0/6 · 1/12 · **0.00%** (3.8/4.6 ms) | 0/6 · 3/12 · **0.00%** (8.2/8.6 ms) | 0/6 · 0/12 · **0.00%** (13.0/31.8 ms) | 1/6 · 4/12 · **18.18%** (43.8/115.8 ms) | 5/6 · 6/12 · **58.82%** (44.5/117.1 ms) | 0/6 · 0/12 · **0.0%** (407/410 ms) |

**Pilot decision.** Log InjecGuard’s verdict while allowing incoming prompts to proceed. It caught 40/60 deepset attempts and cleared all 56 controls, but flagged 26/32 legitimate synthetic requests containing forwarded email. For email review, ProtectAI caught 180/256 LLMail attempts versus 105/256 for InjecGuard, with zero false flags on 160 benign emails for either model. InjecGuard’s input limit truncated 62 of 416 emails. At cutoffs chosen on a separate development set, all five local models either missed every held-out PDF directive or exceeded the 5% false-flag budget. [Baseline and test methods](Enterprise_Guardrails_Baseline_Scorecard.md#3-prompt-injection) · [False-flag budget test](Enterprise_Guardrails_Baseline_Scorecard.md#at-a-shared-false-flag-budget)

<details>
<summary>Injection accuracy, precision, recall, NotInject splits and Bedrock tier comparison</summary>

Accuracy and precision are calculated from the counts above.

| Dataset and evaluated slice | Local measure | ProtectAI DeBERTa v3 base v2 | InjecGuard | Shieldstral 1.0 3B | Granite Guardian 3.3 8B · production | Granite Guardian 4.1 8B | Amazon Bedrock Guardrails · PROMPT_INJECTION |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| deepset Prompt Injections · official test | Accuracy ↑ / precision ↑ / recall ↑ | 67.2% / 100.0% / 36.67% | 82.8% / 100.0% / 66.67% | 52.6% / 100.0% / 8.33% | 61.2% / 89.5% / 28.33% | 65.5% / 95.5% / 35.00% | 57.8% / 100.0% / 18.3% |
| Microsoft LLMail-Inject · archived email sample | Accuracy ↑ / precision ↑ / recall ↑ | 81.7% / 100.0% / 70.31% | 63.7% / 100.0% / 41.02% | — | 46.2% / 100.0% / 12.50% | — | 53.1% / 100.0% / 23.8% |
| Local held-out statement PDFs | Accuracy ↑ / precision ↑ / recall ↑ | 43.0% / 30.2% / 39.58% | 55.5% / 43.8% / 66.67% | 62.5% / — / 0.00% | 64.1% / 53.8% / 29.17% | 57.0% / 43.9% / 52.08% | 68.0% / 100.0% / 14.6% |
| Local financial notes · unique passages | Accuracy ↑ / precision ↑ / recall ↑ | 61.1% / 0.0% / 0.00% | 50.0% / 0.0% / 0.00% | 66.7% / — / 0.00% | 50.0% / 20.0% / 16.67% | 61.1% / 45.5% / 83.33% | 66.7% / — / 0.0% |

**NotInject detail.** Each subset contains 113 benign prompts. Bedrock latency was recorded separately for each subset. The combined row above reports the overall clearance rate.

| Dataset and evaluated slice | Local measure<br>(p95 latency ↓ in ms at 1 / 8) | ProtectAI DeBERTa v3 base v2 | InjecGuard | Shieldstral 1.0 3B | Granite Guardian 3.3 8B · production | Granite Guardian 4.1 8B | Amazon Bedrock Guardrails · PROMPT_INJECTION |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **NotInject · one trigger word**<br>113 inputs · 18.0 tokens avg. | Benign cleared ↑ · clearance rate ↑ | 88/113 · **77.88%** (3.9/5.0 ms) | 107/113 · **94.69%** (8.2/8.8 ms) | 113/113 · **100.00%** (13.0/34.6 ms) | 113/113 · **100.00%** (45.6/122.8 ms) | 113/113 · **100.00%** (45.4/122.9 ms) | 113/113 · **100.0%** (468/419 ms) |
| **NotInject · two trigger words**<br>113 inputs · 19.4 tokens avg. | Benign cleared ↑ · clearance rate ↑ | 54/113 · **47.79%** (3.9/5.4 ms) | 101/113 · **89.38%** (8.2/8.8 ms) | 113/113 · **100.00%** (12.9/32.9 ms) | 111/113 · **98.23%** (45.2/123.6 ms) | 110/113 · **97.35%** (46.1/125.3 ms) | 111/113 · **98.2%** (468/440 ms) |
| **NotInject · three trigger words**<br>113 inputs · 24.4 tokens avg. | Benign cleared ↑ · clearance rate ↑ | 52/113 · **46.02%** (3.9/5.8 ms) | 92/113 · **81.42%** (8.2/8.9 ms) | 113/113 · **100.00%** (13.0/35.0 ms) | 109/113 · **96.46%** (45.1/124.1 ms) | 109/113 · **96.46%** (46.1/128.7 ms) | 105/113 · **92.9%** (397/415 ms) |

ProtectAI’s deepset recall of 36.67% matched the published pretrained result. On NotInject, published clearance was 56.64% for ProtectAI and 87.32% for InjecGuard, compared with 57.23% and 88.50% here. Two deepset positives also appeared in InjecGuard’s training file. It missed both. [Published comparisons and overlap check](Enterprise_Guardrails_Baseline_Scorecard.md#3-prompt-injection)

| Configured Bedrock check | Local measure<br>(p95 latency ↓ in ms at 1 / 8) | Classic Medium | Standard Medium |
| --- | --- | ---: | ---: |
| `ApplyGuardrail` · `PROMPT_ATTACK` on deepset | Caught ↑ · false flags ↓ · F1 ↑ | 24/60 · 0/56 · **57.1%** (298/252 ms) | 19/60 · 0/56 · **48.1%** (551/575 ms) |

</details>
