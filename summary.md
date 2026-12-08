Lookback
- We compared Shieldstral, both Granite Guardian versions and Amazon Bedrock Guardrails across content-safety thresholds. Shieldstral led on broad harm and harassment, while Granite 4.1 led on violence by average precision. On finance replies, Shieldstral caught 109 more unsafe responses than production Granite 3.3 and flagged only two additional safe responses.
- We benchmarked direct jailbreaks and prompt injection. ProtectAI caught 180 of 256 email injection attempts with zero false flags on 160 benign emails. We recommend piloting it for email review and logging jailbreak flags on incoming prompts while we assess the impact of blocking legitimate requests.
- We extended PII testing to scanned financial documents. Rules + GLiNER flagged 62 of 63 pages containing financial identifiers, but fully masked every target field on only 38. We recommend verifying the redacted document before release.
Lookahead
- Evaluate decision models such as Jev against Shieldstral and Granite, comparing detection and latency at the same false-flag rate. Jev moderation study
- Expand image guardrails for Project Sherpa in response to the customer request. Test false rejections on legitimate property photos, PII masking in scanned lending documents, and instructions embedded in screenshots.
- Evaluate the new Amazon Bedrock stateful guardrails highlighted at re:Invent. Focus on prompt attacks spread across conversation turns and the Security Threat Check for proposed tool calls. AWS currently offers these capabilities in gated preview. AWS announcement
