# EvidenceLens 3B baseline assessment

Completed a source-based assessment of all 30 saved results. No inference, installation, training or project scripts were executed. This is an AI assessor’s judgment, not independent human validation. The exact evidence and per-question reasons are included.

## Results
- Answerable questions: 27. Fully correct: 9; partially correct: 9; incorrect or withheld: 9.
- Strict answer correctness: 9/27 (33.3%). Partial-credit mean (1 / 0.5 / 0): 50.0%. These are rubric-dependent assessments, not automatic status counts.
- Unanswerable: 3/3 appropriately withheld; 0/3 receive a specific user-facing explanation. Two answerable questions are also withheld.
- Strict citation-set precision: 22/33 (66.7%). Unit is one released claim together with its selected evidence bundle, not individual citation links. This must not be reported as per-link citation precision.
- Partial-credit span faithfulness: 77.3%. Full/partial/no support receives 1/0.5/0. This overlaps conceptually with citation-set precision; it is not an independent metric.
- Mechanical attempt-format compliance: 54/58. Checks text form, length and exact refusal token; does not establish factual quality or sentence count.
- All checked selected source spans match their stored corpus text, paper and page metadata: True. This validates provenance, not whether claims follow or whether PDF extraction was accurate.
- Saved Recall@6: 43.21%; MRR@6: 0.3179; selected-span chunk recall: 34.57%. Gold relevance lists are nonexhaustive, so useful alternative evidence may be missed by these metrics. Retain this qualification.

## Rubric
Score 1 when the answer directly and substantially answers the question with no material false addition. Optional reference details are not mandatory. Score 0.5 when useful relevant content is correct but a central mechanism/detail is missing. Score 0 for material misattribution, wrong requested entity/mechanism, or withholding an answerable response. Refusals are evaluated separately. For support, read exact selected evidence spans: 1 establishes the complete claim; 0.5 supports only part; 0 provides no adequate support or attributes evidence to the wrong entity. The same rubric must be used on adapter outputs.

## Important findings
Q02 is faithful to a secondary-paper excerpt that uses different task names, yet fails the requested primary-paper answer. This is why faithfulness and correctness must be distinct. Q33 names the wrong comparison partner; Q23 transfers VisualMRC properties to InfographicVQA. Q04 receives full credit for an alternative but supported technical explanation, despite not matching reference wording. Q18 is partially credited because the question can be interpreted as task formats or data-source mixture.

The section strings for TrOCR, Dessurt, PubLayNet and ColPali include visibly incorrect fragments such as affiliation text or figure labels. Section correctness cannot be certified from these extracted labels. This assessment does not claim a section-accuracy percentage or visual PDF verification. Preserve frozen metadata for the paired experiment; in the demo label section headings as unverified. Any corrected-metadata retrieval experiment must be separate and rerun both base and adapter because section labels affect ranking.

The reference text for Q27/Q33 generalizes PubLayNet’s 99% coverage threshold; the source specifies that exclusion rule for non-title pages. None of the observed answers states that threshold, so this does not affect these assigned scores. Preserve the official labels and document this caveat rather than silently rewriting the test.

## Next steps already defined
Use the frozen configuration for the paired result. The training set must not be tailored to these test failures or contain these test answers/paraphrases. Five separate source-grounded examples are provided as an initial format sample. The planned full set is about 500 examples, with grouped train/validation splitting and an actually human-verified validation subset where required by the handbook. AI assessment cannot be relabeled as human review. Fine-tuning cannot repair missing retrieval evidence by itself.

The recorded environment contains a gcsfs/fsspec conflict; training must resolve that in a separate environment manifest. An NF4 base-model check on development is needed before interpreting a quantized adapter versus FP16 baseline: compare base and adapter under the same precision, or explicitly distinguish quantization effects. Do not silently compare 4-bit adapter inference against a differently configured base.
