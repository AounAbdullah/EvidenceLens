# Validation of milestone 1

- Bibliographic metadata: 30 unique arXiv records checked; three mismatched initial candidate IDs replaced before release.
- Real PDFs: P001, P002 and P003 downloaded and opened successfully, totaling 32 pages.
- Baseline extraction: 138 chunks; IDs unique, text nonempty, page numbers positive.
- Search: a layout query returned P001 evidence when filtered; a nonexistent term returned no hits.
- Four unit checks passed: word-window coverage/overlap, invalid window parameters, heading recognition and synthetic two-column order.
- Notebook: JSON structure and ordinary Python cell syntax checked. Colab upload/download cells have not been executed inside a live Colab session.
- Not validated: all 30 full texts, complete section accuracy, numerical-table extraction, semantic retrieval, LLM generation, model training, adaptation or bonus features. These are later milestones.

The first extraction attempt interleaved two-column text. The implementation now uses text-block column ordering, checked on a retrieved passage. Reading order remains heuristic and requires manual checks. A section name may be inherited incorrectly when a heading is missed; every section is marked unreviewed. These are explicit review tasks, not validated citation labels.
