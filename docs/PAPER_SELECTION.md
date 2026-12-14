# Selected collection: 30 Document AI papers

Bibliographic metadata and URLs were checked against the arXiv pages on 5 December 2026. This is a focused, historically varied collection, not a claim to cover the latest research. Full-text review is not complete. Paper IDs remain fixed even though reading order differs from ID order.

## Selection rationale

- Layout-aware models: support comparisons of text, page layout and visual inputs.
- OCR-free and visual models: broaden the comparison to alternative document processing approaches; general vision-language models are included only where document/text understanding is relevant.
- Benchmarks and retrieval: provide context for evaluation tasks, layout datasets, table extraction and document retrieval. Benchmark papers describe datasets; they are not the fine-tuning dataset for our assistant.

## Read these first

First session: skim LayoutLM (P001), LayoutLMv2 (P002), LayoutLMv3 (P003), DocFormer (P004) and Donut (P010). Read the abstract, introduction/contributions and conclusion; inspect methods when a question requires it. For each, write three notes: task, inputs, and proposed approach. Do not memorize performance numbers.

## Manifest

| ID | Paper | Category | Source |
|---|---|---|---|
| P001 | LayoutLM: Pre-training of Text and Layout for Document Image Understanding | layout models | [arXiv 1912.13318](https://arxiv.org/abs/1912.13318) |
| P002 | LayoutLMv2: Multi-modal Pre-training for Visually-Rich Document Understanding | layout models | [arXiv 2012.14740](https://arxiv.org/abs/2012.14740) |
| P003 | LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking | layout models | [arXiv 2204.08387](https://arxiv.org/abs/2204.08387) |
| P004 | DocFormer: End-to-End Transformer for Document Understanding | layout models | [arXiv 2106.11539](https://arxiv.org/abs/2106.11539) |
| P010 | OCR-free Document Understanding Transformer | ocr free and visual models | [arXiv 2111.15664](https://arxiv.org/abs/2111.15664) |
| P005 | LiLT: A Simple yet Effective Language-Independent Layout Transformer for Structured Document Understanding | layout models | [arXiv 2202.13669](https://arxiv.org/abs/2202.13669) |
| P006 | BROS: A Pre-trained Language Model Focusing on Text and Layout for Better Key Information Extraction from Documents | layout models | [arXiv 2108.04539](https://arxiv.org/abs/2108.04539) |
| P007 | StructuralLM: Structural Pre-training for Form Understanding | layout models | [arXiv 2105.11210](https://arxiv.org/abs/2105.11210) |
| P008 | LayoutXLM: Multimodal Pre-training for Multilingual Visually-rich Document Understanding | layout models | [arXiv 2104.08836](https://arxiv.org/abs/2104.08836) |
| P009 | Unifying Vision, Text, and Layout for Universal Document Processing | layout models | [arXiv 2212.02623](https://arxiv.org/abs/2212.02623) |
| P011 | TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models | ocr free and visual models | [arXiv 2109.10282](https://arxiv.org/abs/2109.10282) |
| P012 | Nougat: Neural Optical Understanding for Academic Documents | ocr free and visual models | [arXiv 2308.13418](https://arxiv.org/abs/2308.13418) |
| P013 | Pix2Struct: Screenshot Parsing as Pretraining for Visual Language Understanding | ocr free and visual models | [arXiv 2210.03347](https://arxiv.org/abs/2210.03347) |
| P014 | MatCha: Enhancing Visual Language Pretraining with Math Reasoning and Chart Derendering | ocr free and visual models | [arXiv 2212.09662](https://arxiv.org/abs/2212.09662) |
| P015 | DePlot: One-shot visual language reasoning by plot-to-table translation | ocr free and visual models | [arXiv 2212.10505](https://arxiv.org/abs/2212.10505) |
| P016 | End-to-end Document Recognition and Understanding with Dessurt | ocr free and visual models | [arXiv 2203.16618](https://arxiv.org/abs/2203.16618) |
| P017 | DocLLM: A layout-aware generative language model for multimodal document understanding | ocr free and visual models | [arXiv 2401.00908](https://arxiv.org/abs/2401.00908) |
| P018 | mPLUG-DocOwl: Modularized Multimodal Large Language Model for Document Understanding | ocr free and visual models | [arXiv 2307.02499](https://arxiv.org/abs/2307.02499) |
| P019 | mPLUG-DocOwl 1.5: Unified Structure Learning for OCR-free Document Understanding | ocr free and visual models | [arXiv 2403.12895](https://arxiv.org/abs/2403.12895) |
| P020 | Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond | ocr free and visual models | [arXiv 2308.12966](https://arxiv.org/abs/2308.12966) |
| P021 | Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution | ocr free and visual models | [arXiv 2409.12191](https://arxiv.org/abs/2409.12191) |
| P022 | DocVQA: A Dataset for VQA on Document Images | benchmarks and retrieval | [arXiv 2007.00398](https://arxiv.org/abs/2007.00398) |
| P023 | InfographicVQA | benchmarks and retrieval | [arXiv 2104.12756](https://arxiv.org/abs/2104.12756) |
| P024 | Hierarchical multimodal transformers for Multi-Page DocVQA | benchmarks and retrieval | [arXiv 2212.05935](https://arxiv.org/abs/2212.05935) |
| P025 | FUNSD: A Dataset for Form Understanding in Noisy Scanned Documents | benchmarks and retrieval | [arXiv 1905.13538](https://arxiv.org/abs/1905.13538) |
| P026 | PubTables-1M: Towards comprehensive table extraction from unstructured documents | benchmarks and retrieval | [arXiv 2110.00061](https://arxiv.org/abs/2110.00061) |
| P027 | PubLayNet: largest dataset ever for document layout analysis | benchmarks and retrieval | [arXiv 1908.07836](https://arxiv.org/abs/1908.07836) |
| P028 | DocBank: A Benchmark Dataset for Document Layout Analysis | benchmarks and retrieval | [arXiv 2006.01038](https://arxiv.org/abs/2006.01038) |
| P029 | DocLayNet: A Large Human-Annotated Dataset for Document-Layout Analysis | benchmarks and retrieval | [arXiv 2206.01062](https://arxiv.org/abs/2206.01062) |
| P030 | ColPali: Efficient Document Retrieval with Vision Language Models | benchmarks and retrieval | [arXiv 2407.01449](https://arxiv.org/abs/2407.01449) |

## Corpus acceptance before final evaluation

Download and inspect all 30. Replace inaccessible or badly parsed papers with a relevant verified source before freezing chunks. Preserve source URLs and PDF hashes. Check multi-column order, section boundaries, tables, references and page numbers. Ask about results only when the relevant evidence is extracted correctly. Do not directly rank methods using scores from different datasets or experimental settings.