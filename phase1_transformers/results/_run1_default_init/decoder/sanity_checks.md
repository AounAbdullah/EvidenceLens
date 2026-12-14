# Decoder-only LM: qualitative sanity checks

Best checkpoint by validation loss. Test perplexity 464.1, against 544 for a unigram (word-frequency) model and 6000 for a uniform guess.
Greedy = always the most likely next word; sampled = top-k 20, temperature 0.8, seed 0.

- Prompt: **in this paper, we propose**
  - Greedy: ... .
  - Sampled: ... , and a, which of the. the the, and <unk>, we, we we to - of the and. we. we can and models of - and the to - based based with with

- Prompt: **convolutional neural networks**
  - Greedy: ... .
  - Sampled: ... ), and <unk>, we the. the <unk> that the.

- Prompt: **large language models**
  - Greedy: ... to the <unk>, we <unk>, we <unk>, we <unk>, we <unk>, we <unk>, we <unk>, we <unk>, we <unk>, we <unk>, we <unk>, we <unk>, we <unk>,
  - Sampled: ... (the learning models of the, this. we a (- of the, a <unk> and <unk>, <unk> - art, <unk>) a model - - of., and <unk> in the. our

- Prompt: **we evaluate our method on**
  - Greedy: ... the <unk>, we <unk>, we <unk>, we <unk>, we <unk>, we <unk>, we <unk>, we <unk>, we <unk>, we <unk>, we <unk>, we <unk>, we <unk>, we
  - Sampled: ... of the, (and, a (<unk>, we we - of -, and a.

## Next-word probabilities
- "we propose a novel ___": method 0.002, the 0.020, of 0.037
- "state of the ___": art 0.004, model 0.009, and 0.023
- "experimental results show that our ___": method 0.005, results 0.005, of 0.044
