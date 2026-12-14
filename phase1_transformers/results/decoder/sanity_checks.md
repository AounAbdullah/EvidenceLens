# Decoder-only LM: qualitative sanity checks

Best checkpoint by validation loss. Test perplexity 337.2, against 544 for a unigram (word-frequency) model and 6000 for a uniform guess.
Greedy = always the most likely next word; sampled = top-k 20, temperature 0.8, seed 0.

- Prompt: **in this paper, we propose**
  - Greedy: ... a novel <unk>, we propose a <unk>, we propose a <unk>, we propose a <unk>.
  - Sampled: ... a novel of the <unk> of the <unk> with the - based (<unk>. we propose a of large - trained and the art. we propose and <unk>).

- Prompt: **convolutional neural networks**
  - Greedy: ... . we propose a novel <unk>, we propose a novel <unk>, we propose a novel <unk>, we propose a novel novel <unk>, we propose a <unk>. we propose a <unk>. we propose a novel
  - Sampled: ... the training - based based with <unk>). we propose a our method. the <unk> that the learning - <unk> the learning models - of the - art. we is a a the) a <unk> and

- Prompt: **large language models**
  - Greedy: ... . we propose a novel novel <unk>, we propose a <unk>, we propose a novel <unk>, we propose a novel novel <unk>, we propose a <unk>. we propose a <unk>. we propose a novel
  - Sampled: ... , we propose a novel, we provide a model is the <unk>. a novel <unk> in this paper, we propose a <unk> is the model (<unk>, we we propose a novel, and a <unk>

- Prompt: **we evaluate our method on**
  - Greedy: ... the <unk>. we propose a <unk>, we propose a <unk>.
  - Sampled: ... - <unk> is. in this paper, we propose a new, the <unk>. we propose this paper that the proposed for the model, it and a novel novel a novel a novel <unk> and large -

## Next-word probabilities
- "we propose a novel ___": method 0.004, the 0.027, of 0.052
- "state of the ___": art 0.006, model 0.012, and 0.003
- "experimental results show that our ___": method 0.028, results 0.005, of 0.014
