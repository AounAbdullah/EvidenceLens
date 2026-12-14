# Decoder-only LM: qualitative sanity checks

Best checkpoint by validation loss. Test perplexity 83.5, against 544 for a unigram (word-frequency) model and 6000 for a uniform guess.
Greedy = always the most likely next word; sampled = top-k 20, temperature 0.8, seed 0.

- Prompt: **in this paper, we propose**
  - Greedy: ... a novel framework for <unk>, a novel <unk> - <unk> - <unk> - <unk> - <unk> - <unk> - <unk> - <unk> - <unk> - <unk> - <unk> - <unk>, <unk>, <unk>, <unk>, <unk>,
  - Sampled: ... a novel model, which consists of a novel image - based <unk>, a new transformer and to learn a pre - training paradigm. we propose a novel approach for training - training - based image learning,

- Prompt: **convolutional neural networks**
  - Greedy: ... (<unk>) have been proposed to improve the performance of the performance of the performance of the performance of the <unk>. however, the <unk> of the <unk> of the <unk> of the <unk> of the <unk> of
  - Sampled: ... (rl) has shown remarkable progress in the <unk> in terms of various tasks. in this paper, we propose a novel novel approach for instance, called deep learning (<unk>) to achieve a model to

- Prompt: **large language models**
  - Greedy: ... (llms) have been proposed to be used in the field of the <unk> of the <unk> of the <unk> of the <unk> of the <unk> of the <unk> of the <unk>. however, the <unk> of the
  - Sampled: ... (plms) is a significant number of applications in natural language processing task. however, the ability of knowledge distillation (nlp) are still not be challenging. to address this phenomenon, we propose a novel

- Prompt: **we evaluate our method on**
  - Greedy: ... the <unk> of the <unk> of the <unk> of the <unk> of the <unk> of the <unk> of the <unk> of the <unk> of the <unk> <unk>. we propose a novel <unk> - <unk> - <unk> - <unk> -
  - Sampled: ... the <unk> is to <unk>, the problem of <unk> the field of the <unk>. in this work, we propose a novel novel framework for a novel <unk> - based method for the <unk> - <unk> - 2

## Next-word probabilities
- "we propose a novel ___": method 0.035, the 0.000, of 0.000
- "state of the ___": art 0.047, model 0.000, and 0.000
- "experimental results show that our ___": method 0.221, results 0.008, of 0.000
