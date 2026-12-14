# Encoder-decoder TL;DR: qualitative sanity checks

Best checkpoint by validation loss; greedy decoding, no repeated 3-grams. Test ROUGE-L 0.224 (max over references) against 0.251 for copying the abstract's first sentence. 2/618 test predictions are distinct.

## highest ROUGE-L (rJg4YGWRb)
- Abstract (start): "Recently popularized graph neural networks achieve the state-of-the-art accuracy on a number of standard benchmark datasets for graph-based semi-supervised learning, improving significantly over existing approaches. These architectures alternate between a propagation layer that aggregates the hidden states of the local neighborhood and a fully-conn..."
- Model TL;DR: **we propose a novel novel that of - based that of the - based of - to - based on the - to the - learning.**
- Reference TL;DR: We propose a novel attention-based interpretable Graph Neural Network architecture which outperforms the current state-of-the-art Graph Neural Networks in standard benchmark datasets
- ROUGE-L: 0.421

## median ROUGE-L (B1e0X3C9tQ)
- Abstract (start): "Although variational autoencoders (VAEs) represent a widely influential deep generative model, many aspects of the underlying energy function remain poorly understood.  In particular, it is commonly believed that Gaussian encoder/decoder assumptions reduce the effectiveness of VAEs in generating realistic samples .  In this regard, we rigorously an..."
- Model TL;DR: **we propose a novel novel that that of - based that of the - based of - to - based on the - to the - learning.**
- Reference TL;DR: We closely analyze the VAE objective function and draw novel conclusions that lead to simple enhancements.
- ROUGE-L: 0.222

## lowest ROUGE-L (NxvF-PleYy)
- Abstract (start): "Emphasis effects – visual changes that make certain elements more
 prominent – are commonly used in information visualization to draw
 the user’s attention or to indicate importance. Although theoretical
 frameworks of emphasis exist (that link visually diverse emphasis
 effects through the idea of visual prominence compared to background
 elements..."
- Model TL;DR: **we propose a novel novel that that of - based that of the - based of - to - based on the - to the - learning.**
- Reference TL;DR: Our studies and empirical models provide valuable new information for designers who want to understand and control how emphasis effects will be perceived by users
- ROUGE-L: 0.102

## first test item (SJ1Xmf-Rb)
- Abstract (start): "Incremental class learning involves sequentially learning classes in bursts of examples from the same class. This violates the assumptions that underlie  methods for training standard deep neural networks, and will cause them to suffer from catastrophic forgetting. Arguably, the best method for incremental class learning is iCaRL, but it requires s..."
- Model TL;DR: **we propose a novel novel that that of - based that of the - based of - to - based on the - to the - learning.**
- Reference TL;DR: FearNet is a memory efficient neural-network, inspired by memory formation in the mammalian brain, that is capable of incremental class learning without catastrophic forgetting.
- ROUGE-L: 0.261

## second test item (S1xzyhR9Y7)
- Abstract (start): "Multi-view learning can provide self-supervision when different views are available of the same data. Distributional hypothesis provides another form of useful self-supervision from adjacent sentences which are plentiful in large unlabelled corpora. Motivated by the asymmetry in the two hemispheres of the human brain as well as the observation that..."
- Model TL;DR: **we propose a novel novel that of - based that of the - based of - to - based on the - to the - learning.**
- Reference TL;DR: Multi-view learning improves unsupervised sentence representation learning
- ROUGE-L: 0.170
