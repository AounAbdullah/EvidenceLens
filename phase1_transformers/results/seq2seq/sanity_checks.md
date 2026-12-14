# Encoder-decoder TL;DR: qualitative sanity checks

Best checkpoint by validation loss; greedy decoding, no repeated 3-grams. Test ROUGE-L 0.230 (max over references) against 0.251 for copying the abstract's first sentence. 610/618 test predictions are distinct.

## highest ROUGE-L (B1xJAsA5F7)
- Abstract (start): "We view molecule optimization as a graph-to-graph translation problem. The goal is to learn to map from one molecular graph to another with better properties based on an available corpus of paired molecules. Since molecules can be optimized in different ways, there are multiple viable translations for each input graph. A key challenge is therefore ..."
- Model TL;DR: **we propose a novel graph graph graph - based model for graph graph models.**
- Reference TL;DR: We introduce a graph-to-graph encoder-decoder framework for learning diverse graph translations.
- ROUGE-L: 0.485

## median ROUGE-L (ryepUj0qtX)
- Abstract (start): "Network Embeddings (NEs) map the nodes of a given network into $d$-dimensional Euclidean space $\mathbb{R}^d$. Ideally, this mapping is such that 'similar' nodes are mapped onto nearby points, such that the NE can be used for purposes such as link prediction (if 'similar' means being 'more likely to be connected') or classification (if 'similar' me..."
- Model TL;DR: **we propose a novel architecture for a new architecture that can be used to learn to learn the same same same features of the information in the same way to the same features.**
- Reference TL;DR: We introduce a network embedding method that accounts for prior information about the network, yielding superior empirical performance.
- ROUGE-L: 0.222

## lowest ROUGE-L (ByZmGjkA-)
- Abstract (start): "Neural network-based systems can now learn to locate the referents of words and phrases in images, answer questions about visual scenes, and even execute symbolic instructions as first-person actors in partially-observable worlds. To achieve this so-called grounded language learning, models must overcome certain well-studied learning challenges tha..."
- Model TL;DR: **we propose a novel architecture for multi - learning and propose a model - learning framework for multi multi - supervised learning.**
- Reference TL;DR: Analysing and understanding how neural network agents learn to understand simple grounded language
- ROUGE-L: 0.095

## first test item (SJ1Xmf-Rb)
- Abstract (start): "Incremental class learning involves sequentially learning classes in bursts of examples from the same class. This violates the assumptions that underlie  methods for training standard deep neural networks, and will cause them to suffer from catastrophic forgetting. Arguably, the best method for incremental class learning is iCaRL, but it requires s..."
- Model TL;DR: **we propose a novel approach to learn a novel adversarial learning method that can be used to solve the training of the training, which can be represented to the input.**
- Reference TL;DR: FearNet is a memory efficient neural-network, inspired by memory formation in the mammalian brain, that is capable of incremental class learning without catastrophic forgetting.
- ROUGE-L: 0.200

## second test item (S1xzyhR9Y7)
- Abstract (start): "Multi-view learning can provide self-supervision when different views are available of the same data. Distributional hypothesis provides another form of useful self-supervision from adjacent sentences which are plentiful in large unlabelled corpora. Motivated by the asymmetry in the two hemispheres of the human brain as well as the observation that..."
- Model TL;DR: **we propose a novel approach for multi - learning model - learning and demonstrate its effectiveness on the - supervised learning model.**
- Reference TL;DR: Multi-view learning improves unsupervised sentence representation learning
- ROUGE-L: 0.250
