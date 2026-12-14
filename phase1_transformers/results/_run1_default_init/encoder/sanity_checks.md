# Encoder classifier: qualitative sanity checks

Model: best checkpoint (by validation loss). Probabilities are softmax over NLP / CV / ML.

## Test abstracts, one correct example per class
- Input: "Recently, many studies incorporate external knowledge into character-level feature based models to improve the performance of Chinese relation extraction. However, these methods tend to ignore the internal information of the Chinese character and cannot filter out the noisy information of external k..."
  - Predicted **NLP** (NLP 0.72, CV 0.24, ML 0.03) | gold **NLP**

- Input: "3D dense captioning aims to generate multiple captions localized with their associated object regions. Existing methods follow a sophisticated ``detect-then-describe'' pipeline equipped with numerous hand-crafted components. However, these hand-crafted components would yield suboptimal performance g..."
  - Predicted **CV** (NLP 0.00, CV 0.99, ML 0.00) | gold **CV**

- Input: "Link prediction on graphs is a fundamental problem. Subgraph representation learning approaches (SGRLs), by transforming link prediction to graph classification on the subgraphs around the links, have achieved state-of-the-art performance in link prediction. However, SGRLs are computationally expens..."
  - Predicted **ML** (NLP 0.03, CV 0.01, ML 0.96) | gold **ML**

## Test abstracts the model got wrong (first three)
- Input: "We present a novel podcast recommender system deployed at industrial scale. This system successfully optimizes personal listening journeys that unfold over months for hundreds of millions of listeners. In deviating from the pervasive industry practice of optimizing machine learning algorithms for sh..."
  - Predicted **NLP** (NLP 0.58, CV 0.00, ML 0.42) | gold **ML**

- Input: "Recent proposed DETR variants have made tremendous progress in various scenarios due to their streamlined processes and remarkable performance. However, the learned queries usually explore the global context to generate the final set prediction, resulting in redundant burdens and unfaithful results...."
  - Predicted **NLP** (NLP 0.79, CV 0.12, ML 0.09) | gold **CV**

- Input: "In-Context Learning (ICL), which formulates target tasks as prompt completion conditioned on in-context demonstrations, has become the prevailing utilization of LLMs. In this paper, we first disclose an actual predicament for this typical usage that it can not scale up with training data due to cont..."
  - Predicted **ML** (NLP 0.01, CV 0.01, ML 0.98) | gold **NLP**

## Hand-written inputs
- Input: "We fine-tune a multilingual language model for machine translation and question answering on low-resource languages."
  - Predicted **NLP** (NLP 0.99, CV 0.00, ML 0.01)

- Input: "We propose a convolutional network for semantic segmentation of street scenes from camera images."
  - Predicted **CV** (NLP 0.03, CV 0.95, ML 0.03)

- Input: "We prove a convergence bound for stochastic gradient descent with adaptive step sizes on non-convex objectives."
  - Predicted **NLP** (NLP 0.50, CV 0.04, ML 0.47)
