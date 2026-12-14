# Encoder classifier: qualitative sanity checks

Model: best checkpoint (by validation loss). Probabilities are softmax over NLP / CV / ML.

## Test abstracts, one correct example per class
- Input: "Recently, many studies incorporate external knowledge into character-level feature based models to improve the performance of Chinese relation extraction. However, these methods tend to ignore the internal information of the Chinese character and cannot filter out the noisy information of external k..."
  - Predicted **NLP** (NLP 0.90, CV 0.10, ML 0.00) | gold **NLP**

- Input: "3D dense captioning aims to generate multiple captions localized with their associated object regions. Existing methods follow a sophisticated ``detect-then-describe'' pipeline equipped with numerous hand-crafted components. However, these hand-crafted components would yield suboptimal performance g..."
  - Predicted **CV** (NLP 0.00, CV 1.00, ML 0.00) | gold **CV**

- Input: "We present a novel podcast recommender system deployed at industrial scale. This system successfully optimizes personal listening journeys that unfold over months for hundreds of millions of listeners. In deviating from the pervasive industry practice of optimizing machine learning algorithms for sh..."
  - Predicted **ML** (NLP 0.05, CV 0.00, ML 0.95) | gold **ML**

## Test abstracts the model got wrong (first three)
- Input: "Automated vehicles (AVs) are tested in diverse scenarios, typically specified by parameters such as velocities, distances, or curve radii. To describe scenarios uniformly independent of such parameters, this paper proposes a vectorized scenario description defined by the road geometry and vehicles' ..."
  - Predicted **CV** (NLP 0.00, CV 0.93, ML 0.07) | gold **ML**

- Input: "Encoding methods are employed across several process mining tasks, including predictive process monitoring, anomalous case detection, trace clustering, etc. These methods are usually performed as preprocessing steps and are responsible for transforming complex information into a numerical feature sp..."
  - Predicted **CV** (NLP 0.02, CV 0.95, ML 0.04) | gold **ML**

- Input: "This paper addresses the problem of visual feature representation learning with an aim to improve the performance of end-to-end reinforcement learning (RL) models. Specifically, a novel architecture is proposed that uses a heterogeneous loss function, called CRC loss, to learn improved visual featur..."
  - Predicted **ML** (NLP 0.00, CV 0.20, ML 0.80) | gold **CV**

## Hand-written inputs
- Input: "We fine-tune a multilingual language model for machine translation and question answering on low-resource languages."
  - Predicted **NLP** (NLP 1.00, CV 0.00, ML 0.00)

- Input: "We propose a convolutional network for semantic segmentation of street scenes from camera images."
  - Predicted **CV** (NLP 0.00, CV 1.00, ML 0.00)

- Input: "We prove a convergence bound for stochastic gradient descent with adaptive step sizes on non-convex objectives."
  - Predicted **ML** (NLP 0.01, CV 0.00, ML 0.99)
