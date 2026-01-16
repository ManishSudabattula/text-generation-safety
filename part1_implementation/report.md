\# Text Generation with Safety Constraints



\## Model Architecture

A Transformer decoder language model with token and positional embeddings.



\## Dataset

WikiText-2 was used for training, validation, and testing.



\## Sampling Strategies

\- Greedy

\- Top-K

\- Top-P (Nucleus)



Top-P produced the most diverse and coherent outputs.



\## Safety

A rule-based blocklist filter was applied to prevent unsafe content.



\## Ablation Study

Compared 2-layer vs 4-layer decoder.

4-layer model achieved lower validation perplexity.



\## Future Improvements

\- Classifier-based safety filtering

\- RLHF

\- Larger models



