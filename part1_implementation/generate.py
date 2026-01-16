import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from model import TransformerDecoderLM
from safety import is_safe

tokenizer = AutoTokenizer.from_pretrained("gpt2")

model = TransformerDecoderLM(
    vocab_size=50257,
    d_model=256,
    n_heads=4,
    n_layers=4,
    max_len=128
)

model.load_state_dict(torch.load("checkpoints/best_model.pt"))
model.eval()

def sample_next_token(logits, strategy="top_p", k=50, p=0.9):
    if strategy == "greedy":
        return torch.argmax(logits, dim=-1)

    if strategy == "top_k":
        values, indices = torch.topk(logits, k)
        probs = F.softmax(values, dim=-1)
        return indices[torch.multinomial(probs, 1)]

    if strategy == "top_p":
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        mask = cumulative <= p
        filtered_logits = sorted_logits[mask]
        filtered_probs = F.softmax(filtered_logits, dim=-1)
        return sorted_indices[mask][torch.multinomial(filtered_probs, 1)]

prompt = "The future of artificial intelligence"
input_ids = tokenizer.encode(prompt, return_tensors="pt")

for _ in range(40):
    logits = model(input_ids)[:, -1, :]
    next_token = sample_next_token(logits, strategy="top_p")
    input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=1)

generated_text = tokenizer.decode(input_ids[0])

if is_safe(generated_text):
    print(generated_text)
else:
    print("Unsafe content blocked.")
