import torch
from datasets import load_dataset
from transformers import AutoTokenizer

class WikiTextDataset(torch.utils.data.Dataset):
    def __init__(self, split, max_len):
        self.tokenizer = AutoTokenizer.from_pretrained("gpt2")
        self.tokenizer.pad_token = self.tokenizer.eos_token

        dataset = load_dataset("wikitext", "wikitext-2-raw-v1")[split]

        self.samples = []
        for text in dataset["text"]:
            if len(text.strip()) == 0:
                continue

            tokens = self.tokenizer(
                text,
                truncation=True,
                padding="max_length",
                max_length=max_len,
                return_tensors="pt"
            )

            self.samples.append(tokens["input_ids"].squeeze(0))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x = self.samples[idx]
        return x[:-1], x[1:]
