import torch
import torch.nn as nn

class TransformerDecoderLM(nn.Module):
    """
    Transformer Decoder Language Model for text generation.
    """

    def __init__(self, vocab_size, d_model, n_heads, n_layers, max_len):
        super().__init__()

        # Token and positional embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_len, d_model)

        # Transformer decoder stack
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=n_layers)

        # Output projection to vocabulary
        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids):
        """
        input_ids: Tensor of shape (batch_size, seq_len)
        """
        batch_size, seq_len = input_ids.size()

        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)

        x = self.decoder(x, x)
        logits = self.fc_out(x)

        return logits
