import torch
import torch.nn as nn
import torch.nn.functional as F


class AdditiveAttention(nn.Module):
    def __init__(self, encoder_dim, decoder_dim, attention_dim):
        super().__init__()
        self.encoder_proj = nn.Linear(encoder_dim, attention_dim, bias=False)
        self.decoder_proj = nn.Linear(decoder_dim, attention_dim, bias=False)
        self.score = nn.Linear(attention_dim, 1, bias=False)

    def forward(self, decoder_state, encoder_outputs):
        query = self.decoder_proj(decoder_state).unsqueeze(1)
        keys = self.encoder_proj(encoder_outputs)
        scores = self.score(torch.tanh(keys + query)).squeeze(-1)
        weights = F.softmax(scores, dim=1)
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, weights


class GPRTransNetPro(nn.Module):
    """Baseline GPRTransNet-Pro sequence-to-sequence model.

    Input B-scan layout is [B, 1, num_ascans, scan_length]. Each A-scan is one
    encoder time step. The model outputs normalized epsilon maps in
    [B, 1, output_depth, decode_steps].
    """

    def __init__(
        self,
        scan_length=1200,
        output_depth=90,
        wave_embedding_dim=128,
        hidden_size=128,
        num_layers=2,
        attention_dim=128,
    ):
        super().__init__()
        self.scan_length = int(scan_length)
        self.output_depth = int(output_depth)
        self.wave_embedding_dim = int(wave_embedding_dim)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)

        self.wave_embedding = nn.Sequential(
            nn.Linear(self.scan_length, self.wave_embedding_dim),
            nn.LayerNorm(self.wave_embedding_dim),
            nn.ReLU(inplace=True),
        )
        self.encoder = nn.GRU(
            input_size=self.wave_embedding_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=True,
        )

        encoder_dim = self.hidden_size * 2
        self.encoder_to_decoder = nn.Linear(encoder_dim, self.hidden_size)
        self.target_embedding = nn.Sequential(
            nn.Linear(self.output_depth, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.ReLU(inplace=True),
        )
        self.attention = AdditiveAttention(
            encoder_dim=encoder_dim,
            decoder_dim=self.hidden_size,
            attention_dim=attention_dim,
        )
        self.decoder = nn.GRU(
            input_size=self.hidden_size + encoder_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=False,
        )
        self.output_head = nn.Sequential(
            nn.Linear(self.hidden_size + encoder_dim, self.hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_size, self.output_depth),
            nn.Sigmoid(),
        )
        self.start_column = nn.Parameter(torch.full((self.output_depth,), 0.5))

    @property
    def config(self):
        return {
            "scan_length": self.scan_length,
            "output_depth": self.output_depth,
            "wave_embedding_dim": self.wave_embedding_dim,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
        }

    def _prepare_observe(self, observe):
        if observe.dim() == 4 and observe.size(1) == 1:
            observe = observe.squeeze(1)
        if observe.dim() != 3:
            raise ValueError(
                "observe must have shape [B,1,num_ascans,scan_length] or "
                f"[B,num_ascans,scan_length], got {tuple(observe.shape)}"
            )
        if observe.size(-1) != self.scan_length:
            raise ValueError(
                f"Expected scan_length={self.scan_length}, got {observe.size(-1)}"
            )
        return observe

    def _prepare_target(self, target):
        if target is None:
            return None
        if target.dim() == 4 and target.size(1) == 1:
            target = target.squeeze(1)
        if target.dim() != 3:
            raise ValueError(
                "target must have shape [B,1,depth,width] or [B,depth,width], "
                f"got {tuple(target.shape)}"
            )
        if target.size(1) != self.output_depth:
            raise ValueError(
                f"Expected target depth={self.output_depth}, got {target.size(1)}"
            )
        return target

    def _init_decoder_hidden(self, encoder_hidden):
        # encoder_hidden: [num_layers * 2, B, H]
        by_layer = encoder_hidden.view(self.num_layers, 2, encoder_hidden.size(1), self.hidden_size)
        merged = torch.cat((by_layer[:, 0], by_layer[:, 1]), dim=-1)
        return torch.tanh(self.encoder_to_decoder(merged))

    def encode(self, observe):
        observe = self._prepare_observe(observe)
        embedded = self.wave_embedding(observe)
        encoder_outputs, encoder_hidden = self.encoder(embedded)
        decoder_hidden = self._init_decoder_hidden(encoder_hidden)
        return encoder_outputs, decoder_hidden

    def forward(
        self,
        observe,
        target=None,
        teacher_forcing_ratio=0.0,
        max_decode_steps=None,
        return_attention=False,
    ):
        target = self._prepare_target(target)
        encoder_outputs, decoder_hidden = self.encode(observe)
        batch_size = encoder_outputs.size(0)

        if max_decode_steps is None:
            max_decode_steps = target.size(-1) if target is not None else encoder_outputs.size(1)
        max_decode_steps = int(max_decode_steps)
        if max_decode_steps <= 0:
            raise ValueError("max_decode_steps must be positive")

        prev_column = self.start_column.unsqueeze(0).expand(batch_size, -1)
        outputs = []
        attentions = []

        for step in range(max_decode_steps):
            if step > 0 and target is not None and teacher_forcing_ratio > 0.0:
                use_teacher = torch.rand((), device=encoder_outputs.device).item() < teacher_forcing_ratio
                if use_teacher:
                    prev_column = target[:, :, step - 1]

            decoder_state = decoder_hidden[-1]
            context, weights = self.attention(decoder_state, encoder_outputs)
            target_emb = self.target_embedding(prev_column)
            decoder_input = torch.cat((target_emb, context), dim=-1).unsqueeze(1)
            decoder_output, decoder_hidden = self.decoder(decoder_input, decoder_hidden)
            decoder_output = decoder_output.squeeze(1)
            pred_column = self.output_head(torch.cat((decoder_output, context), dim=-1))

            outputs.append(pred_column.unsqueeze(-1))
            if return_attention:
                attentions.append(weights.unsqueeze(1))
            prev_column = pred_column

        eps = torch.cat(outputs, dim=-1).unsqueeze(1)
        if return_attention:
            attn = torch.cat(attentions, dim=1) if attentions else None
            return eps, attn
        return eps
