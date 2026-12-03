from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel


FULL_CLS_ARCH = "full_cls"
READOUT_CLS_ARCH = "readout_cls"


def ensure_finite_(x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        x.masked_fill_(torch.isinf(x) & (x > 0), 1e4)
        x.masked_fill_(torch.isinf(x) & (x < 0), -1e4)
        x.masked_fill_(torch.isnan(x), 0.0)
    return x


class ValueModel(nn.Module):
    """Value model adapter for Dream backbones."""

    def __init__(
        self,
        backbone_model: nn.Module,
        n_layers: int = 28,
        mask_id: int = 151666,
        architecture: str = FULL_CLS_ARCH,
        readout_heads: int = 8,
    ):
        super().__init__()
        self.config = backbone_model.config
        self.mask_id = int(mask_id)
        self.architecture = str(architecture)
        self.supports_cached_counterfactual = self.architecture == READOUT_CLS_ARCH
        self.backbone_family = "dream"
        self.dream = backbone_model

        total_layers = len(self.dream.model.layers)
        self.n_layers = min(int(n_layers), total_layers)
        self.dream.model.layers = self.dream.model.layers[: self.n_layers]

        hidden_size = int(self.config.hidden_size)
        self.hidden_size = hidden_size

        self.time_embed = nn.Sequential(
            nn.Linear(1, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

        if self.architecture == FULL_CLS_ARCH:
            self.cls_embedding = nn.Parameter(torch.empty(1, 1, hidden_size))
            nn.init.normal_(self.cls_embedding, mean=0.0, std=0.02)
        elif self.architecture == READOUT_CLS_ARCH:
            if hidden_size % int(readout_heads) != 0:
                raise ValueError(
                    f"readout_heads={readout_heads} must divide hidden_size={hidden_size}"
                )
            self.cls_query = nn.Parameter(torch.empty(1, 1, hidden_size))
            nn.init.normal_(self.cls_query, mean=0.0, std=0.02)
            self.readout_attn = nn.MultiheadAttention(
                embed_dim=hidden_size,
                num_heads=int(readout_heads),
                dropout=0.0,
                batch_first=True,
            )
            self.readout_norm = nn.LayerNorm(hidden_size)
            self.readout_ff = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.SiLU(),
                nn.Linear(hidden_size, hidden_size),
            )
            self.readout_ff_norm = nn.LayerNorm(hidden_size)
        else:
            raise ValueError(
                f"Unknown value model architecture: {self.architecture}. "
                f"Expected one of: {FULL_CLS_ARCH}, {READOUT_CLS_ARCH}."
            )

        self.regression_head = nn.Sequential(
            nn.Linear(hidden_size, 2048),
            nn.SiLU(),
            nn.Linear(2048, 512),
            nn.SiLU(),
            nn.Linear(512, 1),
            nn.Sigmoid(),
        )

    def get_backbone_blocks(self):
        return self.dream.model.layers

    def get_backbone_final_norm(self):
        return getattr(self.dream.model, "norm", None)

    def _default_cls_attend_to(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        cls_attend_to = input_ids.ne(self.mask_id)
        if attention_mask is not None:
            cls_attend_to = cls_attend_to & attention_mask.bool()
        return cls_attend_to

    def _normalize_attention_mask(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if attention_mask is None:
            return torch.ones_like(input_ids, dtype=torch.long)
        return attention_mask.to(device=input_ids.device, dtype=torch.long)

    def _compute_time_query(self, t: torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        return self.time_embed(t.to(torch.float32)).to(device=device, dtype=dtype).unsqueeze(1)

    def _embed_content_tokens(
        self,
        input_ids: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        x = self.dream.model.embed_tokens(input_ids)
        x = x + self._compute_time_query(t, x.dtype, input_ids.device)
        return x

    def _content_attention_bias(
        self,
        attention_mask: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        batch_size, seq_len = attention_mask.shape
        attention_bias = torch.zeros((batch_size, 1, seq_len, seq_len), device=attention_mask.device, dtype=dtype)
        key_visibility = attention_mask.to(dtype=dtype)[:, None, None, :]
        attention_bias = attention_bias + ((1.0 - key_visibility) * -1e4)
        ensure_finite_(attention_bias)
        return attention_bias

    def _forward_backbone(self, x: torch.Tensor, attention_bias: torch.Tensor) -> torch.Tensor:
        outputs = self.dream.model(
            input_ids=None,
            attention_mask=attention_bias,
            inputs_embeds=x,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )
        return outputs.last_hidden_state

    def _prepare_full_cls_inputs(
        self,
        input_ids: torch.Tensor,
        t: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        cls_attend_to: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        token_x = self.dream.model.embed_tokens(input_ids)
        cls_x = self.cls_embedding.expand(batch_size, -1, -1).to(device=device, dtype=token_x.dtype)
        x = torch.cat([cls_x, token_x], dim=1)
        x = x + self._compute_time_query(t, x.dtype, device)

        attention_mask = self._normalize_attention_mask(input_ids, attention_mask)
        if cls_attend_to is None:
            cls_attend_to = self._default_cls_attend_to(input_ids, attention_mask)
        else:
            if cls_attend_to.shape != input_ids.shape:
                raise ValueError(
                    "cls_attend_to must match input_ids shape. "
                    f"Got {tuple(cls_attend_to.shape)} vs {tuple(input_ids.shape)}."
                )
            cls_attend_to = cls_attend_to.to(device=device).bool() & attention_mask.bool()

        cls_mask = torch.ones((batch_size, 1), device=device, dtype=torch.long)
        full_attention_mask = torch.cat([cls_mask, attention_mask], dim=1)

        full_seq_len = seq_len + 1
        attention_bias = torch.zeros(
            (batch_size, 1, full_seq_len, full_seq_len),
            device=device,
            dtype=x.dtype,
        )
        key_visibility = full_attention_mask.to(dtype=x.dtype)[:, None, None, :]
        attention_bias = attention_bias + ((1.0 - key_visibility) * -1e4)

        cls_visibility = torch.cat(
            [
                torch.ones((batch_size, 1), device=device, dtype=torch.bool),
                cls_attend_to.to(device=device, dtype=torch.bool),
            ],
            dim=1,
        )
        attention_bias[:, :, 0:1, :] = (1.0 - cls_visibility.to(dtype=x.dtype)[:, None, None, :]) * -1e4
        ensure_finite_(attention_bias)
        return x, attention_bias

    def encode_tokens(
        self,
        input_ids: torch.Tensor,
        t: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attention_mask = self._normalize_attention_mask(input_ids, attention_mask)
        x = self._embed_content_tokens(input_ids, t)
        attention_bias = self._content_attention_bias(attention_mask, x.dtype)
        return self._forward_backbone(x, attention_bias)

    def score_encoded(
        self,
        encoded_tokens: torch.Tensor,
        t: torch.Tensor,
        attention_mask: torch.Tensor,
        cls_attend_to: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.architecture != READOUT_CLS_ARCH:
            raise RuntimeError("score_encoded is only available for readout_cls architecture")

        if attention_mask.dim() != 2:
            raise ValueError(f"attention_mask must have shape (B, L), got {tuple(attention_mask.shape)}")

        batch_encoded, _, _ = encoded_tokens.shape
        if batch_encoded != attention_mask.shape[0]:
            if batch_encoded == 1:
                encoded_tokens = encoded_tokens.expand(attention_mask.shape[0], -1, -1)
                batch_encoded = encoded_tokens.shape[0]
            else:
                raise ValueError(
                    "encoded_tokens batch must match attention_mask batch. "
                    f"Got {batch_encoded} vs {attention_mask.shape[0]}."
                )

        if cls_attend_to is None:
            if input_ids is None:
                raise ValueError("input_ids is required when cls_attend_to is not provided")
            if input_ids.shape[0] != batch_encoded:
                if input_ids.shape[0] == 1:
                    input_ids = input_ids.expand(batch_encoded, -1)
                else:
                    raise ValueError(
                        "input_ids batch must match encoded_tokens batch. "
                        f"Got {input_ids.shape[0]} vs {batch_encoded}."
                    )
            cls_attend_to = self._default_cls_attend_to(input_ids, attention_mask)
        else:
            if cls_attend_to.shape != attention_mask.shape:
                raise ValueError(
                    "cls_attend_to must match attention_mask shape. "
                    f"Got {tuple(cls_attend_to.shape)} vs {tuple(attention_mask.shape)}."
                )
            cls_attend_to = cls_attend_to.to(attention_mask.device).bool() & attention_mask.bool()

        query_batch = batch_encoded
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        if t.shape[0] != query_batch:
            if t.shape[0] == 1:
                t = t.expand(query_batch, -1)
            else:
                raise ValueError(f"t batch must match encoded batch. Got {t.shape[0]} vs {query_batch}.")

        token_features = encoded_tokens.to(torch.float32)
        query = self.cls_query.expand(query_batch, -1, -1).to(device=token_features.device, dtype=torch.float32)
        query = query + self._compute_time_query(t, torch.float32, token_features.device)

        visible = cls_attend_to.bool() & attention_mask.bool()
        has_any_visible = visible.any(dim=1, keepdim=True)
        visible = torch.where(has_any_visible, visible, attention_mask.bool())
        key_padding_mask = ~visible

        attn_out, _ = self.readout_attn(
            query=query,
            key=token_features,
            value=token_features,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        cls_hidden = self.readout_norm(query + attn_out)
        cls_hidden = self.readout_ff_norm(cls_hidden + self.readout_ff(cls_hidden))
        return self.regression_head(cls_hidden.squeeze(1).to(torch.float32))

    def score_masked_views(
        self,
        input_ids: torch.Tensor,
        t: torch.Tensor,
        attention_mask: torch.Tensor,
        cls_attend_to: torch.Tensor,
    ) -> torch.Tensor:
        if cls_attend_to.dim() != 2:
            raise ValueError(f"cls_attend_to must have shape (N, L), got {tuple(cls_attend_to.shape)}")

        if self.architecture == READOUT_CLS_ARCH:
            encoded = self.encode_tokens(input_ids=input_ids, t=t, attention_mask=attention_mask)
            att = attention_mask
            if att.shape[0] == 1 and cls_attend_to.shape[0] > 1:
                att = att.expand(cls_attend_to.shape[0], -1)
            return self.score_encoded(
                encoded_tokens=encoded,
                t=t,
                attention_mask=att,
                cls_attend_to=cls_attend_to,
                input_ids=input_ids,
            ).squeeze(-1)

        repeat_n = cls_attend_to.shape[0]
        if input_ids.shape[0] != 1:
            raise ValueError("score_masked_views expects a single-row input for full_cls architecture")
        t_batch = t if t.shape[0] == repeat_n else t.expand(repeat_n, -1)
        repeated_input = input_ids.expand(repeat_n, -1)
        repeated_mask = attention_mask.expand(repeat_n, -1)
        return self(
            repeated_input,
            t_batch,
            attention_mask=repeated_mask,
            cls_attend_to=cls_attend_to,
        ).squeeze(-1)

    def forward(
        self,
        input_ids: torch.Tensor,
        t: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        cls_attend_to: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.architecture == FULL_CLS_ARCH:
            x, attention_bias = self._prepare_full_cls_inputs(
                input_ids=input_ids,
                t=t,
                attention_mask=attention_mask,
                cls_attend_to=cls_attend_to,
            )
            x = self._forward_backbone(x, attention_bias)
            cls_hidden = x[:, 0, :]
            return self.regression_head(cls_hidden.to(torch.float32))

        attention_mask = self._normalize_attention_mask(input_ids, attention_mask)
        encoded = self.encode_tokens(input_ids=input_ids, t=t, attention_mask=attention_mask)
        return self.score_encoded(
            encoded_tokens=encoded,
            t=t,
            attention_mask=attention_mask,
            cls_attend_to=cls_attend_to,
            input_ids=input_ids,
        )

    @classmethod
    def from_pretrained(
        cls,
        path: str,
        n_layers: int = 28,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float16,
        mask_id: int = 151666,
        architecture: str = FULL_CLS_ARCH,
        readout_heads: int = 8,
    ):
        dream_model = AutoModel.from_pretrained(
            path,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
        ).to(device)
        val_model = cls(
            backbone_model=dream_model,
            n_layers=n_layers,
            mask_id=mask_id,
            architecture=architecture,
            readout_heads=readout_heads,
        ).to(device)

        val_model.dream.to(torch_dtype)
        val_model.time_embed.to(torch.float32)
        val_model.regression_head.to(torch.float32)
        if hasattr(val_model, "cls_embedding"):
            val_model.cls_embedding.data = val_model.cls_embedding.data.to(torch.float32)
        if hasattr(val_model, "cls_query"):
            val_model.cls_query.data = val_model.cls_query.data.to(torch.float32)
        if hasattr(val_model, "readout_attn"):
            val_model.readout_attn.to(torch.float32)
            val_model.readout_norm.to(torch.float32)
            val_model.readout_ff.to(torch.float32)
            val_model.readout_ff_norm.to(torch.float32)
        return val_model


CLSValueModel = ValueModel


class DreamCLSTimeOnly(ValueModel):
    """Encode content without time; condition only the readout query."""

    def __init__(self, *args, architecture=READOUT_CLS_ARCH, **kwargs):
        if architecture != READOUT_CLS_ARCH:
            raise ValueError("Dream CURE requires readout_cls")
        super().__init__(*args, architecture=architecture, **kwargs)

    def _embed_content_tokens(self, input_ids: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.dream.model.embed_tokens(input_ids)


def load_dream_value_model(backbone_path, checkpoint, device, mask_id):
    model = DreamCLSTimeOnly.from_pretrained(
        backbone_path, n_layers=8, device=device, mask_id=mask_id,
        architecture=READOUT_CLS_ARCH, readout_heads=8,
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True)
    return model.eval()
