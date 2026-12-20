"""Qwen3-VL causal driving model. Window construction and optimizer policy live outside."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from peft import LoraConfig, inject_adapter_in_model
from torch import Tensor, nn
from torch.nn import functional as F
from transformers import Qwen3VLForConditionalGeneration

from rtra_vla.data.tokenization import BUDGET

from .windows import Batch


def normalized(actions: Tensor) -> Tensor:
    """Map raw [...,4] expert actions to symmetric ranges without changing inputs."""
    return torch.cat((actions[..., :1], 2 * actions[..., 1:] - 1), dim=-1)


def controls(raw: Tensor) -> Tensor:
    """Decode [...,4] unbounded outputs to physical ranges and a binary reverse request."""
    y = raw[..., :3].float().tanh()
    return torch.cat(
        (y[..., :1], (y[..., 1:] + 1) / 2, (raw[..., 3:] >= 0).float()), dim=-1
    )


@dataclass
class Prediction:
    """GPU outputs for just the valid frames in batch-major order."""

    tokens: Tensor  # long [N,K]
    raw: Tensor  # [N,4] before tanh and sigmoid
    text_loss: Tensor | None  # scalar next-token CE, teacher forcing only


def action_losses(raw: Tensor, targets: Tensor) -> Tensor:
    """Return normalized MSE and reverse BCE for [N,4] logits and physical controls."""
    raw = raw.float()
    return torch.stack(
        (
            F.mse_loss(raw[:, :3].tanh(), normalized(targets)[:, :3]),
            F.binary_cross_entropy_with_logits(raw[:, 3], targets[:, 3]),
        )
    )


def losses(pred: Prediction, targets: Tensor) -> Tensor:
    """Return mean text CE, normalized control MSE and reverse BCE for N valid frames."""
    if pred.text_loss is None:
        raise ValueError("Text supervision requires teacher forcing")
    return torch.cat((pred.text_loss.view(1), action_losses(pred.raw, targets)))


@dataclass
class Inputs:
    """Embedded batch with the original native vision stack and rotary positions."""

    embeddings: Tensor
    positions: Tensor
    images: Tensor
    deep: list[Tensor]
    valid: Tensor


class DrivingModel(nn.Module):
    """Use two independent action MLPs on a frozen VLM with optional language LoRA."""

    def __init__(
        self,
        base: Qwen3VLForConditionalGeneration,
        rank: int,
        alpha: int,
        head_width: int,
        embedding_width: int,
        forbidden: list[int],
    ) -> None:
        """Keep the native backbone at rank zero. Positive ranks adapt the text decoder."""
        super().__init__()
        self.base = base.requires_grad_(False)
        text = base.model.language_model
        if rank < 0:
            raise ValueError("Language adapter rank cannot be negative")
        if rank:
            inject_adapter_in_model(
                LoraConfig(
                    r=rank,
                    lora_alpha=alpha,
                    target_modules=[
                        "q_proj",
                        "k_proj",
                        "v_proj",
                        "o_proj",
                        "up_proj",
                        "gate_proj",
                        "down_proj",
                    ],
                ),
                text,
            )
            for p in text.parameters():
                if p.requires_grad:
                    p.data = p.data.float()
        d = base.config.text_config.hidden_size
        self.head = nn.Sequential(
            nn.Linear(d, head_width), nn.SiLU(), nn.Linear(head_width, 4)
        )
        self.project = nn.Sequential(
            nn.Linear(4, embedding_width), nn.SiLU(), nn.Linear(embedding_width, d)
        )
        scale = base.get_input_embeddings().weight[:1024].detach().float().std().item()
        self.action_type = nn.Parameter(torch.randn(d) * scale * 0.5)
        nn.init.normal_(self.project[-1].weight, std=scale * 2 / embedding_width**0.5)
        nn.init.zeros_(self.project[-1].bias)
        self.register_buffer(
            "forbidden", torch.tensor(forbidden, dtype=torch.long), persistent=False
        )

    def action_embedding(self, actions: Tensor) -> Tensor:
        """Project raw float32 [B,T,4] to one continuous [B,T,D] position per action."""
        return self.action_type + self.project(normalized(actions))

    def encode_images(self, batch: Batch) -> tuple[Tensor, list[Tensor]]:
        """Return native pooled and DeepStack rows [visual positions,D] in image order."""
        if batch.pixels is None:
            raise ValueError("Pixel data required when not using cached features")
        device = self.action_type.device
        visual, deep = self.base.model.get_image_features(
            batch.pixels.to(device), batch.grid.to(device)
        )
        return torch.cat(visual), deep

    def prepare(
        self, batch: Batch, vision: tuple[Tensor, list[Tensor]] | None = None
    ) -> Inputs:
        """Compute M-RoPE before substituting continuous actions and native image features."""
        model = self.base.model
        device = self.action_type.device
        pos, _ = model.get_rope_index(batch.ids, batch.grid, attention_mask=batch.mask)
        ids = batch.ids.to(device)
        emb = model.get_input_embeddings()(ids)
        images = ids == self.base.config.image_token_id
        visual, deep = self.encode_images(batch) if vision is None else vision
        emb[images] = visual.to(emb.dtype)
        emb[:, [r + 1 for r in batch.readouts]] = self.action_embedding(
            batch.actions.to(device)
        ).to(emb.dtype)
        return Inputs(emb, pos.to(device), images, deep, batch.valid.to(device))

    def hidden(self, x: Inputs, mask: Tensor | None = None) -> Tensor:
        """Replay embedded prefixes causally, returning [B,L,D] on the model device."""
        # Repeated temporal M-RoPE positions otherwise trigger packed-sequence detection.
        if mask is None:
            mask = torch.ones_like(x.images)
        return self.base.model.language_model(
            inputs_embeds=x.embeddings,
            position_ids=x.positions,
            attention_mask=mask,
            visual_pos_masks=x.images,
            deepstack_visual_embeds=x.deep,
            use_cache=False,
        ).last_hidden_state

    def forward(self, batch: Batch) -> Prediction:
        """Use h0..h9 for next-token CE, h10 for the action, excluding tail padding."""
        x = self.prepare(batch)
        device = x.embeddings.device
        hidden = self.hidden(x, batch.mask.to(device))
        read = torch.tensor(batch.readouts, device=device)
        prev = read[:, None] - torch.arange(BUDGET, 0, -1, device=device)
        logits = self.base.lm_head(hidden[:, prev][x.valid])
        labels = batch.ids.to(device)[:, prev + 1][x.valid]
        ce = F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten())
        return Prediction(
            logits.detach().argmax(-1), self.head(hidden[:, read][x.valid]), ce
        )

    @torch.no_grad()
    def generate(self, batch: Batch) -> Prediction:
        """Greedily process exactly K new tokens per frame, retaining generated history and expert actions."""
        x = self.prepare(batch)
        tokens, states = self.decode(x, batch.readouts)
        raw = torch.stack([self.head(h) for h in states.unbind(1)], 1)
        return Prediction(tokens[x.valid], raw[x.valid], None)

    @torch.no_grad()
    def decode(
        self,
        x: Inputs,
        readouts: list[int],
        choose: Callable[[Tensor], Tensor] | None = None,
        *,
        decision_tokens: int = BUDGET,
        eos_ids: tuple[int, ...] = (),
    ) -> tuple[Tensor, Tensor]:
        """Return [B,T,K] IDs and [B,T,D] final text states on the input device.

        Choose maps masked [B,V] logits to [B,1] IDs. For a single current
        decision, EOS can end the response after one or more content tokens.
        EOS is not consumed here. The collator closes the turn after the action.
        """
        forbidden = self.forbidden
        if eos_ids:
            if len(readouts) != 1 or x.embeddings.size(0) != 1:
                raise ValueError("EOS decoding requires a single current decision")
            ends = forbidden.new_tensor(eos_ids)
            forbidden = forbidden[~torch.isin(forbidden, ends)]
        if type(decision_tokens) is not int or decision_tokens < 1:
            raise ValueError("Need a positive number of decision tokens")
        cache = None
        start = 0
        tokens = []
        states = []
        # Each native DeepStack row corresponds to one flattened image position.
        columns = x.images.nonzero()[:, 1]
        for end in readouts:
            stop = end - decision_tokens + 1
            if stop <= start or end >= x.embeddings.shape[1]:
                raise ValueError("Decision tokens do not fit the frame")
            selected = (columns >= start) & (columns < stop)
            out = self.base.model.language_model(
                inputs_embeds=x.embeddings[:, start:stop],
                position_ids=x.positions[:, :, start:stop],
                past_key_values=cache,
                use_cache=True,
                visual_pos_masks=x.images[:, start:stop],
                deepstack_visual_embeds=[layer[selected] for layer in x.deep],
            )
            generated = []
            for j in range(stop, end + 1):
                logits = self.base.lm_head(out.last_hidden_state[:, -1])
                # The action decoder needs at least one ordinary token.
                logits.index_fill_(
                    -1, forbidden if generated else self.forbidden, float("-inf")
                )
                token = (
                    logits.argmax(-1, keepdim=True)
                    if choose is None
                    else choose(logits)
                )
                if eos_ids and token.item() in eos_ids:
                    break
                generated.append(token)
                out = self.base.model.language_model(
                    input_ids=token,
                    position_ids=x.positions[:, :, j : j + 1],
                    past_key_values=out.past_key_values,
                    use_cache=True,
                )
            tokens.append(torch.cat(generated, dim=1))
            states.append(out.last_hidden_state[:, -1].clone())
            cache = out.past_key_values
            start = end + 1
        return torch.stack(tokens, 1), torch.stack(states, 1)
