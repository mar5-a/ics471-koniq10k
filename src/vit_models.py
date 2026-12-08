import torch
from torch import nn


class EncoderBlock(nn.Module):

    def __init__(self, d_model, heads, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)
        self.residual_dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(4 * d_model, d_model),
                                 nn.Dropout(dropout))

    def forward(self, x):
        normalized = self.norm1(x)
        attended, _ = self.attention(normalized, normalized, normalized, need_weights=False)
        x = x + self.residual_dropout(attended)
        return x + self.ffn(self.norm2(x))


class QualityViT(nn.Module):
    def __init__(self, blocks=2, d_model=128, heads=2, dropout=0.1,
                 image_size=(192, 256), patch_size=16):
        super().__init__()
        if blocks < 1 or d_model % heads or any(s % patch_size for s in image_size):
            raise ValueError('Require positive blocks, divisible heads, and complete patches')
        self.image_size = tuple(image_size)
        self.num_patches = (image_size[0] // patch_size) * (image_size[1] // patch_size)

        self.patch_embedding = nn.Conv2d(3, d_model, patch_size, stride=patch_size)
        self.position = nn.Parameter(torch.empty(1, self.num_patches, d_model))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.embedding_dropout = nn.Dropout(dropout)
        self.blocks = nn.Sequential(*(EncoderBlock(d_model, heads, dropout) for _ in range(blocks)))
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, images):
        if tuple(images.shape[-2:]) != self.image_size:
            raise ValueError(f'Expected images of size {self.image_size}')
        tokens = self.patch_embedding(images).flatten(2).transpose(1, 2)
        tokens = self.embedding_dropout(tokens + self.position)

        tokens = self.norm(self.blocks(tokens))
        return self.head(tokens.mean(dim=1))


def study_configurations():
    default = dict(blocks=2, d_model=128, heads=2)
    configurations = [dict(name='default', **default)]
    for factor, values in [('blocks', [1, 4]), ('d_model', [64, 256]), ('heads', [1, 4])]:
        for value in values:
            configurations.append(dict(name=f'{factor}_{value}', **{**default, factor: value}))
    return configurations
