from env2d import Env, collect, save_png, save_html
import time

import torch
import torch.nn as nn
import torch.nn.functional as F



"""

Tokenizer - Dynamics model - pretrained agent - agent rl in dreams



"""



"""

Encoder - Decoder

After applying the encoder, the representations are read out of the latent tokens using a linear projection to a smaller channel dimension followed by a tanh activation.


We give patch tokens (image divdied to sections)

We train the tokenizer using a straightforward reconstruction objective, consisting of mean squared error and LPIPS22 loss

efficient transformer architecture


we start from a standard transformer with pre-layer RMSNorm, RoPE, and SwiGLU. We employ QKNorm and attention logit soft capping to increase training stability.


"""

LOGIT_CAP = 50.0


class RoPE(nn.Module):
    """Rotary position embedding: rotate each pair of dims by an angle that grows with position."""

    def __init__(self, head_dim, max_len, base=10000.0):
        super().__init__()
        freqs = base ** (-torch.arange(0, head_dim, 2).float() / head_dim)  # (D/2,)
        angles = torch.arange(max_len).float()[:, None] * freqs[None]       # (L, D/2)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x):  # (..., L, head_dim)
        L = x.shape[-2]
        cos, sin = self.cos[:L], self.sin[:L]
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class Attention(nn.Module):
    """Self-attention with RoPE, QKNorm and logit soft capping."""

    def __init__(self, dim, heads, max_len):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.rope = RoPE(dim // heads, max_len)
        self.scale = nn.Parameter(torch.full((heads, 1, 1), 10.0))  # QKNorm temperature

    def forward(self, x, mask):  # x: (N, L, D), mask: (L, L) bool, True = may attend
        N, L, D = x.shape
        q, k, v = self.qkv(x).view(N, L, 3, self.heads, -1).permute(2, 0, 3, 1, 4)  # (N, h, L, d)
        # QKNorm: unit-length queries and keys, so logits are cosine similarity * scale
        q = self.rope(F.normalize(q, dim=-1))
        k = self.rope(F.normalize(k, dim=-1))
        logits = self.scale * (q @ k.transpose(-1, -2))
        logits = LOGIT_CAP * torch.tanh(logits / LOGIT_CAP)  # soft capping
        logits = logits.masked_fill(~mask, float("-inf"))
        out = logits.softmax(-1) @ v
        return self.out(out.transpose(1, 2).reshape(N, L, D))


class SwiGLU(nn.Module):
    def __init__(self, dim):
        super().__init__()
        hidden = int(dim * 8 / 3)
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.value = nn.Linear(dim, hidden, bias=False)
        self.out = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.out(F.silu(self.gate(x)) * self.value(x))


class Block(nn.Module):
    """Pre-norm transformer layer over x: (B, T, S, D) = batch, frames, tokens per frame, dim.
    A space layer attends among the S tokens of one frame.
    A time layer attends, causally, among the T copies of one token across frames."""

    def __init__(self, dim, heads, max_len, time):
        super().__init__()
        self.time = time
        self.norm1, self.norm2 = nn.RMSNorm(dim), nn.RMSNorm(dim)
        self.attn = Attention(dim, heads, max_len)
        self.mlp = SwiGLU(dim)

    def forward(self, x, space_mask):
        B, T, S, D = x.shape
        h = self.norm1(x)
        if self.time:
            causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            h = self.attn(h.transpose(1, 2).reshape(B * S, T, D), causal)
            h = h.view(B, S, T, D).transpose(1, 2)
        else:
            h = self.attn(h.reshape(B * T, S, D), space_mask).view(B, T, S, D)
        x = x + h
        return x + self.mlp(self.norm2(x))


class Tokenizer(nn.Module):
    """Causal video tokenizer: frames (B, T, 3, H, W) in [0, 1] <-> latents (B, T, n_latents, latent_dim) in [-1, 1].

    Every frame is a sequence of [patch tokens, latent tokens].
      encoder: patches attend to patches, latents attend to everything  -> latents collect the image
      bottleneck: linear to latent_dim, then tanh
      decoder: latents attend to latents, patches attend to everything  -> patches read the latents
    """

    def __init__(self, image=64, patch=8, dim=128, depth=4, heads=4,
                 n_latents=16, latent_dim=16, max_frames=64, time_every=4):
        super().__init__()
        self.patch, self.grid = patch, image // patch
        n_patches, patch_dim = self.grid**2, 3 * patch * patch
        seq = n_patches + n_latents
        max_len = max(seq, max_frames)

        def blocks():  # time attention only in every `time_every`-th layer, the rest are space layers
            return nn.ModuleList(Block(dim, heads, max_len, time=(i % time_every == time_every - 1))
                                 for i in range(depth))

        # encoder
        self.patch_in = nn.Linear(patch_dim, dim)
        self.mask_token = nn.Parameter(torch.zeros(dim))                    # stands in for dropped patches
        self.latent_tokens = nn.Parameter(torch.randn(n_latents, dim) * 0.02)
        self.encoder = blocks()
        self.to_latent = nn.Sequential(nn.RMSNorm(dim), nn.Linear(dim, latent_dim))
        # decoder
        self.from_latent = nn.Linear(latent_dim, dim)
        self.patch_tokens = nn.Parameter(torch.randn(n_patches, dim) * 0.02)  # learned read-out tokens
        self.decoder = blocks()
        self.patch_out = nn.Sequential(nn.RMSNorm(dim), nn.Linear(dim, patch_dim))

        # space attention masks, [row, col] = may token `row` attend to token `col`
        is_latent = torch.arange(seq) >= n_patches
        self.register_buffer("enc_mask", is_latent[:, None] | ~is_latent[None, :], persistent=False)
        self.register_buffer("dec_mask", ~is_latent[:, None] | is_latent[None, :], persistent=False)
        self.n_patches = n_patches

    def patchify(self, x):  # (B, T, 3, H, W) -> (B, T, n_patches, 3*p*p)
        B, T = x.shape[:2]
        g, p = self.grid, self.patch
        return x.view(B, T, 3, g, p, g, p).permute(0, 1, 3, 5, 2, 4, 6).reshape(B, T, g * g, 3 * p * p)

    def unpatchify(self, x):  # inverse of patchify
        B, T = x.shape[:2]
        g, p = self.grid, self.patch
        return x.view(B, T, g, g, 3, p, p).permute(0, 1, 4, 2, 5, 3, 6).reshape(B, T, 3, g * p, g * p)

    def encode(self, frames, drop_patches=False):
        B, T = frames.shape[:2]
        x = self.patch_in(self.patchify(frames))                           # (B, T, P, D)
        if drop_patches:  # masked autoencoding: drop probability drawn per frame from U(0, 0.9)
            p = torch.rand(B, T, 1, device=x.device) * 0.9
            drop = torch.rand(B, T, self.n_patches, device=x.device) < p
            x = torch.where(drop[..., None], self.mask_token, x)
        x = torch.cat([x, self.latent_tokens.expand(B, T, -1, -1)], dim=2)  # (B, T, P + L, D)
        for block in self.encoder:
            x = block(x, self.enc_mask)
        return torch.tanh(self.to_latent(x[:, :, self.n_patches:]))         # (B, T, L, latent_dim)

    def decode(self, z):
        B, T = z.shape[:2]
        x = torch.cat([self.patch_tokens.expand(B, T, -1, -1), self.from_latent(z)], dim=2)
        for block in self.decoder:
            x = block(x, self.dec_mask)
        return self.unpatchify(self.patch_out(x[:, :, :self.n_patches]))   # (B, T, 3, H, W)

    def forward(self, frames):
        return self.decode(self.encode(frames, drop_patches=self.training))


device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)

# ---- data: keep it as uint8 on CPU, convert per batch ----
data = collect(n=512, steps=64)
obs = torch.from_numpy(data["obs"])        # (N, T+1, H, W, 3) uint8
action = torch.from_numpy(data["action"])  # (N, T) int64
CLIP = 8                                   # frames per training clip


def to_input(frames):  # (B, T, H, W, 3) uint8 -> (B, T, 3, H, W) float in [0, 1]
    return frames.to(device).permute(0, 1, 4, 2, 3).float() / 255


def get_batch(batch_size=32):
    n = torch.randint(0, obs.shape[0], (batch_size, 1))             # which episode
    t = torch.randint(0, obs.shape[1] - CLIP + 1, (batch_size, 1))  # where the clip starts
    return to_input(obs[n, t + torch.arange(CLIP)])

def train_tokenizer():
    STEPS = 7000
    BATCH_SIZE = 32

    model = Tokenizer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    print(sum(p.numel() for p in model.parameters()), "parameters")

    # ---- training loop ----
    LOG_EVERY = 200
    last_time, last_step = time.perf_counter(), 0
    for step in range(STEPS):
        frames = get_batch(BATCH_SIZE)
        loss = F.mse_loss(model(frames), frames)  # tokenizer: reconstruct the same frames

        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % LOG_EVERY == 0:
            loss_value = loss.item()  # also waits for the GPU to finish, so the timing below is honest
            now = time.perf_counter()
            per_step = (now - last_time) / max(step - last_step, 1)
            last_time, last_step = now, step
            print(f"step {step:5d}  loss {loss_value:.5f}  {per_step * 1e3:6.1f} ms/step  "
                f"{per_step / BATCH_SIZE * 1e3:6.2f} ms/clip  {BATCH_SIZE / per_step:6.0f} clips/s")

    # ---- look at the result: one clip, top row = truth, bottom row = reconstruction ----
    model.eval()
    with torch.no_grad():
        frames = get_batch(4)
        recon = model(frames)
        print(f"eval mse (no patches dropped) {F.mse_loss(recon, frames).item():.5f}")


    def to_image(x):  # (T, 3, H, W) float -> (T, H, W, 3) uint8 numpy
        return (x.clamp(0, 1) * 255).byte().permute(0, 2, 3, 1).cpu().numpy()


    print("wrote", save_png("recon.png", [to_image(frames[0]), to_image(recon[0])]))
    torch.save(model.state_dict(), "out/tokenizer.pt")
    # later: model.load_state_dict(torch.load("out/tokenizer.pt"))



    """
    - LPIPS loss: it compares images through a pretrained VGG/AlexNet network, so it needs the lpips package and a weights download. 
        I left it out to avoid the extra dependency. On this env it would add little, since LPIPS is tuned for natural-image texture 
        and the frames here are three flat-coloured shapes on a plain background. For real video it matters a lot, because MSE alone gives blurry reconstructions.
        The paper's loss is MSE + 0.2 × LPIPS.
    - 1D RoPE in space: I reused the same 1D RoPE class for both space and time because it was less code.
        The cost is that the model sees patches as one long row, so a patch and the one directly below it look "8 apart" instead of adjacent. 
        The model can still learn the layout on an 8×8 grid, but 2D RoPE (half the dims rotated by row, half by column) is the natural choice for images. 
        I said this "differs from the paper", but I'm not certain the paper spells out how RoPE is applied across the patch grid, so that was overstated.


    """
    