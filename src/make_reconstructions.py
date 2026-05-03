from einops import rearrange
import numpy as np
from PIL import Image
import torch


@torch.no_grad()
def make_reconstructions_from_batch(batch, save_dir, epoch, tokenizer):
    check_batch(batch)

    original_frames = tensor_to_np_frames(rearrange(batch['observations'], 'b t c h w -> b t h w c'))
    rec_frames = generate_reconstructions_with_tokenizer(batch, tokenizer)

    # Multi-camera observations stack N cameras along the channel axis
    # (shape `(..., H, W, 3*N)`). PIL cannot save tensors with >4 channels, so
    # we flatten the per-camera RGB panels along the width axis before saving:
    # `(..., H, W, 3*N)` -> `(..., H, N*W, 3)`. For a single-camera run this
    # is a no-op.
    original_frames = _unstack_cameras_along_width(original_frames)
    rec_frames = _unstack_cameras_along_width(rec_frames)

    for i, image in enumerate(map(Image.fromarray, np.concatenate(list(np.concatenate((original_frames, rec_frames), axis=-2)), axis=-3))):
        image.save(save_dir / f'epoch_{epoch:03d}_t_{i:03d}.png')

    return


def _unstack_cameras_along_width(frames: np.ndarray) -> np.ndarray:
    """Lay N stacked-channel cameras out side-by-side.

    Input shape:  (..., H, W, 3*N)
    Output shape: (..., H, N*W, 3)
    """
    *lead, h, w, c = frames.shape
    assert c % 3 == 0, f"expected channel count divisible by 3, got {c}"
    n = c // 3
    if n == 1:
        return frames
    frames = frames.reshape(*lead, h, w, n, 3)           # split channels into (N, 3)
    frames = np.moveaxis(frames, -2, -3)                  # (..., H, N, W, 3)
    frames = frames.reshape(*lead, h, n * w, 3)           # (..., H, N*W, 3)
    return np.ascontiguousarray(frames)


def check_batch(batch):
    required_keys = {'actions', 'ends', 'mask_padding', 'observations', 'rewards'}
    assert required_keys.issubset(batch.keys()), f"missing keys: {required_keys - set(batch.keys())}"
    b, t, _, _, _ = batch['observations'].shape  # (B, T, C, H, W)
    # Continuous actions are (B, T, act_dim); rewards/ends/mask are (B, T).
    assert batch['rewards'].shape == batch['ends'].shape == batch['mask_padding'].shape == (b, t)
    assert batch['actions'].shape[:2] == (b, t)


def tensor_to_np_frames(inputs):
    check_float_btw_0_1(inputs)
    return inputs.mul(255).cpu().numpy().astype(np.uint8)


def check_float_btw_0_1(inputs):
    assert inputs.is_floating_point() and (inputs >= 0).all() and (inputs <= 1).all()


@torch.no_grad()
def generate_reconstructions_with_tokenizer(batch, tokenizer):
    check_batch(batch)
    inputs = rearrange(batch['observations'], 'b t c h w -> (b t) c h w')
    outputs = reconstruct_through_tokenizer(inputs, tokenizer)
    b, t, _, _, _ = batch['observations'].size()
    outputs = rearrange(outputs, '(b t) c h w -> b t h w c', b=b, t=t)
    rec_frames = tensor_to_np_frames(outputs)
    return rec_frames


@torch.no_grad()
def reconstruct_through_tokenizer(inputs, tokenizer):
    check_float_btw_0_1(inputs)
    reconstructions = tokenizer.encode_decode(inputs, should_preprocess=True, should_postprocess=True)
    return torch.clamp(reconstructions, 0, 1)
