"""Shared Phase 0 code: pinned weights, and HTDemucs with STFT/iSTFT cut out.

HTDemucs runs two branches, one on a spectrogram and one on the waveform:

    mix --> STFT --> [ frequency branch ] --> iSTFT --(+)--> stems
     \\------------> [ time branch      ] -----------/

Only the bracketed network goes into the ONNX graph. The STFT, iSTFT and final
sum are host code: `pre_process` and `post_process` here, C++ in Phase 1.

Tensor shapes (B=1 batch, S=4 stems, C=2 audio channels):
    mix       [B, C, SEGMENT_SAMPLES]      waveform
    spec      [B, C*2, BINS, FRAMES]       channels are L.re, L.im, R.re, R.im
    freq_out  [B, S, C*2, BINS, FRAMES]    same channel layout, per stem
    time_out  [B, S, C, SEGMENT_SAMPLES]   waveform, per stem
"""
import os

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import torch
from huggingface_hub import hf_hub_download

from demucs.hf import load_safetensors_model
from demucs.htdemucs import HTDemucs

WEIGHTS_REPO = "adefossez/HTDemucs"
WEIGHTS_REVISION = "cbc8a9b1a87023b7fd74e7b3412e6321c0eab003"
WEIGHTS_FILE = "955717e8.safetensors"

# Stem order in the model output. Note that "other" comes before "vocals".
STEMS = ["drums", "bass", "other", "vocals"]
MODEL_SAMPLE_RATE = 44100
SEGMENT_SAMPLES = 343980  # 7.8 s
N_FFT = 4096
HOP = 1024
BINS = N_FFT // 2  # the Nyquist bin is dropped
FRAMES = 336  # ceil(SEGMENT_SAMPLES / HOP)


def load_model() -> HTDemucs:
    """Load the pinned htdemucs weights, checking the constants above hold."""
    path = hf_hub_download(WEIGHTS_REPO, WEIGHTS_FILE, revision=WEIGHTS_REVISION)
    model = load_safetensors_model(path).eval()
    assert isinstance(model, HTDemucs)
    assert model.sources == STEMS
    assert model.samplerate == MODEL_SAMPLE_RATE
    assert int(model.segment * model.samplerate) == SEGMENT_SAMPLES
    assert (model.nfft, model.hop_length) == (N_FFT, HOP)
    assert model.cac and model.use_train_segment and model.audio_channels == 2
    return model


class HTDemucsCore(torch.nn.Module):
    """The network without STFT/iSTFT: (mix, spec) -> (freq_out, time_out).

    Rather than copy Demucs' long forward(), this swaps the four spectrogram
    methods it calls. `_spec` returns the spectrogram we were given, and
    `_ispec` captures the frequency output and returns zero, so forward()'s
    final "time + frequency" sum yields the time branch alone.
    """

    def __init__(self, model: HTDemucs):
        super().__init__()
        self.model = model
        self._freq_out = None
        model._spec = lambda mix: self._spec_in
        model._magnitude = lambda z: z
        model._mask = lambda z, m: m
        model._ispec = self._capture

    def _capture(self, freq_out, length=None, scale=0):
        self._freq_out = freq_out
        return 0.0

    def forward(self, mix, spec):
        self._spec_in = spec
        time_out = self.model(mix)
        freq_out, self._freq_out, self._spec_in = self._freq_out, None, None
        return freq_out, time_out


def pre_process(model: HTDemucs, mix: torch.Tensor) -> torch.Tensor:
    """mix -> spec, using Demucs' own STFT. Needs an unwrapped model."""
    return HTDemucs._magnitude(model, HTDemucs._spec(model, mix))


def post_process(model: HTDemucs, freq_out, time_out) -> torch.Tensor:
    """(freq_out, time_out) -> stems [B, S, C, SEGMENT_SAMPLES]."""
    z = HTDemucs._mask(model, None, freq_out)
    return HTDemucs._ispec(model, z, SEGMENT_SAMPLES) + time_out


def error_db(test: torch.Tensor, reference: torch.Tensor, mix: torch.Tensor):
    """Per-stem RMS error relative to the mix RMS, in dB (more negative = better).

    Measured against the mix, not the stem, so a near-silent stem does not
    produce a meaningless ratio. Stems are on dim -3: [..., S, C, T].
    """
    err = (test.double() - reference.double()).pow(2).mean(dim=(-1, -2)).sqrt()
    ratio = err / mix.double().pow(2).mean().sqrt()
    db = 20 * torch.log10(ratio.clamp_min(1e-12))
    return dict(zip(STEMS, db.reshape(-1).tolist()))
