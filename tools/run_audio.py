"""Run the reference audio pipeline with the supported ggml inference stage."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from safetensors.torch import save_file
import torch


def run_ggml(args, command, tensor_name, tensor, *, extra=None):
    with tempfile.TemporaryDirectory() as tmp:
        features = Path(tmp) / "input.safetensors"
        tensors = {tensor_name: tensor, **(extra or {})}
        save_file({name: value.cpu().float().contiguous() for name, value in tensors.items()}, str(features))
        ggml_model = args.ggml_model or args.model
        output = subprocess.check_output([
            str(args.binary.resolve()), command, str(ggml_model), str(features),
            str(args.threads), "0",
        ], env={**os.environ, "TSUMUGI_GGML_DEVICE": args.ggml_device})
    return output


def genres(args):
    from sheetsage2_refined.beats import encode_windows, load_encoder
    from sheetsage2_refined.transcribe import load_waveform
    from tsumugi_genres.genres import encoder_file, per_second

    config = json.loads((args.model / "config.json").read_text())
    source = config["encoder"]
    model = str(args.encoder) if args.encoder else source["model"]
    revision = None if args.encoder else source.get("revision")
    device = torch.device(args.device)
    encoder = load_encoder(encoder_file(model, revision), device)
    wave = load_waveform(args.audio)
    features = per_second(encode_windows(encoder, wave, device), config["layers"])
    features = features.cpu()
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return json.loads(run_ggml(args, "genres-features", "features", features))["genres"]


def native_beats_keys(tracker, args):
    from sheetsage2_refined import keys, sections

    if not args.encoder:
        raise ValueError("--native-encoder requires a local --encoder directory")
    # The Torch reference always reads the upstream directory config. The
    # ggml stages always use a self-contained sheetsage2-refined.gguf bundle.
    if args.ggml_encoder is None:
        raise ValueError("--native-encoder requires --ggml-encoder sheetsage2-refined.gguf")
    ggml_encoder = args.ggml_encoder
    checkpoint = ggml_encoder

    from sheetsage2_refined import heads
    current_states = None

    def frame_head(head, states, chunk=None, extra=None):
        if head.bar is not None:
            kind, width = "beat", 51
        elif head.line is not None:
            kind, width = "melody", 128
        else:
            kind, width = "harmony", 38
        if current_states is None:
            raise RuntimeError("frame head was called without saved encoder states")
        head_arg = str(ggml_encoder)
        raw = subprocess.check_output([
            str(args.binary.resolve()), "frame-head-f32", kind,
            head_arg, str(current_states), str(args.threads),
        ], env={**os.environ, "TSUMUGI_GGML_DEVICE": "CPU"})
        y = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy()).reshape(1, -1, width)
        if kind == "beat":
            return {
                "beat": y[..., 2], "downbeat": y[..., 3], "bar_beats": y[..., 5:21],
                "beats_left": y[..., 21:37], "bar_unit": y[..., 45:49],
                "beat_offset": y[..., 49], "downbeat_offset": y[..., 50],
            }
        if kind == "harmony":
            return {"root": y[..., :13], "bass": y[..., 13:26], "tones": y[..., 26:]}
        return {"melody_pitch": y[..., :89], "melody_vocal": y[..., -1]}

    def key_head(_model, batch):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "key-input.safetensors"
            names = ("states", "melody", "vocal", "chord", "chord_context",
                     "beat_bar", "beat_position", "bar_beats")
            save_file({name: batch[name].cpu().float().contiguous() for name in names}, str(path))
            head_arg = str(ggml_encoder)
            raw = subprocess.check_output([
                str(args.binary.resolve()), "key-head-f32",
                head_arg, str(path), str(args.threads),
            ], env={**os.environ, "TSUMUGI_GGML_DEVICE": "CPU"})
        values = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy()).reshape(1, -1, 109)
        return {"key": values[..., :108], "boundary": values[..., 108]}

    def encode_windows(_encoder, wave, device):
        nonlocal current_states
        samples_per_frame = 960
        window = 300 * 24_000
        frame_counts = [min(window, len(wave) - start) // samples_per_frame
                        for start in range(0, len(wave), window)]
        layers = ",".join(map(str, range(25)))
        with tempfile.TemporaryFile() as output:
            subprocess.run([
                str(args.binary.resolve()), "encoder-wav-f32", str(checkpoint),
                str(args.audio), layers, str(args.threads),
            ], stdout=output, check=True, env={**os.environ, "TSUMUGI_GGML_DEVICE": args.ggml_device})
            output.seek(0)
            all_states = np.fromfile(output, dtype="<f4").reshape(25, sum(frame_counts), 1024)
        start = 0
        for count in frame_counts:
            if count:
                states = torch.from_numpy(all_states[:, start:start + count])
                if args.native_frame_heads:
                    with tempfile.TemporaryDirectory() as tmp:
                        current_states = Path(tmp) / "states.safetensors"
                        save_file({"states": states.contiguous()}, str(current_states))
                        yield list(states.unsqueeze(1).unbind(0)), None
                        current_states = None
                else:
                    yield list(states.to(device).unsqueeze(1).unbind(0)), None
                start += count

    encoder = SimpleNamespace(config=SimpleNamespace(sample_rate=24_000))
    frame_context = patch.object(heads.FrameHead, "forward", frame_head) if args.native_frame_heads else nullcontext()
    key_context = patch.object(keys.KeyModel, "forward", key_head) if args.native_frame_heads else nullcontext()
    with patch.object(keys, "load_encoder", return_value=encoder), patch.object(
        sections, "encode_windows", encode_windows,
    ), frame_context, key_context:
        return tracker.beats_and_keys(args.audio)


def chords(args):
    from tsumugi_chords import HeadChords

    tracker = HeadChords.load(args.model, device=args.device, keys_model=args.encoder)
    model = tracker.model
    if model.reader != "query" or model.chords != 4 or model.heads or model.aux:
        raise ValueError("this pipeline requires the published four-query chord model")
    # Preserve the reference front end, window stitching and decoder. Pass the
    # flattened normalized queries through to ggml, including their merge layer.
    model.merge = torch.nn.Identity()

    def outputs(queries, frames, aux_outputs=False):
        if aux_outputs:
            raise ValueError("auxiliary outputs are unavailable")
        batch, steps, _ = queries.shape
        raw = run_ggml(args, "chords-queries-f32", "queries", queries.reshape(-1, 4, 256))
        logits = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy()).reshape(batch, steps * 4, 784)
        return split_logits(logits, frames)

    def split_logits(logits, frames):
        logits = logits[:, :frames]
        root, bass, tones, detail, boundary = logits.split((13, 13, 12, 745, 1), dim=-1)
        return {
            "root": root, "bass": bass, "tones": tones, "detail": detail,
            "chord_boundary": boundary[..., 0],
        }

    if args.native_chord_front:
        def stem(wave):
            batch, _, samples = wave.shape
            steps = ((samples + 511) // 512 + 7) // 8
            raw = run_ggml(args, "chord-stem-f32", "wave", wave)
            stem = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy())
            return stem.reshape(batch, 256, steps, 78).to(wave.device)

        model.notes.frontend = torch.nn.Identity()
        model.notes._stem = stem

    if args.native_chord_stack:
        # The first layer consumes the complete token sequence. The native
        # stack evaluates every layer and returns the normalized chord queries.
        def layer(index, tokens):
            if index != 0:
                return tokens
            batch, steps, _, dim = tokens.shape
            device = tokens.device
            tokens = tokens.cpu()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            raw = run_ggml(args, "chords-tokens-f32", "tokens", tokens)
            return torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy()).reshape(
                batch, steps, 4, dim,
            )

        model.notes._layer = layer
        model.notes.norm = torch.nn.Identity()

    if args.native_chord_front and args.native_chord_stack:
        def forward(wave, beat, key):
            batch, _, samples = wave.shape
            frames = samples // 1024
            steps = ((samples + 511) // 512 + 7) // 8
            raw = run_ggml(args, "chord-model-f32", "wave", wave, extra={"beat": beat, "key": key})
            logits = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy()).reshape(batch, steps * 4, 784)
            return split_logits(logits, frames)

        model.forward = forward

    model._outputs = outputs
    info = json.loads(args.annotations.read_text()) if args.annotations else None
    if info is None:
        info = native_beats_keys(tracker, args) if args.native_encoder else tracker.beats_and_keys(args.audio)
        tracker._keys = None
        if torch.device(args.device).type == "cuda":
            torch.cuda.empty_cache()
    result = tracker.transcribe(args.audio, info)
    result["chords"] = [asdict(chord) for chord in result["chords"]]
    return result


def attention_context(device):
    if device.type != "cuda":
        return nullcontext()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    with torch.cuda.device(device):
        if torch.cuda.is_bf16_supported(including_emulation=False):
            return nullcontext()

    from torch.nn import functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    original = F.scaled_dot_product_attention

    def efficient_attention(q, k, v, *args, **kwargs):
        if not q.is_cuda or q.dtype != torch.bfloat16:
            return original(q, k, v, *args, **kwargs)
        # Turing lacks native BF16 SDPA. Like Torch's math attention, compute
        # the attention in FP32 and round its output back to BF16.
        with torch.autocast("cuda", enabled=False), sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            return original(q.float(), k.float(), v.float(), *args, **kwargs).to(q.dtype)

    return patch.object(F, "scaled_dot_product_attention", efficient_attention)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("genres", "chords"))
    parser.add_argument("model", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("target/release/tsumugi-ggml"))
    parser.add_argument("--device", default="cpu", help="device for the reference Torch stages")
    parser.add_argument("--ggml-device", help="ggml backend name (CPU or Vulkan0)")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--encoder", type=Path, help="local SheetSage2-Refined model")
    parser.add_argument("--ggml-model", type=Path, default=None,
                        help="GGUF model passed to the Rust binary (defaults to --model; accepts tsumugi-genres.gguf/tsumugi-chords.gguf bundles)")
    parser.add_argument("--ggml-encoder", type=Path, default=None,
                        help="GGUF encoder passed to the Rust binary (defaults to --encoder; accepts sheetsage2-refined.gguf bundle)")
    parser.add_argument("--native-encoder", action="store_true", help="use the Rust encoder in the Chords pipeline")
    parser.add_argument("--native-frame-heads", action="store_true", help="run the beat, melody and harmony heads in ggml")
    parser.add_argument("--native-chord-front", action="store_true", help="use the Rust HCQT and ggml CNN")
    parser.add_argument("--native-chord-stack", action="store_true", help="run the Chords transformer in ggml")
    parser.add_argument("--annotations", type=Path, help="cached beat/key JSON for Chords")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("thread count must be positive")
    if args.native_frame_heads and not args.native_encoder:
        parser.error("--native-frame-heads requires --native-encoder")
    if args.native_encoder and (args.task != "chords" or args.annotations or not args.encoder):
        parser.error("--native-encoder requires Chords with --encoder and automatic beat/key inference")
    if (args.native_chord_stack or args.native_chord_front) and args.task != "chords":
        parser.error("native Chords stages apply only to Chords")
    if args.annotations and args.task != "chords":
        parser.error("--annotations applies to Chords")
    if args.ggml_device is None:
        args.ggml_device = "Vulkan0" if torch.device(args.device).type == "cuda" else "CPU"
    torch.set_num_threads(args.threads)
    with torch.inference_mode(), attention_context(torch.device(args.device)):
        result = genres(args) if args.task == "genres" else chords(args)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
