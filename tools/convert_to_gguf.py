#!/usr/bin/env python3
"""Convert a Tsumugi / SheetSage2-Refined SafeTensors checkpoint to a
self-contained upstream GGUF bundle (config, plus the Chords decoder or the
Refined heads, embedded alongside the weights).

Run it with uv so the dependencies come from pyproject.toml:

    uv run tools/convert_to_gguf.py --bundle tsumugi-genres \\
        --config /path/to/genres/config.json \\
        --repo anime-song/Tsumugi-Genres --revision main \\
        genres.safetensors outputs/gguf/tsumugi-genres.gguf
    uv run tools/convert_to_gguf.py --bundle tsumugi-chords \\
        --config /path/to/chords/config.json --decoder /path/to/decoder.json \\
        --repo anime-song/Tsumugi-Chords --revision main \\
        chord-model.safetensors outputs/gguf/tsumugi-chords.gguf
    uv run tools/convert_to_gguf.py --bundle sheetsage2-refined \\
        --config /path/to/refined/config.json \\
        --head beat=/path/to/beat-v7u.safetensors \\
        --head melody=/path/to/melody-m4.safetensors \\
        --head harmony=/path/to/chord-detail-c3.safetensors \\
        --head key=/path/to/key-k10.safetensors \\
        --head section=/path/to/section-s3.safetensors \\
        --repo anime-song/SheetSage2-Refined --revision v0.5.0 \\
        sheetsage2/model.safetensors outputs/gguf/sheetsage2-refined.gguf

With --hf the input (and any --head value that is not an existing local
file) is resolved through the Hugging Face cache instead of the local
filesystem, so no manual download step is needed:

    uv run tools/convert_to_gguf.py --bundle sheetsage2-refined \\
        --config /path/to/refined/config.json \\
        --hf anime-song/SheetSage2-Refined --revision v0.5.0 \\
        --head beat=heads/beat-v7u.safetensors \\
        --head melody=heads/melody-m4.safetensors \\
        --head harmony=heads/chord-detail-c3.safetensors \\
        --head key=heads/key-k10.safetensors \\
        --head section=heads/section-s3.safetensors \\
        --repo anime-song/SheetSage2-Refined \\
        sheetsage2/model.safetensors outputs/gguf/sheetsage2-refined.gguf

The refined bundle stores the encoder tensors unprefixed and the inference
heads under the `beat.`, `melody.`, `harmony.`, `key.` and `section.`
prefixes. The mapping is recorded in `sheetsage2.heads` so the Rust
runtime can resolve the `heads/*.safetensors` paths in the embedded config
to the prefixed tensor namespaces. The section head's tensors live under
`section.` (including the training priors as F32 `section.priors.*`
tensors); the section model config is reused from the section head's own
`safetensors` metadata (`bundle.safetensors_metadata` nested
`section.config` holding the upstream JSON string) and the section decoding
weights are read from the embedded refined config's
`section_tracker.decoding` (no separate key-value entry). Bundle metadata
uses the neutral `bundle.*` keys (`bundle.kind`, `bundle.format_version`,
`bundle.source_repo`/`bundle.source_revision`/`bundle.source_commit`,
`bundle.config`, `bundle.decoder`); only the SheetSage2-specific head map
lives under `sheetsage2.*`. The refined bundle reports
`general.architecture=sheetsage2` (the base architecture) with
`general.name=SheetSage2-Refined` (this fine-tune).

Refined bundles require all five heads and a section_tracker.head in the config.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from safetensors import safe_open

import gguf


FORMAT_VERSION = 1

# Bundle metadata keys embedded in every self-contained GGUF. The schema
# is neutral (`bundle.*`); only SheetSage2-specific data lives under
# `sheetsage2.*`.
KEY_BUNDLE = "bundle.kind"
KEY_FORMAT = "bundle.format_version"
KEY_REPO = "bundle.source_repo"
KEY_REVISION = "bundle.source_revision"
KEY_COMMIT = "bundle.source_commit"
KEY_CONFIG = "bundle.config"
KEY_DECODER = "bundle.decoder"
KEY_HEADS = "sheetsage2.heads"
KEY_METADATA = "bundle.safetensors_metadata"

BUNDLES = ("tsumugi-genres", "tsumugi-chords", "sheetsage2-refined")
REFINED_HEADS = ("beat", "melody", "harmony", "key", "section")

# Section model config keys required in the section head's own safetensors
# `config` metadata (upstream `SectionModel` hyperparameters), matching the
# retired standalone section converter so misconfigured heads fail here.
SECTION_CONFIG_KEYS = ("width", "heads", "beat_layers", "bar_layers", "relative")

# Training priors carried as F32 `section.priors.*` tensors with fixed
# shapes (upstream `Priors` counted on the training songs).
SECTION_PRIOR_SHAPES = {
    "priors.first": (8,),
    "priors.transition": (8, 8),
    "priors.length": (8, 65),
    "priors.last": (8,),
}

# Decoding weights the runtime reads from the embedded refined config's
# `section_tracker.decoding` (upstream `segments` weights).
SECTION_DECODING_KEYS = ("boundary_weight", "length_weight", "transition_weight")


def keep_f32(name: str) -> bool:
    """Tensors that must stay F32.

    The Rust graph builders are dtype-aware (manual byte shuffles use the
    stored element size and uploads preserve dtype), so the only exception
    is `notes.stem.freq_embed`: it is added to an F32 convolution output
    and mixed-precision `ggml_add` is not supported on Metal. It is 80 KB,
    so keeping it F32 costs nothing. The section training priors
    (`section.priors.*`) are probability tables consumed as F32 on the
    host, so they are never converted either.
    """
    return (
        name == "notes.stem.freq_embed"
        or name.startswith("priors.")
        or ".priors." in name
    )


def read_tensors(path: str) -> tuple[list[tuple[str, np.ndarray]], dict | None, set[str]]:
    with safe_open(path, framework="np") as weights:
        metadata = weights.metadata()
        names = sorted(weights.keys())
        tensors = [(name, np.ascontiguousarray(weights.get_tensor(name))) for name in names]
        return tensors, metadata, set(names)


def check_tensor(name: str, tensor: np.ndarray) -> None:
    if (
        tensor.dtype != np.float32
        or not 1 <= tensor.ndim <= 4
        or any(d == 0 for d in tensor.shape)
    ):
        raise ValueError(f"unsupported tensor {name}")


def maybe_f16(name: str, tensor: np.ndarray, f16_weights: bool) -> np.ndarray:
    # Large non-1D tensors go to F16 when they fit: the Rust builders upload
    # them with their stored dtype. 1D vectors (biases, norms) stay F32, as
    # do tiny tables where F16 buys nothing. The range check keeps values
    # exactly representable away from FP16 overflow (max 65504). Priors
    # stay F32 via keep_f32 (see above).
    if (
        f16_weights
        and tensor.ndim >= 2
        and not keep_f32(name)
        and int(np.prod(tensor.shape)) >= 8192
        and tensor.dtype == np.float32
        and bool(np.isfinite(tensor).all())
        and float(np.abs(tensor).max(initial=0.0)) <= 60000.0
    ):
        return tensor.astype(np.float16)
    return tensor


def resolve_commit(repo: str, revision: str | None) -> str | None:
    try:
        return HfApi().model_info(repo, revision=revision).sha
    except Exception:
        return None


def write_bundle(
    output_path: str,
    arch: str,
    name: str | None,
    kv: list[tuple[str, str | int]],
    tensors: list[tuple[str, np.ndarray]],
    f16_weights: bool,
) -> None:
    seen: set[str] = set()
    for tensor_name, _ in tensors:
        if tensor_name in seen:
            raise ValueError(f"duplicate tensor name {tensor_name}")
        seen.add(tensor_name)
    fd = os.open(output_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    os.close(fd)
    try:
        writer = gguf.GGUFWriter(output_path, arch)
        if name is not None:
            writer.add_name(name)
        for key, value in kv:
            if isinstance(value, int):
                writer.add_uint32(key, value)
            else:
                writer.add_string(key, value)
        for tensor_name, tensor in tensors:
            check_tensor(tensor_name, tensor)
            writer.add_tensor(tensor_name, maybe_f16(tensor_name, tensor, f16_weights))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
    except BaseException:
        try:
            os.unlink(output_path)
        except OSError:
            pass
        raise


def load_config_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as file:
        text = file.read()
    # Validate that the embedded config is JSON; the exact text is stored.
    json.loads(text)
    return text


def parse_head_arg(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise ValueError(f"expected --head NAME=PATH, got {value!r}")
    name, path = value.split("=", 1)
    if name not in REFINED_HEADS:
        raise ValueError(f"unknown refined head {name!r} (want one of {REFINED_HEADS})")
    return name, path


def resolve_head_source(path: str, hf_repo: str | None, revision: str | None) -> str:
    """Resolve a `--head NAME=PATH` value to a local file.

    Existing local files are used as-is. Otherwise, when `--hf` was given,
    the value is treated as a repo path and resolved through the Hugging
    Face cache (mirroring how the main input is resolved).
    """
    if os.path.exists(path):
        return path
    if hf_repo is not None:
        try:
            return hf_hub_download(hf_repo, path, revision=revision)
        except Exception as error:
            raise ValueError(
                f"head file {path!r} not found locally and --hf resolution failed: {error}"
            ) from error
    raise ValueError(
        f"head file {path!r} not found (pass --hf to resolve repo paths)"
    )


def check_section_head(config: dict) -> None:
    tracker = config.get("section_tracker")
    if not isinstance(tracker, dict):
        raise ValueError("refined config requires a section_tracker object")
    head = tracker.get("head")
    if not isinstance(head, str) or head == "":
        raise ValueError(
            "refined config section_tracker.head must be a non-empty string, "
            f"got {head!r}"
        )


def check_section_decoding(config: dict) -> None:
    """Validate the decoding weights the runtime reads from the bundle config.

    The `decoding` object itself is optional (the runtime falls back to its
    upstream defaults), as is each known weight (upstream `segments`
    defaults to 1.0 per weight). Present values must be real finite
    numbers: strings, booleans and non-finite values would not survive the
    Rust `f64` parse, so they are rejected here to keep every artifact
    directly usable.
    """
    tracker = config.get("section_tracker")
    decoding = tracker.get("decoding") if isinstance(tracker, dict) else None
    if decoding is None:
        return
    if not isinstance(decoding, dict):
        raise ValueError(
            "refined config section_tracker.decoding must be an object with "
            + ", ".join(SECTION_DECODING_KEYS)
        )
    for key in SECTION_DECODING_KEYS:
        if key not in decoding:
            continue
        value = decoding[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"refined config section_tracker.decoding[{key!r}] "
                f"must be a number, got {value!r}"
            )
        if not math.isfinite(value):
            raise ValueError(
                f"refined config section_tracker.decoding[{key!r}] "
                f"must be finite, got {value!r}"
            )


def read_section_head(path: str) -> tuple[list[tuple[str, np.ndarray]], dict | None]:
    """Read and validate the section head (section-s3) checkpoint."""
    tensors, metadata, names = read_tensors(path)
    config_text = (metadata or {}).get("config")
    if config_text is None:
        raise ValueError(
            f"section head {path!r} is missing the 'config' safetensors metadata"
        )
    try:
        section_config = json.loads(config_text)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"section head {path!r} has invalid 'config' safetensors metadata: {error}"
        ) from None
    if not isinstance(section_config, dict):
        raise ValueError(
            f"section head {path!r} has invalid 'config' safetensors metadata"
        )
    for key in SECTION_CONFIG_KEYS:
        if key not in section_config:
            raise ValueError(f"section head {path!r} config is missing {key!r}")
        value = section_config[key]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(
                f"section head {path!r} config[{key!r}] "
                f"must be an integer, got {value!r}"
            )
    for key in ("width", "heads", "beat_layers", "bar_layers"):
        if section_config[key] < 1:
            raise ValueError(
                f"section head {path!r} config[{key!r}] "
                f"must be positive, got {section_config[key]!r}"
            )
    if section_config["relative"] < 0:
        raise ValueError(
            f"section head {path!r} config['relative'] "
            f"must not be negative, got {section_config['relative']!r}"
        )
    for key in ("melody", "similarity"):
        if key in section_config and not isinstance(section_config[key], bool):
            raise ValueError(
                f"section head {path!r} config[{key!r}] "
                f"must be a boolean, got {section_config[key]!r}"
            )
    by_name = dict(tensors)
    for prior, shape in SECTION_PRIOR_SHAPES.items():
        if prior not in by_name:
            raise ValueError(f"section head {path!r} is missing {prior}")
        if tuple(by_name[prior].shape) != shape:
            raise ValueError(
                f"unexpected shape for {prior} in {path!r}: "
                f"{tuple(by_name[prior].shape)} (want {shape})"
            )
    return tensors, metadata


def build_genres_bundle(args: argparse.Namespace, input_path: str) -> None:
    config_text = load_config_text(args.config)
    config = json.loads(config_text)
    if not isinstance(config.get("genres"), list) or not config.get("weights"):
        raise ValueError("genres config must define weights and genres")
    tensors, metadata, names = read_tensors(input_path)
    if "member0.queries" not in names:
        raise ValueError("genres bundle input must be the Tsumugi-Genres weights")
    kv: list[tuple[str, str | int]] = [
        (KEY_BUNDLE, "tsumugi-genres"),
        (KEY_FORMAT, FORMAT_VERSION),
        (KEY_REPO, args.repo),
        (KEY_REVISION, args.revision or "main"),
        (KEY_CONFIG, config_text),
    ]
    if args.commit:
        kv.append((KEY_COMMIT, args.commit))
    if metadata:
        kv.append((KEY_METADATA, json.dumps({"weights": metadata}, sort_keys=True)))
    write_bundle(args.output, "tsumugi-genres", "Tsumugi-Genres", kv, tensors, args.f16)


def build_chords_bundle(args: argparse.Namespace, input_path: str) -> None:
    config_text = load_config_text(args.config)
    config = json.loads(config_text)
    if "chord_tracker" not in config:
        raise ValueError("chords config must define chord_tracker")
    with open(args.decoder, "r", encoding="utf-8") as file:
        decoder_text = file.read()
    decoder = json.loads(decoder_text)
    for key in ("qualities", "family", "family_names", "labels", "tones", "table", "transition"):
        if key not in decoder:
            raise ValueError(f"chords decoder is missing {key!r}")
    tensors, metadata, names = read_tensors(input_path)
    if "chord_token" not in names:
        raise ValueError("chords bundle input must be the Tsumugi-Chords weights")
    kv: list[tuple[str, str | int]] = [
        (KEY_BUNDLE, "tsumugi-chords"),
        (KEY_FORMAT, FORMAT_VERSION),
        (KEY_REPO, args.repo),
        (KEY_REVISION, args.revision or "main"),
        (KEY_CONFIG, config_text),
        (KEY_DECODER, decoder_text),
    ]
    if args.commit:
        kv.append((KEY_COMMIT, args.commit))
    if metadata:
        kv.append((KEY_METADATA, json.dumps({"weights": metadata}, sort_keys=True)))
    write_bundle(args.output, "tsumugi-chords", "Tsumugi-Chords", kv, tensors, args.f16)


def build_refined_bundle(args: argparse.Namespace, input_path: str) -> None:
    config_text = load_config_text(args.config)
    config = json.loads(config_text)
    for key in ("base_weights", "beat_tracker", "melody_tracker", "key_tracker"):
        if key not in config:
            raise ValueError(f"refined config is missing {key!r}")
    heads: dict[str, str] = {}
    for value in args.head or []:
        name, path = parse_head_arg(value)
        if name in heads:
            raise ValueError(f"duplicate --head {name}")
        heads[name] = path
    check_section_head(config)
    check_section_decoding(config)
    missing = [name for name in REFINED_HEADS if name not in heads]
    if missing:
        raise ValueError(f"refined bundle is missing --head for {', '.join(missing)}")
    encoder_tensors, encoder_metadata, encoder_names = read_tensors(input_path)
    if "encoder.frontend.mel_fb" not in encoder_names:
        raise ValueError("refined bundle input must be the SheetSage2-Refined encoder weights")
    combined: list[tuple[str, np.ndarray]] = list(encoder_tensors)
    provenance: dict[str, dict | None] = {"encoder": encoder_metadata}
    head_map: dict[str, dict[str, str]] = {}
    hf_repo = getattr(args, "hf", None)
    for name in REFINED_HEADS:
        source = resolve_head_source(heads[name], hf_repo, args.revision)
        if name == "section":
            tensors, metadata = read_section_head(source)
        else:
            tensors, metadata, _ = read_tensors(source)
        provenance[name] = metadata
        head_map[name] = {"prefix": f"{name}.", "source": os.path.basename(heads[name])}
        for tensor_name, tensor in tensors:
            combined.append((f"{name}.{tensor_name}", tensor))
    kv: list[tuple[str, str | int]] = [
        (KEY_BUNDLE, "sheetsage2-refined"),
        (KEY_FORMAT, FORMAT_VERSION),
        (KEY_REPO, args.repo),
        (KEY_REVISION, args.revision or "v0.5.0"),
        (KEY_CONFIG, config_text),
        (KEY_HEADS, json.dumps(head_map, sort_keys=True)),
    ]
    if args.commit:
        kv.append((KEY_COMMIT, args.commit))
    if any(value is not None for value in provenance.values()):
        kv.append((
            KEY_METADATA,
            json.dumps(provenance, sort_keys=True, separators=(",", ":")),
        ))
    write_bundle(args.output, "sheetsage2", "SheetSage2-Refined", kv, combined, args.f16)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="input .safetensors checkpoint (filename in the repo when --hf is given)")
    parser.add_argument("output", help="output .gguf path (must not exist)")
    parser.add_argument(
        "--hf",
        metavar="REPO_ID",
        default=None,
        help="resolve the input from this Hugging Face repo via the local HF cache",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="repo revision for --hf (e.g. v0.5.0); also recorded as the bundle source revision",
    )
    parser.add_argument(
        "--f16",
        action="store_true",
        help="store large matmul/convolution weights as F16",
    )
    parser.add_argument(
        "--bundle",
        choices=BUNDLES,
        required=True,
        help="bundle to build (config+weights, plus decoder/heads)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="JSON config file embedded in the bundle (required with --bundle)",
    )
    parser.add_argument(
        "--decoder",
        default=None,
        help="chords decoder.json embedded in a tsumugi-chords bundle",
    )
    parser.add_argument(
        "--head",
        action="append",
        default=None,
        help="sheetsage2-refined head as NAME=PATH (repeat for beat, melody, harmony, key and "
        "section; with --hf a repo path is also accepted)",
    )
    parser.add_argument(
        "--repo",
        default=None,
        help="upstream source repo recorded in the bundle (e.g. anime-song/Tsumugi-Genres)",
    )
    parser.add_argument(
        "--commit",
        default=None,
        help="upstream source commit recorded in the bundle (auto-resolved with --hf when omitted)",
    )
    args = parser.parse_args()
    source = args.input
    if args.hf is not None:
        source = hf_hub_download(args.hf, args.input, revision=args.revision)
    try:
        if not args.config:
            parser.error("--bundle requires --config")
        if not args.repo:
            parser.error("--bundle requires --repo")
        if not args.commit and args.hf is not None:
            args.commit = resolve_commit(args.hf, args.revision)
        if args.bundle == "tsumugi-genres":
            if args.decoder or args.head:
                parser.error("a genres bundle takes no --decoder/--head")
            build_genres_bundle(args, source)
        elif args.bundle == "tsumugi-chords":
            if not args.decoder:
                parser.error("a chords bundle requires --decoder")
            if args.head:
                parser.error("a chords bundle takes no --head")
            build_chords_bundle(args, source)
        else:
            if args.decoder:
                parser.error("a refined bundle takes no --decoder")
            build_refined_bundle(args, source)
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
