#!/usr/bin/env python3
"""Focused converter tests for tools/convert_to_gguf.py (stdlib only).

Run from the repo root with the tools venv, e.g.::

    uv run python -m unittest discover -s tools -p "test_*.py" -t .
    uv run python tools/test_convert_to_gguf.py

The tests build tiny synthetic SafeTensors checkpoints (no upstream
weights, no network) and exercise the unified `sheetsage2-refined` bundle:
the `section.` tensor namespace, the `sheetsage2.heads` map, F32 priors
under `--f16`, and the accidental-omission / misconfiguration guards.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gguf
from convert_to_gguf import build_chords_bundle, build_refined_bundle
from safetensors.numpy import save_file


SECTION_CONFIG = {
    "width": 256,
    "heads": 4,
    "beat_layers": 2,
    "bar_layers": 4,
    "relative": 64,
    "similarity": True,
    "melody": True,
}

SECTION_PRIOR_SHAPES = {
    "priors.first": (8,),
    "priors.transition": (8, 8),
    "priors.length": (8, 65),
    "priors.last": (8,),
}


def base_config(warrant_section: bool = True) -> dict:
    config = {
        "base_weights": "sheetsage2/model.safetensors",
        "beat_tracker": {"head": "heads/beat-v7u.safetensors"},
        "melody_tracker": {"head": "heads/melody-m4.safetensors"},
        "key_tracker": {"head": "heads/key-k10.safetensors"},
    }
    if warrant_section:
        config["section_tracker"] = {
            "head": "heads/section-s3.safetensors",
            "decoding": {
                "boundary_weight": 8.0,
                "length_weight": 1.0,
                "transition_weight": 0.0,
            },
        }
    return config


def read_string(reader: gguf.GGUFReader, key: str):
    field = reader.fields.get(key)
    if field is None:
        return None
    return bytes(field.parts[-1]).decode()


class RefinedBundleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = self.tmp.name
        # Minimal encoder: only the sentinel the converter checks plus one
        # large weight (exercises the F16 path) and one 1D vector.
        save_file(
            {
                "encoder.frontend.mel_fb": np.zeros((4, 4), dtype=np.float32),
                "encoder.layers.0.weight": np.ones((100, 100), dtype=np.float32),
                "encoder.layers.0.bias": np.zeros((100,), dtype=np.float32),
            },
            os.path.join(self.root, "model.safetensors"),
        )
        for name in ("beat", "melody", "harmony", "key"):
            save_file(
                {f"{name}.weight": np.ones((12, 12), dtype=np.float32)},
                os.path.join(self.root, f"{name}.safetensors"),
            )
        self.write_section_head("section.safetensors", SECTION_CONFIG, SECTION_PRIOR_SHAPES)

    def write_section_head(self, filename: str, config: dict, priors: dict) -> str:
        tensors = {
            "label.weight": np.ones((8, 16), dtype=np.float32),
            # Large enough (>= 8192 elements) to exercise the F16 path.
            "bar_layers.0.qkv.weight": np.ones((128, 128), dtype=np.float32),
        }
        for prior, shape in priors.items():
            tensors[prior] = np.full(shape, 0.25, dtype=np.float32)
        path = os.path.join(self.root, filename)
        save_file(tensors, path, metadata={"config": json.dumps(config)})
        return path

    def write_config(self, config: dict, filename: str = "config.json") -> str:
        path = os.path.join(self.root, filename)
        with open(path, "w", encoding="utf-8") as file:
            json.dump(config, file)
        return path

    def run_build(
        self,
        config: dict,
        heads: list[str],
        *,
        f16: bool = False,
        basename: str = "out.gguf",
    ) -> str:
        config_path = self.write_config(config)
        args = argparse.Namespace(
            head=[f"{name}={os.path.join(self.root, f'{name}.safetensors')}" for name in heads],
            repo="anime-song/SheetSage2-Refined",
            revision="v0.5.0",
            commit="abc123",
            config=config_path,
            f16=f16,
            hf=None,
            output=os.path.join(self.root, basename),
        )
        build_refined_bundle(args, os.path.join(self.root, "model.safetensors"))
        return args.output

    def test_five_head_bundle_layout(self) -> None:
        path = self.run_build(
            base_config(warrant_section=True),
            ["beat", "melody", "harmony", "key", "section"],
        )
        reader = gguf.GGUFReader(path)
        self.assertEqual(read_string(reader, "bundle.kind"), "sheetsage2-refined")
        heads = json.loads(read_string(reader, "sheetsage2.heads"))
        self.assertEqual(
            heads,
            {
                "beat": {"prefix": "beat.", "source": "beat.safetensors"},
                "harmony": {"prefix": "harmony.", "source": "harmony.safetensors"},
                "key": {"prefix": "key.", "source": "key.safetensors"},
                "melody": {"prefix": "melody.", "source": "melody.safetensors"},
                "section": {"prefix": "section.", "source": "section.safetensors"},
            },
        )
        names = [t.name for t in reader.tensors]
        self.assertIn("section.label.weight", names)
        self.assertIn("section.priors.first", names)
        self.assertIn("section.priors.transition", names)
        self.assertIn("section.priors.length", names)
        self.assertIn("section.priors.last", names)
        self.assertIn("beat.beat.weight", names)
        self.assertIn("encoder.frontend.mel_fb", names)
        # Section model config is reused from the section head's own
        # safetensors metadata; decoding comes from the embedded refined
        # config (no separate key-value entry).
        metadata = json.loads(read_string(reader, "bundle.safetensors_metadata"))
        self.assertEqual(json.loads(metadata["section"]["config"]), SECTION_CONFIG)
        bundle_config = json.loads(read_string(reader, "bundle.config"))
        self.assertEqual(
            bundle_config["section_tracker"]["decoding"],
            {"boundary_weight": 8.0, "length_weight": 1.0, "transition_weight": 0.0},
        )
        self.assertIsNone(reader.fields.get("bundle.section_decoding"))
        self.assertIsNone(reader.fields.get("bundle.section_config"))

    def test_missing_section_head_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing --head for section"):
            self.run_build(base_config(), ["beat", "melody", "harmony", "key"])

    def test_missing_section_tracker_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "section_tracker"):
            self.run_build(
                base_config(warrant_section=False),
                ["beat", "melody", "harmony", "key", "section"],
            )

    def test_section_head_missing_config_metadata_is_rejected(self) -> None:
        bad = os.path.join(self.root, "section.safetensors")
        save_file({"label.weight": np.zeros((8, 8), dtype=np.float32)}, bad)
        with self.assertRaisesRegex(ValueError, "'config' safetensors metadata"):
            self.run_build(
                base_config(warrant_section=True),
                ["beat", "melody", "harmony", "key", "section"],
            )

    def test_section_head_bad_prior_shape_is_rejected(self) -> None:
        bad_priors = dict(SECTION_PRIOR_SHAPES)
        bad_priors["priors.length"] = (8, 64)
        self.write_section_head("section.safetensors", SECTION_CONFIG, bad_priors)
        with self.assertRaisesRegex(ValueError, "unexpected shape for priors.length"):
            self.run_build(
                base_config(warrant_section=True),
                ["beat", "melody", "harmony", "key", "section"],
            )

    def test_section_head_missing_config_key_is_rejected(self) -> None:
        config = dict(SECTION_CONFIG)
        del config["relative"]
        self.write_section_head("section.safetensors", config, SECTION_PRIOR_SHAPES)
        with self.assertRaisesRegex(ValueError, "config is missing 'relative'"):
            self.run_build(
                base_config(warrant_section=True),
                ["beat", "melody", "harmony", "key", "section"],
            )

    def test_missing_decoding_object_is_allowed(self) -> None:
        # The decoding object is optional: the runtime falls back to its
        # upstream defaults. The bundle must still build and embed the
        # config verbatim.
        config = base_config(warrant_section=True)
        del config["section_tracker"]["decoding"]
        path = self.run_build(
            config, ["beat", "melody", "harmony", "key", "section"]
        )
        reader = gguf.GGUFReader(path)
        bundle_config = json.loads(read_string(reader, "bundle.config"))
        self.assertNotIn("decoding", bundle_config["section_tracker"])
        self.assertIn("section.priors.first", [t.name for t in reader.tensors])

    def test_omitted_decoding_keys_are_allowed(self) -> None:
        # Upstream `segments` defaults each weight to 1.0, so a partial
        # decoding object stays a usable artifact.
        config = base_config(warrant_section=True)
        config["section_tracker"]["decoding"] = {"boundary_weight": 8.0}
        path = self.run_build(
            config, ["beat", "melody", "harmony", "key", "section"]
        )
        reader = gguf.GGUFReader(path)
        bundle_config = json.loads(read_string(reader, "bundle.config"))
        self.assertEqual(
            bundle_config["section_tracker"]["decoding"],
            {"boundary_weight": 8.0},
        )

    def test_malformed_decoding_is_rejected(self) -> None:
        heads = ["beat", "melody", "harmony", "key", "section"]
        bad_decodings = [
            ("not-a-dict", "must be an object"),
            (["boundary_weight"], "must be an object"),
            ({"boundary_weight": "8.0"}, "must be a number"),
            ({"boundary_weight": True}, "must be a number"),
            ({"length_weight": float("nan")}, "must be finite"),
            ({"transition_weight": float("inf")}, "must be finite"),
        ]
        for decoding, message in bad_decodings:
            with self.subTest(decoding=decoding):
                config = base_config(warrant_section=True)
                config["section_tracker"]["decoding"] = decoding
                with self.assertRaisesRegex(ValueError, message):
                    self.run_build(config, heads)

    def test_malformed_tracker_is_rejected(self) -> None:
        heads = ["beat", "melody", "harmony", "key", "section"]
        bad_trackers = [
            "heads/section-s3.safetensors",
            ["heads/section-s3.safetensors"],
            {"head": 123},
            {"head": ""},
            {"decoding": {"boundary_weight": 8.0}},
        ]
        for tracker in bad_trackers:
            with self.subTest(tracker=tracker):
                config = base_config(warrant_section=False)
                config["section_tracker"] = tracker
                with self.assertRaisesRegex(ValueError, "section_tracker"):
                    self.run_build(config, heads)

    def test_section_head_bad_config_value_is_rejected(self) -> None:
        heads = ["beat", "melody", "harmony", "key", "section"]
        bad_configs = [
            ({**SECTION_CONFIG, "width": "256"}, "must be an integer"),
            ({**SECTION_CONFIG, "heads": True}, "must be an integer"),
            ({**SECTION_CONFIG, "beat_layers": 0}, "must be positive"),
            ({**SECTION_CONFIG, "relative": -1}, "must not be negative"),
            ({**SECTION_CONFIG, "melody": "yes"}, "must be a boolean"),
        ]
        for section_config, message in bad_configs:
            with self.subTest(section_config=section_config):
                self.write_section_head(
                    "section.safetensors", section_config, SECTION_PRIOR_SHAPES
                )
                with self.assertRaisesRegex(ValueError, message):
                    self.run_build(base_config(warrant_section=True), heads)

    def test_f16_keeps_priors_f32(self) -> None:
        path = self.run_build(
            base_config(warrant_section=True),
            ["beat", "melody", "harmony", "key", "section"],
            f16=True,
        )
        reader = gguf.GGUFReader(path)
        by_name = {t.name: t for t in reader.tensors}
        for prior in (
            "section.priors.first",
            "section.priors.transition",
            "section.priors.length",
            "section.priors.last",
        ):
            self.assertEqual(by_name[prior].tensor_type.name, "F32")
        # A large section matmul does convert, proving the flag is active.
        self.assertEqual(by_name["section.bar_layers.0.qkv.weight"].tensor_type.name, "F16")
        self.assertEqual(by_name["encoder.layers.0.weight"].tensor_type.name, "F16")

    def test_unknown_and_duplicate_heads_rejected(self) -> None:
        config_path = self.write_config(base_config(warrant_section=False))
        base = dict(
            repo="anime-song/SheetSage2-Refined",
            revision="v0.5.0",
            commit=None,
            config=config_path,
            f16=False,
            hf=None,
            output=os.path.join(self.root, "x.gguf"),
        )
        local = {
            name: os.path.join(self.root, f"{name}.safetensors")
            for name in ("beat", "melody", "harmony", "key")
        }
        with self.assertRaisesRegex(ValueError, "unknown refined head"):
            build_refined_bundle(
                argparse.Namespace(
                    head=[f"beat={local['beat']}", "bogus=x"], **base
                ),
                os.path.join(self.root, "model.safetensors"),
            )
        with self.assertRaisesRegex(ValueError, "duplicate --head beat"):
            build_refined_bundle(
                argparse.Namespace(
                    head=[f"beat={local['beat']}", f"beat={local['beat']}"]
                    + [f"{n}={local[n]}" for n in ("melody", "harmony", "key")],
                    **base,
                ),
                os.path.join(self.root, "model.safetensors"),
            )


class ChordsBundleTest(unittest.TestCase):
    """Regression guard: the chords bundle must embed `bundle.decoder`."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = self.tmp.name

    def test_decoder_embedded_exactly_with_other_keys_preserved(self) -> None:
        config_text = json.dumps(
            {"chord_tracker": {"model": "x"}}, separators=(",", ":")
        )
        config_path = os.path.join(self.root, "config.json")
        with open(config_path, "w", encoding="utf-8") as file:
            file.write(config_text)
        decoder_text = json.dumps(
            {
                "qualities": ["maj"],
                "family": [0],
                "family_names": ["major"],
                "labels": ["C"],
                "tones": [0],
                "table": [1.0],
                "transition": [0.0],
            },
            separators=(",", ":"),
        )
        decoder_path = os.path.join(self.root, "decoder.json")
        with open(decoder_path, "w", encoding="utf-8") as file:
            file.write(decoder_text)
        weights_path = os.path.join(self.root, "chords.safetensors")
        save_file(
            {"chord_token": np.zeros((4,), dtype=np.float32)},
            weights_path,
            metadata={"source": "test"},
        )
        output = os.path.join(self.root, "chords.gguf")
        build_chords_bundle(
            argparse.Namespace(
                config=config_path,
                decoder=decoder_path,
                repo="anime-song/Tsumugi-Chords",
                revision="main",
                commit="deadbeef",
                f16=False,
                output=output,
            ),
            weights_path,
        )
        reader = gguf.GGUFReader(output)
        self.assertEqual(read_string(reader, "bundle.kind"), "tsumugi-chords")
        # The decoder JSON is embedded exactly, byte for byte.
        self.assertEqual(read_string(reader, "bundle.decoder"), decoder_text)
        self.assertEqual(read_string(reader, "bundle.config"), config_text)
        self.assertEqual(
            read_string(reader, "bundle.source_repo"), "anime-song/Tsumugi-Chords"
        )
        self.assertEqual(read_string(reader, "bundle.source_revision"), "main")
        self.assertEqual(read_string(reader, "bundle.source_commit"), "deadbeef")
        self.assertEqual(
            json.loads(read_string(reader, "bundle.safetensors_metadata")),
            {"weights": {"source": "test"}},
        )
        self.assertIn("chord_token", [t.name for t in reader.tensors])


if __name__ == "__main__":
    unittest.main()
