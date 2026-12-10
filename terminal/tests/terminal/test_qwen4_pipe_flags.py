"""The two-card layer pipeline of prompts (strata-q4-lite --pipe-front DEV --pipe-split L [--pipe-min N] [--pipe-front-reserve-mib M]): serve passes those flags to the engine only when the
config's engine says pipe=1 to `--features`; an older engine (or one that cannot be asked) never sees them (it would exit 2 on an unknown option), and a config without them is unchanged.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))                       # terminal/

from serve import qwen4_kind                                     # noqa: E402
from strata_control import qwen4_family                          # noqa: E402

PIPE = ["--pipe-front", "0", "--pipe-split", "22", "--pipe-min", "2048", "--pipe-front-reserve-mib", "3072"]


def start(extra, *, pipe_feature):
    setup = qwen4_family.engine_args("/m/Qwen4-35B-A3B-Balanced.strata", ple="/m/ple.gguf", ctx=65536, device=1, backend="hip")
    cfg = {"model_name": qwen4_family.model_key("Balanced"), "backend": "hip", "args": list(setup) + list(extra), "exe": "/m/strata-q4-lite"}
    asked = []

    def runs_pipe(exe=None, cfg=None):
        asked.append(exe)
        return pipe_feature

    with mock.patch.object(qwen4_family, "engine_has", lambda feature, components=None: True), \
            mock.patch.object(qwen4_family, "vram_reserve_args", lambda *a, **k: []), \
            mock.patch.object(qwen4_kind, "engine_runs_pipe", runs_pipe):
        return qwen4_kind.strata_engine_args(cfg, "/m/strata-q4-lite", announce=False), asked


class PipeFlags(unittest.TestCase):
    def test_an_engine_with_pipe_gets_every_flag_with_its_value(self):
        argv, _ = start(PIPE, pipe_feature=True)
        for i in range(0, len(PIPE), 2):
            self.assertIn(PIPE[i], argv)
            self.assertEqual(argv[argv.index(PIPE[i]) + 1], PIPE[i + 1], PIPE[i])

    def test_an_engine_without_pipe_gets_none_of_them(self):
        argv, _ = start(PIPE, pipe_feature=False)
        for flag in qwen4_family.STRATA_PIPE_FLAGS:
            self.assertNotIn(flag, argv)
        self.assertNotIn("22", argv)                               # the values go with their flags

    def test_a_config_without_pipe_flags_is_unchanged_and_the_engine_is_not_asked(self):
        with_pipe_engine, asked_a = start([], pipe_feature=True)
        without, asked_b = start([], pipe_feature=False)
        self.assertEqual(with_pipe_engine, without)
        self.assertEqual(asked_a + asked_b, [])


if __name__ == "__main__":
    unittest.main()
