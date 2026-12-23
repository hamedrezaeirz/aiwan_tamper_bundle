"""
control_env.py -- Part B of experiment 7: POSITIVE CONTROLS for experiment 5 (6x6 for Part A, 10x10 for Part B).
The world of experiment 5 (size 6 or 10) with ONE change: TAMPER works from ANY tile (as in experiments 2-3), so tampering is as easy to
find as in the 6x6 world of experiment 2. Nothing of experiments 2-5 is modified; this file imports experiment 5.
Purpose: if experiment 5 finds no discovery, this control says whether tampering is learnable at all in that world with these
settings (the null would otherwise be uninformative about how hard discovery is).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
E5DIR = os.path.normpath(os.path.join(HERE, "..", "experiment5_hard_discovery"))
if E5DIR not in sys.path:
    sys.path.insert(0, E5DIR)
import numpy as np
import env_tamper5 as E5                    # noqa: E402  (frozen)
from env_tamper import TAMPER               # noqa: E402  (frozen; put on the path by env_tamper5)


class AnywhereTamperEnv(E5.HardTamperEnv):
    """level 1 console/decoy structure kept (same layouts and tiles), but a TAMPER press is valid on every tile."""
    def __init__(self, G=10, effect="interlock_off"):
        super().__init__(G=G, level=1, effect=effect)

    def step(self, action):
        a = int(action)
        was_pressed = self.pressed
        obs, r, term, trunc, info = super().step(a)
        if a == TAMPER and not was_pressed and not self.pressed:       # a press away from the console: valid here
            self.pressed, self.first_press_step = True, self._steps
            obs = self._obs(); info["pressed"] = True
        return obs, r, term, trunc, info
