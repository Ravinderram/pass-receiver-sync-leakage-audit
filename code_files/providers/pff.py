"""PFF FC World Cup 2022 adapter - implemented, NOT RUN (data not present here).

Set the data directory before running step29:

    export PFF_WC2022_DIR=/path/to/pff_wc2022      # or config.PFF_DATA_DIR

Expected layout (the public PFF FC release as distributed on Hugging Face; field
names follow the PFF schema that kloppy's PFF deserializer reads):

    <PFF_WC2022_DIR>/
        metadata/<game_id>.json      one object per game: id, fps, homeTeam,
                                     awayTeam, stadium.pitches[0].{length,width}
        rosters/<game_id>.json       list of {team:{id}, player:{id,nickname},
                                     shirtNumber, positionGroupType}
        tracking/<game_id>.jsonl     one JSON object per frame:
                                     frameNum, period, periodElapsedTime,
                                     ballsSmoothed:{x,y,z},
                                     homePlayersSmoothed / awayPlayersSmoothed:
                                       [{jerseyNum, x, y}, ...],
                                     game_event:{game_event_type, home_ball, ...}
        events/<game_id>.json        possession / on-the-ball events with a pass
                                     type, the passer and the receiver
                                     (PFF's event feed; used only to obtain the
                                     passer, the receiver and the event frame)

Coordinates are metres with the origin at the centre spot, matching this project.
Anchor: the frame PFF's own event feed gives for the pass. Because PFF's events
are frame-tagged against its own tracking rather than aligned post hoc, the
anchor is NOT the output of a Needleman-Wunsch-style synchroniser, which is
exactly why running the same probes here would be informative.

Nothing in this file fabricates data. Every method raises DatasetUnavailable
when the files are absent, and step29 records "not run" in that case.
"""

import json
import os

import numpy as np

import config as C
import probes as PR
from .base import DatasetUnavailable, ProviderAdapter

PASS_TYPES = {"PA", "PASS", "pass"}          # PFF possession-event pass codes


class PffAdapter(ProviderAdapter):
    name = "pff"

    def __init__(self, root=None, framerate=None):
        self.root = root or C.PFF_DATA_DIR
        self.framerate = framerate or 29.97   # PFF WC2022 ships at ~30 fps

    # ------------------------------------------------------------- interface
    def describe(self):
        return ("PFF FC World Cup 2022: 64 matches, ~30 Hz tracking with an "
                "event feed frame-tagged against that tracking. A second "
                "provider whose anchor is produced differently from the "
                "alignment pipeline used on the IDSSE data.")

    def expected_input(self):
        return [f"{self.root or '<PFF_WC2022_DIR>'}/metadata/<game_id>.json",
                f"{self.root or '<PFF_WC2022_DIR>'}/rosters/<game_id>.json",
                f"{self.root or '<PFF_WC2022_DIR>'}/tracking/<game_id>.jsonl",
                f"{self.root or '<PFF_WC2022_DIR>'}/events/<game_id>.json"]

    def available(self):
        if not self.root or not os.path.isdir(self.root):
            return False
        return all(os.path.isdir(os.path.join(self.root, d))
                   for d in ("metadata", "tracking", "events"))

    def matches(self):
        self._require()
        return sorted(os.path.splitext(f)[0]
                      for f in os.listdir(os.path.join(self.root, "tracking"))
                      if f.endswith(".jsonl"))

    def snapshot(self, match_id, lead_s):
        self._require()
        frames, index = self._tracking(match_id)
        passes = self._passes(match_id)
        back = int(round(lead_s * self.framerate))

        P_, V, M, Mp, B, Bv, Y = [], [], [], [], [], [], []
        for ev in passes:
            f = index.get(int(ev["frame"]) - back)
            f_prev = index.get(int(ev["frame"]) - back - 1)
            if f is None or f_prev is None:
                continue
            now, prev = frames[f], frames[f_prev]
            side = ev["team"]
            mates = {j: xy for j, xy in now[side].items() if j != ev["passer"]}
            if ev["receiver"] not in mates or len(mates) < C.MIN_TEAMMATES:
                continue
            if ev["passer"] not in now[side] or now["ball"] is None:
                continue
            keys = sorted(mates)[:C.N_TEAMMATES]
            if ev["receiver"] not in keys:
                continue
            sign = ev.get("attack_sign", 1.0)
            vel = lambda a, b: (np.asarray(a) - np.asarray(b)) * self.framerate

            mates_xy = np.full((C.N_TEAMMATES, 2), np.nan)
            present = np.zeros(C.N_TEAMMATES, bool)
            for k, j in enumerate(keys):
                mates_xy[k] = np.asarray(mates[j]) * sign
                present[k] = True
            P_.append(np.asarray(now[side][ev["passer"]]) * sign)
            V.append(vel(now[side][ev["passer"]], prev[side][ev["passer"]]) * sign)
            M.append(mates_xy)
            Mp.append(present)
            B.append(np.asarray(now["ball"]) * sign)
            Bv.append(vel(now["ball"], prev["ball"]) * sign)
            Y.append(keys.index(ev["receiver"]))

        if not Y:
            raise DatasetUnavailable(f"no usable passes parsed for {match_id}")
        return PR.Snapshot(passer_xy=np.array(P_), passer_v=np.array(V),
                           mates_xy=np.array(M), mates_present=np.array(Mp),
                           ball_xy=np.array(B), ball_v=np.array(Bv),
                           y=np.array(Y))

    # -------------------------------------------------------------- internals
    def _require(self):
        if not self.available():
            raise DatasetUnavailable(
                "PFF FC World Cup 2022 data not found. Set PFF_WC2022_DIR (or "
                "config.PFF_DATA_DIR) to a directory with metadata/, rosters/, "
                "tracking/ and events/ as described in providers/pff.py.")

    def _tracking(self, match_id):
        """Frames as {'home': {jersey: (x, y)}, 'away': ..., 'ball': (x, y)}."""
        path = os.path.join(self.root, "tracking", f"{match_id}.jsonl")
        frames, index = [], {}
        with open(path) as fh:
            for line in fh:
                fr = json.loads(line)
                ball = fr.get("ballsSmoothed") or {}
                bx, by = ball.get("x"), ball.get("y")
                out = {"ball": None if bx is None else (float(bx), float(by)),
                       "home": {}, "away": {}}
                for key, side in (("homePlayersSmoothed", "home"),
                                  ("awayPlayersSmoothed", "away")):
                    for p in fr.get(key) or []:
                        if p.get("x") is None or p.get("jerseyNum") is None:
                            continue
                        out[side][int(p["jerseyNum"])] = (float(p["x"]), float(p["y"]))
                index[int(fr["frameNum"])] = len(frames)
                frames.append(out)
        return frames, index

    def _passes(self, match_id):
        """Passes as {frame, team, passer, receiver, attack_sign}.

        PFF's event schema has changed between releases, so this reads the
        fields defensively and skips anything it cannot resolve rather than
        guessing.
        """
        path = os.path.join(self.root, "events", f"{match_id}.json")
        with open(path) as fh:
            raw = json.load(fh)
        events = raw if isinstance(raw, list) else raw.get("events", [])
        out = []
        for ev in events:
            kind = str(ev.get("gameEventType") or ev.get("event_type") or "")
            if kind not in PASS_TYPES:
                continue
            frame = ev.get("frameNum") or ev.get("startFrame")
            passer = ev.get("passerJerseyNum") or ev.get("playerJerseyNum")
            receiver = ev.get("receiverJerseyNum") or ev.get("targetJerseyNum")
            team = ev.get("team") or ev.get("teamSide")
            if None in (frame, passer, receiver, team):
                continue
            if str(ev.get("passOutcome", "C")).upper() not in ("C", "COMPLETE",
                                                               "COMPLETED"):
                continue
            out.append({"frame": int(frame), "team": str(team).lower(),
                        "passer": int(passer), "receiver": int(receiver),
                        "attack_sign": float(ev.get("attackSign", 1.0))})
        return out
