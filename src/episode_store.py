"""
On-disk episode library: raw hardware sequences, independent of any model.

A library is a directory of whole episodes at the camera's native resolution.
Nothing model-specific (image size, crop, past/pred length, control size,
frame skip) is baked in; the dataset loader derives all of that at load time,
so one collection serves any architecture. Layout::

    data/hardware/<library>/
      library.yaml        # 'recording': how it was collected; 'episodes': one entry each
      episodes/
        ep_00000.npz      # np.savez_compressed, lossless, written once at episode end
        ep_00001.npz

Each episode holds T records:

    images          (T, H, W, 3) uint8    native RGB frame, uncropped
    action          (T, A) float32        commanded action (gripper as the +-max_speed target)
    ee_pos          (T, 3) float32        measured EE [x, y, z] in base_link (zeros if TF failed)
    gripper_target  (T,) int64            +1 open / -1 closed, 0 without a gripper
    finger          (T,) float32          measured finger joint position (NaN if unknown)
    t               (T,) float64          time.time() when action k was sent
    frame_age       (T,) float32          s between frame k's capture and its read (NaN if unknown)

Alignment: frame k is captured right before action k is sent and ``ee_pos[k]``
is read as it starts, so frame k+1 shows the result of action k. The last
action has no result frame. Actions are the commanded ones (the CBF filter is
transparent to the model), sustained for one ``control_period``.

Only numpy and yaml are needed, so the robot laptop can collect without torch.

Author: Kyle Thompson
"""
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

MANIFEST = 'library.yaml'
EPISODE_DIR = 'episodes'
# Recording fields that must match to append to an existing library: the
# meaning of an action (and so of a window) depends on all of them.
MUST_MATCH = ('robot', 'plane', 'control_period', 'max_speed', 'action_dim', 'action_fields')


def _atomic_write(path, write_fn):
    """Write via ``write_fn(file)`` to a temp file next to ``path``, then rename into place."""
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        write_fn(f)
    os.replace(tmp, path)


def _plain(value):
    """numpy scalars/arrays -> plain Python so the manifest stays readable YAML."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


class EpisodeLibrary:
    """
    Create or open the library at ``path``.

    Args:
        path: Library directory.
        recording: Recording metadata (see :data:`MUST_MATCH`; extra keys such
            as ``camera``/``resolution`` are stored too). Required to create a
            library or append to one; omit it to open read-only. Appending
            checks it against the stored one.
    """
    def __init__(self, path, recording=None):
        self.path = Path(path)
        self.manifest_path = self.path / MANIFEST
        if self.manifest_path.exists():
            with open(self.manifest_path) as f:
                self.manifest = yaml.safe_load(f) or {}
            self.manifest.setdefault('episodes', [])
            if recording is not None:
                self._check_recording(recording)
        else:
            if recording is None:
                raise FileNotFoundError(f'No episode library at {self.path}')
            self.manifest = {'recording': {k: _plain(v) for k, v in recording.items()},
                             'created': datetime.now().strftime('%Y-%m-%d_%H-%M-%S'),
                             'episodes': []}

    def _check_recording(self, recording):
        stored = self.manifest.get('recording', {})
        diffs = [f'{k}: library has {stored.get(k)!r}, this session {_plain(recording.get(k))!r}'
                 for k in MUST_MATCH if stored.get(k) != _plain(recording.get(k))]
        if diffs:
            raise ValueError(f'Recording settings differ from library {self.path.name}; '
                             f'use a new library name.\n  ' + '\n  '.join(diffs))
        for k in recording:
            if k not in MUST_MATCH and stored.get(k) != _plain(recording[k]):
                print(f"[episode_store] note: {k} was {stored.get(k)!r}, now {_plain(recording[k])!r}")

    @property
    def recording(self):
        return self.manifest['recording']

    @property
    def episodes(self):
        """Manifest entries, in recording order."""
        return self.manifest['episodes']

    def __len__(self):
        return len(self.episodes)

    def begin(self, source, **meta):
        """Start recording an episode. ``source`` is e.g. teleop | scan | random | cem."""
        return EpisodeRecorder(self, source, meta)

    def load_episode(self, idx):
        """Arrays of episode ``idx`` (position in :attr:`episodes`) as a dict."""
        with np.load(self.path / EPISODE_DIR / self.episodes[idx]['file']) as data:
            return {k: data[k] for k in data.files}

    def _next_file(self):
        used = [int(e['file'][3:8]) for e in self.episodes]
        return f'ep_{(max(used) + 1) if used else 0:05d}.npz'

    def _commit(self, arrays, entry):
        """Write one episode file, then the manifest that lists it."""
        ep_dir = self.path / EPISODE_DIR
        ep_dir.mkdir(parents=True, exist_ok=True)
        entry = {'file': self._next_file(), **entry}
        _atomic_write(ep_dir / entry['file'], lambda f: np.savez_compressed(f, **arrays))
        self.episodes.append({k: _plain(v) for k, v in entry.items()})
        _atomic_write(self.manifest_path,
                      lambda f: f.write(yaml.safe_dump(self.manifest, sort_keys=False).encode()))
        return self.episodes[-1]


class EpisodeRecorder:
    """
    Buffers one episode in memory; :meth:`end` writes it, :meth:`discard` drops it.

    In teleop the action for a frame is only known once its period ends, so
    the caller adds the record with a placeholder and fills it in with
    :meth:`set_last_action`.
    """
    def __init__(self, library, source, meta):
        self.library = library
        self.source = source
        self.meta = dict(meta)
        self.records = []
        self.created = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')

    def __len__(self):
        return len(self.records)

    def add(self, image, ee_pos, action, t, info=None):
        info = info or {}
        self.records.append({
            'images': np.asarray(image, dtype=np.uint8).copy(),
            'ee_pos': np.asarray(ee_pos, dtype=np.float32).reshape(3),
            'action': np.asarray(action, dtype=np.float32).copy(),
            'gripper_target': int(info.get('gripper_target', 0)),
            'finger': float(info.get('finger', np.nan)),
            't': float(t),
            'frame_age': float(info.get('frame_age', np.nan)),
        })

    def set_last_action(self, action):
        """Replace the action of the most recent record."""
        self.records[-1]['action'] = np.asarray(action, dtype=np.float32).copy()

    def end(self, **meta):
        """Save the episode and add it to the manifest. Returns the entry, or None if empty."""
        if not self.records:
            return None
        r = self.records
        arrays = {
            'images': np.stack([x['images'] for x in r]),
            'ee_pos': np.stack([x['ee_pos'] for x in r]),
            'action': np.stack([x['action'] for x in r]),
            'gripper_target': np.array([x['gripper_target'] for x in r], dtype=np.int64),
            'finger': np.array([x['finger'] for x in r], dtype=np.float32),
            't': np.array([x['t'] for x in r], dtype=np.float64),
            'frame_age': np.array([x['frame_age'] for x in r], dtype=np.float32),
        }
        dt = np.diff(arrays['t'])
        age = arrays['frame_age'][np.isfinite(arrays['frame_age'])]
        entry = {
            'source': self.source,
            'length': len(r),
            'created': self.created,
            'mean_period': float(dt.mean()) if len(dt) else None,   # vs recording.control_period
            'max_frame_age': float(age.max()) if len(age) else None,   # s; ~0.033 at 30 fps
            **self.meta, **meta,
        }
        self.records = []
        return self.library._commit(arrays, entry)

    def discard(self):
        self.records = []
