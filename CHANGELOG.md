# Changelog

Versions of the `drone_agent` stack in [`src/`](src/), newest first. Dates are
when the version was built. The number is `__version__` in
[`src/drone_agent/__init__.py`](src/drone_agent/__init__.py); it is also
written into every flight log.

## 0.40.0 - 2026-11-19

Keeps the target in front of the aircraft. On 2026-11-19 the aircraft turned
2-4.6 deg/s without its EKF reporting it, and two approaches stopped with the
person 30 and 41 deg off the nose.

### Added

- `skills/centre.py`: small heading corrections measured by the camera, never
  by the EKF heading.
- `approach` keeps the target centred with them, before each range measurement
  and during each step. Until now it did not yaw at all.
- `face_target` corrects errors of up to 20 deg with short nudges of the held
  heading instead of a full turn and a 2 s settle.
- `offline_check.py` simulates the unseen turn and reproduces the 0.39.1
  failures.

## 0.39.1 - 2026-11-19

### Changed

- `approach` may take 12 steps instead of 6. An approach from 3.97 m had used
  all six and stopped at 2.29 m.
- `offline_check.py` follows position targets with the 2.0 s lag fitted to a
  real flight, instead of reaching every target exactly.

### Fixed

- An approach that runs out of its 3 m travel budget now fails. It could have
  been reported as arrived.

## 0.39.0 - 2026-11-19

### Changed

- The closest allowed standoff in `approach` is 1.0 m instead of 1.7 m, so a
  request for 1.5 m is flown as asked.
- The margin held against that limit now includes 10% of the range, because
  the range read long by about that much against the tape.

## 0.38.0 - 2026-11-18

### Added

- The plan validator enforces step order: `face_target` needs a
  `rotate_search` first, and `approach` and `measure_range` need a
  `face_target` first.
- The landing descent is recorded in the flight log.

### Fixed

- Drift is measured from the commanded path, not from the takeoff point. The
  old check aborted an approach that was flying exactly as commanded.
- The planner prompt takes the minimum standoff from the skill's own schema.
  The prompt had said 1.2 m while the schema said 1.7 m.

The source is kept in
[`Older-versions/drone_agent_spine_0.38.0`](Older-versions/drone_agent_spine_0.38.0/).

## 0.37.0 - 2026-11-17

The oldest version kept in this repository, in
[`Older-versions/drone_agent_spine_0.37.0`](Older-versions/drone_agent_spine_0.37.0/).
Notes for 0.24.1 and earlier are in the comments of
[`src/drone_agent/__init__.py`](src/drone_agent/__init__.py).
