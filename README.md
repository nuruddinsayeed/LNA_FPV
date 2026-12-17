# drone_agent

[![Version](https://img.shields.io/github/v/release/nuruddinsayeed/LNA_FPV?label=version)](https://github.com/nuruddinsayeed/LNA_FPV/releases/latest)

Fly a small indoor FPV drone with plain language. You type "find a chair and go
to it"; a local language model turns that into a plan, you approve it, and the
drone flies it using its camera and onboard sensors. No GPS is needed.

[![Watch the demo on YouTube](https://img.youtube.com/vi/NUv60M8baXU/hqdefault.jpg)](https://www.youtube.com/watch?v=NUv60M8baXU)

## What it offers

- **Plain-language missions**: the plan is checked against the drone's limits
  and flies only after you confirm it.
- **Finds and approaches objects**: it searches the room, turns to the object
  you named, measures how far away it is and stops at a set distance.
- **Skills**: hover, climb, move, search, face a target, measure range and
  approach.
- **Safety checks**: height and distance limits apply to every command, and
  every mission ends in a landing.
- **Flight logs and replay**: each flight is recorded and can be replayed and
  analysed without the drone.

The software runs on a laptop and controls an ArduPilot drone (ArduCopter 4.7)
over an ELRS MAVLink link.

## Install

You need Python 3.14 and [Ollama](https://ollama.com).

```bash
git clone https://github.com/nuruddinsayeed/LNA_FPV.git
cd LNA_FPV/src
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# object detector and language model
curl -LO https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-11s-seg.pt
ollama pull gpt-oss:20b
export DRONE_LLM_URL=http://localhost:11434/v1
export DRONE_LLM_MODEL=gpt-oss:20b
```

Check the installation. Neither command needs a drone:

```bash
python tools/offline_check.py                                # all checks must pass
python tools/plan_mission.py plan "find a chair and go to it"
```

To set up the drone, radio link and camera, follow the
[deployment guide](Documents/backmatter/appendix.tex). Always fly with a pilot
on the sticks, ready to take over.

Changes in each version are in [CHANGELOG.md](CHANGELOG.md).
