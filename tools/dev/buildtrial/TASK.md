# Your task
Build one object in 3D. You work alone, from start to finish, and nobody helps or answers during the run.

- Your folder is `{run}`. Read `METHOD.md` there first: it says which way to build and which tools to use. Keep to that way.
- `given/` holds the brief, the pictures with their cameras, the list of parts and the part to put in later. It is read only.
- Try things in `work/`. Only what lies in `result/` counts.
- You have {minutes} minutes. What lies in `result/` when the time is over is judged, so put a first whole model there early and replace it when you have a better one.

## What to deliver in `result/`
1. `model.glb`: the whole object in the state the pictures show. Metres, Y up, the front looks towards +Z, standing on Y = 0. Each part is one node with exactly the name from the brief. No cameras, no lights, no floor.
2. The movement, either as one animation in `model.glb` or as `motion.json`: a list of at least 48 poses through the whole movement, the first being the state of the pictures. A pose names the parts that moved, each with its steps from the state of the pictures, in this order: `{"wheel": [{"turn": 30, "axis": [0,0,1], "at": [0.1,0.2,0]}], "slide": [{"move": [0,0.05,0]}]}`. Metres and degrees, right-handed.
3. `changed.glb`: the model after the changes in the brief. Everything else must stay as it was.
4. `NOTES.md`: what you decided yourself, what is not good yet, and what you could not find out.

## How it is judged
- The outline from every direction. The worst direction counts, and no direction counts more than another. Two directions are measured that you do not have.
- Every part of the brief is there as a part of its own.
- Over at least 48 poses nothing cuts into anything else, nothing hangs loose, and joints and linkages stay closed.
- The change touches only what it should.
- People look at close-ups from every side: no wavy plates, no melted edges, no seams of colour.
- Time and memory are written down.

## Rules
- Write only in your folder and through the tools of `METHOD.md`. Do not change the program. No git, no messages to the outside, no downloads. Never open files with keys.
- Never stop or restart a service and never cancel somebody else's job. Waiting in the queue is normal.
- If something fails, read the error and change something before you try again.
