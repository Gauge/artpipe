# Way A: the released tools
Build the object with the program as it is. Start with `{program}/AGENTS.md`, and wherever a guide says `./art`, call `{run}/art`. `./art route --full` lists what can be made and `./art describe KIND` what a step needs.

Use only this program's own steps. Do not write programs that make or change geometry yourself.

Plan each job, ask `doctor`, then run it. Inside a job, files are named as seen from the program: `{rel}/given/views/000.png`. Finished files lie in the run folder that `./art status MANIFEST` names. Copy what you deliver into `result/`.
