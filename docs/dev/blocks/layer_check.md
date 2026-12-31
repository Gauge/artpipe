---
audience: dev
covers: [tools/artpipe/layer_check.py, tools/artpipe/layer_move.py, tools/artpipe/layer_motion.py]
verified: 4f35f1ff4
---
# Block: layer_check and layer_move (checks and move test of a split picture)
Read when: changing what a layer set is checked for, the move sheets, or the known scenes

`layer_move.Stack` loads the test stack. `layer_check.look` reports measured findings and `layer_check.peace` compares material outside a requested change. The developer command `tools/dev/art-dev layermove --help` lists the options for posing a stack and writing sheets. Missing pixels can stay hidden in the resting composite. Check posed views as well.
