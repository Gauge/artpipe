---
audience: caller
covers: [tools/artpipe/workbench/closed.py, tools/artpipe/setup_tools.py, workflows/artpipe/setup/cad.txt]
verified: unverified
---
# CAD texture provenance

Read when: checking the source and redistribution terms of CAD textures.

The CAD runtime pins `threejs-materials==1.2.5`. The wheel identifies its Python wrapper as Apache-2.0. Its bundled textures come from several sources. [Pinned wheel](https://pypi.org/project/threejs-materials/1.2.5/) · [Bundle recipe](https://github.com/build123d/threejs-materials/blob/v1.2.5/scripts/build_bundle.py)

| Material in the wheel | Source and terms |
| --- | --- |
| Brushed and matte metals and coats | The shared surface maps come from ambientCG [Metal009](https://ambientcg.com/a/Metal009) and [Metal032](https://ambientcg.com/a/Metal032), [CC0 1.0](https://docs.ambientcg.com/license/). |
| Paper, foamboard, corrugated cardboard, fabric weave, felt, carbon fibre, leather and rough plastic | The bundle recipe identifies the individual ambientCG materials, [CC0 1.0](https://docs.ambientcg.com/license/). |
| FDM layer maps | The bundle tags the generated maps MIT. [Generation script](https://github.com/build123d/threejs-materials/blob/v1.2.5/scripts/fdm_layers.py) |
| Other metal colours, acrylic and glass | The wheel labels these scalar presets CC0 1.0 and identifies Physically Based as the source or reference. [Physically Based](https://physicallybased.info/) |
| Wood, including `wood.ash()` | The recipe copies local `wood_src` maps. The wheel records `custom` and leaves the asset URL and license blank. The original map sources and redistribution terms are unresolved. [Wood recipe](https://github.com/build123d/threejs-materials/blob/v1.2.5/scripts/build_bundle.py#L291-L305) |

The wheel identifies the base bronze preset as GPUOpen Bronze and records its label `MIT Public Domain`. Keep the individual asset's license and attribution text with any redistributed source. [GPUOpen Bronze](https://matlib.gpuopen.com/main/materials/all?id=74b24db8-adac-41a6-96a6-9172f72abab0)

CAD setup keeps the pinned dependency and omits the eleven local-source wood map folders from the installed worker. The closed script runner masks those folders in existing CAD installs. Workbench builds use their own supplied or procedural wood materials.
