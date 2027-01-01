"""Group each kind, route goal and named chain for availability and offline checks."""

SOUND = frozenset(
    "audio sfx music sfx_moss sfxvar uisound airnoise ambience audioloop audiopack "
    "audio2midi audiorepair audioupscale audioqa wavcheck soundpick adaptive symbolic "
    "isolate mixpreview sampleedit spatialsound voice cast dialoguebank voicefill "
    "voicefx transcriptalign videofoley subtitles".split()
)
VIDEO = frozenset(
    "video guidedvideo interpolate videocut videodepth videoexport videofill "
    "videoupscale lipsync".split()
)
THREE_D = frozenset(
    "mesh meshprep meshparts meshsplit meshfix meshimport meshdetail glbmaps retexture lathe modular tile3d branching foliage "
    "machine machine_read photoscan stereorelief splat splatgen haircards voxstack camfit scene3d terrain "
    "basemesh charrig charfit charlook charpaint dress_stack dresslook garmentextract objectfit openends "
    "rig retarget motionlayer mocap textmotion faceanim clothbake fracture "
    "cardrig environment litscene objectviews pixelanim turn3d "
    "dirsprite impostor vat lod collision glbpack glbcheck "
    "photosheet build3d finish3d check3d partedit verify3d joints3d scenepeel printprep measure3d delivery3d "
    "separate3d complete3d".split()
)
SHARED = frozenset(
    "accessibility animqa colordeliver comfygraph copyreview dircheck ktx2 lookreview "
    "provider qacheck webimage".split()
)
TWO_D = frozenset(
    "animate animexport animmeta atlas atlasmips atlaspack autotile background billboardfx "
    "character compose cutout cutoutrig damage depth diorama edit finish flipbook fontatlas "
    "greybody icon illustration image img2img inkpaint inpaint keypoints layerclean layeredge "
    "layerexport layerfill layerfind layerise layerorder layers layershadow layerwork "
    "light_split line_split litsprite livesplash looklock loraprep loratrain mapatlas maskparts "
    "materialset modsprite multiview normalmap outpaint pairedanim parallax particles partsplit "
    "phototile pixelicon pixelize portrait portraitset pose prop recolour refset refsheet "
    "region_variant relight repaint repair secmotion segment shadowproxy skybox sockettrack "
    "surfaceflow textblock texture tile tpjson trace transform transition uikit undress upscale "
    "vectorise vfx3d vid2sheet wardrobe".split()
)
KIND_GROUPS = {"sound": SOUND, "video": VIDEO, "3d": THREE_D, "2d": TWO_D, "shared": SHARED}

SOUND_GOALS = frozenset("dialogue score foley ambienceloop".split())
VIDEO_GOALS = frozenset(("videosprite",))
THREE_D_GOALS = frozenset("model gameprop reconstruct turntable motion".split())
TWO_D_GOALS = frozenset("backdrop detail enlarge fx identity material pixel second_pass sprite spritesheet".split())
GOAL_GROUPS = {"sound": SOUND_GOALS, "video": VIDEO_GOALS, "3d": THREE_D_GOALS, "2d": TWO_D_GOALS}

SOUND_CHAINS = frozenset(("chain_music", "chain_game_pack", "chain_repair"))
VIDEO_CHAINS = frozenset(("chain_video", "chain_moving_picture", "chain_talking_character"))
THREE_D_CHAINS = frozenset(("chain_3d_character", "chain_3d_scene"))
TWO_D_CHAIN_MAIN = {"chain_picture": "image", "chain_2d_character": "cutoutrig"}
TWO_D_CHAINS = frozenset(TWO_D_CHAIN_MAIN)
CHAIN_GROUPS = {"sound": SOUND_CHAINS, "video": VIDEO_CHAINS, "3d": THREE_D_CHAINS, "2d": TWO_D_CHAINS}


def problems(kinds, goals, chains):
    """Offline check: every kind, goal and chain must live in exactly one group."""
    found = {}
    for chain, main in TWO_D_CHAIN_MAIN.items():
        if main not in TWO_D:
            found[f"area chain {chain}"] = f"unknown 2D main kind {main}"
    for label, actual, groups in (("kind", set(kinds), KIND_GROUPS),
                                  ("goal", set(goals), GOAL_GROUPS),
                                  ("chain", set(chains), CHAIN_GROUPS)):
        seen = {}
        for group, members in groups.items():
            for name in sorted(members):
                if name in seen:
                    found[f"area {label} {name}"] = f"in both {seen[name]} and {group}"
                seen[name] = group
        for name in sorted(actual - seen.keys()):
            found[f"area {label} {name}"] = "missing from tools/artpipe/areas.py"
        for name in sorted(seen.keys() - actual):
            found[f"area {label} {name}"] = "listed in tools/artpipe/areas.py but does not exist"
    return found
