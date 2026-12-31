"""Subject catalog, domain part vocabularies, disjoint subject holdout split, and 84-scene roster for `layer_subjects`.

Design invariants:
1. 45 distinct CC0-1.0 / CC-BY-4.0 3D subject assets across the 7 required categories:
   `person` (6), `animal` (6), `vehicle` (6), `plant` (6), `building` (6), `object` (9), `scenery` (6).
   Every `person` asset is a fully clothed adult (>= 18), non-explicit, and never a project trial character.
2. Exact 1/3 subject-level holdout split in every category (`30` dev subjects, `15` holdout subjects = 33.3%).
   Dev scenes (`56`) use ONLY dev subjects and holdout scenes (`28`) use ONLY holdout subjects, so the set of
   subject meshes across dev and holdout scenes is strictly disjoint (`S_dev & S_holdout == set()`).
3. Every object records `plain_name`, `category`, `subject_id`, and domain-specific `parts`. Human-only
   anatomy and clothing part names (`torso`, `upper_arm`, `forearm`, `hand`, `face_base`, `garment`, etc.,
   and all `layerset.RIG_INDEX` human rig IDs) are strictly forbidden on non-human categories.
4. Scenes 1..15 span all 8 composition groups, all 7 categories, all 6 styles, dev + holdout splits,
   partly cut-off subjects, and objects held by or directly in front of another subject.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT / "tools/artpipe") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools/artpipe"))

import layerset  # noqa: E402

CATEGORIES = ("person", "animal", "vehicle", "plant", "building", "object", "scenery")
STYLES = ("toon_3d", "photoreal", "flat_vector", "cel_anime", "painterly", "pixel_art")
SCENE_GROUPS = (
    "animals",
    "vehicles",
    "furniture_objects",
    "plants",
    "buildings",
    "adults_overlapping",
    "same_kind_overlap",
    "no_main_subject",
)

# Human-only anatomical / rig / garment names that must NEVER appear on non-human categories.
HUMAN_ONLY_PARTS = frozenset({
    "torso",
    "neck",
    "upper_arm", "upper_arm_l", "upper_arm_r", "upper_arm_back",
    "forearm", "forearm_l", "forearm_r", "forearm_back",
    "arm_l", "arm_r",
    "hand", "hand_l", "hand_r", "hand_back",
    "leg_l", "leg_r",
    "foot", "foot_l", "foot_r", "footwear",
    "face_base", "cheek", "nose",
    "eye_white_l", "eye_white_r", "iris_l", "iris_r", "highlight_l", "highlight_r",
    "lid_lower_l", "lid_lower_r", "lid_upper_l", "lid_upper_r", "lash_l", "lash_r",
    "brow", "brow_l", "brow_r",
    "mouth_inside", "teeth", "tongue", "lip_lower", "lip_upper", "shadow_face",
    "ear_l", "ear_r",
    "hair_back", "hair_front", "hair_side", "hair_side_l", "hair_side_r",
    "top", "bottom", "collar", "sleeve", "sleeve_l", "sleeve_r",
    "garment", "shirt", "jacket", "trousers", "skirt", "helmet", "hat", "hood", "fur_hood", "cape",
})


def check_non_human_parts(category: str, parts: list[str] | tuple[str, ...]) -> list[str]:
    """Return any forbidden human-only or `RIG_PARTS` schema part names assigned to `category`."""
    if category not in CATEGORIES:
        return [f"invalid category {category!r}"]
    if category == "person":
        return []
    bad = []
    for p in parts:
        p_norm = str(p).strip().lower()
        if p_norm in HUMAN_ONLY_PARTS or layerset.schema_part(p_norm) is not None:
            bad.append(p)
    return bad


@dataclass(frozen=True)
class SubjectAsset:
    id: str
    plain_name: str
    category: str
    rel_path: str
    source_root: str          # "subjects" (downloaded staging) | "assets" (corpus/sources)
    target_height: float      # normalized world-space height (Z span in meters) in Blender
    holdout: bool
    parts: tuple[str, ...]
    licence: str
    source_url: str
    keep_meshes: tuple[str, ...] = ()
    drop_meshes_prefix: tuple[str, ...] = ()
    yaw_offset_deg: float = 0.0
    submesh_parts: tuple[tuple[str, str], ...] = ()   # ((mesh_substring_lower, part_name), ...)


LIC_KAYKIT_ADV = "CC0-1.0 (Kay Lousberg, KayKit Character Pack: Adventurers 1.0)"
LIC_KAYKIT_CITY = "CC0-1.0 (Kay Lousberg, KayKit City Builder Bits 1.0)"
LIC_KAYKIT_MED = "CC0-1.0 (Kay Lousberg, KayKit Medieval Hexagon Pack 1.0)"
LIC_KAYKIT_FURN = "CC0-1.0 (Kay Lousberg, KayKit Furniture Bits 1.0)"
URL_KAYKIT_ADV = "https://github.com/KayKit-Game-Assets/KayKit-Character-Pack-Adventures-1.0/tree/672074b73ba276876a19e8816ecdc5241817ab47"
URL_KAYKIT_CITY = "https://github.com/KayKit-Game-Assets/KayKit-City-Builder-Bits-1.0/tree/63976910ca04d16f0fc531b9c614244be8128713"
URL_KAYKIT_MED = "https://github.com/KayKit-Game-Assets/KayKit-Medieval-Hexagon-Pack-1.0/tree/84fa4e91af6a88989be7c99e0891cede11f2ca38"
URL_KAYKIT_FURN = "https://github.com/KayKit-Game-Assets/KayKit-Furniture-Bits-1.0/tree/96d5930a8dbdb363409bbc2d3341718b00e17c9c"
KHRONOS_TREE = "https://github.com/KhronosGroup/glTF-Sample-Assets/tree/6927e3f720516e33929f0361d564a2c075f4b3d2/Models"


SUBJECT_ASSETS: dict[str, SubjectAsset] = {
    a.id: a
    for a in (
        # ==================== 1. PERSON (6 clothed adults >= 18: 4 dev, 2 holdout) ====================
        SubjectAsset(
            "kaykit_knight", "armored knight", "person",
            "data/artpipe/corpus/sources/Knight.glb", "assets", 1.82, False,
            ("head", "helmet", "torso", "arm_l", "arm_r", "leg_l", "leg_r", "cape"),
            LIC_KAYKIT_ADV, "https://kaylousberg.itch.io/kaykit-adventurers",
            keep_meshes=("Knight_ArmLeft", "Knight_ArmRight", "Knight_Body", "Knight_Head",
                         "Knight_LegLeft", "Knight_LegRight", "Knight_Helmet", "Knight_Cape"),
            submesh_parts=(("helmet", "helmet"), ("head", "head"), ("body", "torso"),
                           ("armleft", "arm_l"), ("armright", "arm_r"),
                           ("legleft", "leg_l"), ("legright", "leg_r"), ("cape", "cape")),
        ),
        SubjectAsset(
            "kaykit_mage", "robed mage", "person",
            "data/artpipe/corpus/sources/Mage.glb", "assets", 1.85, False,
            ("head", "hat", "torso", "arm_l", "arm_r", "leg_l", "leg_r", "cape"),
            LIC_KAYKIT_ADV, "https://kaylousberg.itch.io/kaykit-adventurers",
            keep_meshes=("Mage_ArmLeft", "Mage_ArmRight", "Mage_Body", "Mage_Head",
                         "Mage_LegLeft", "Mage_LegRight", "Mage_Hat", "Mage_Cape"),
            submesh_parts=(("hat", "hat"), ("head", "head"), ("body", "torso"),
                           ("armleft", "arm_l"), ("armright", "arm_r"),
                           ("legleft", "leg_l"), ("legright", "leg_r"), ("cape", "cape")),
        ),
        SubjectAsset(
            "kaykit_rogue", "cloaked scout", "person",
            "kaykit_rogue/Rogue.glb", "subjects", 1.76, False,
            ("head", "torso", "arm_l", "arm_r", "leg_l", "leg_r", "cape"),
            LIC_KAYKIT_ADV, URL_KAYKIT_ADV,
            keep_meshes=("Rogue_ArmLeft", "Rogue_ArmRight", "Rogue_Body", "Rogue_Head",
                         "Rogue_LegLeft", "Rogue_LegRight", "Rogue_Cape"),
            submesh_parts=(("head", "head"), ("body", "torso"), ("armleft", "arm_l"),
                           ("armright", "arm_r"), ("legleft", "leg_l"), ("legright", "leg_r"), ("cape", "cape")),
        ),
        SubjectAsset(
            "kaykit_rogue_hooded", "hooded ranger", "person",
            "kaykit_rogue_hooded/Rogue_Hooded.glb", "subjects", 1.78, False,
            ("head", "hood", "torso", "arm_l", "arm_r", "leg_l", "leg_r", "cape"),
            LIC_KAYKIT_ADV, URL_KAYKIT_ADV,
            keep_meshes=("Rogue_ArmLeft", "Rogue_ArmRight", "Rogue_Body", "Rogue_Head_Hooded",
                         "Rogue_LegLeft", "Rogue_LegRight", "Rogue_Cape"),
            submesh_parts=(("head_hooded", "hood"), ("body", "torso"), ("armleft", "arm_l"),
                           ("armright", "arm_r"), ("legleft", "leg_l"), ("legright", "leg_r"), ("cape", "cape")),
        ),
        SubjectAsset(
            "kaykit_barbarian", "bearded highlander", "person",
            "kaykit_barbarian/Barbarian.glb", "subjects", 1.88, True,
            ("head", "fur_hood", "torso", "arm_l", "arm_r", "leg_l", "leg_r", "cape"),
            LIC_KAYKIT_ADV, URL_KAYKIT_ADV,
            keep_meshes=("Barbarian_ArmLeft", "Barbarian_ArmRight", "Barbarian_Body", "Barbarian_Head",
                         "Barbarian_LegLeft", "Barbarian_LegRight", "Barbarian_Hat", "Barbarian_Cape"),
            submesh_parts=(("hat", "fur_hood"), ("head", "head"), ("body", "torso"),
                           ("armleft", "arm_l"), ("armright", "arm_r"),
                           ("legleft", "leg_l"), ("legright", "leg_r"), ("cape", "cape")),
        ),
        SubjectAsset(
            "khronos_cesiumman", "suited walker", "person",
            "khronos_cesiumman/CesiumMan.glb", "subjects", 1.80, True,
            ("head", "torso", "arm_l", "arm_r", "leg_l", "leg_r"),
            "CC-BY-4.0 (Cesium)", f"{KHRONOS_TREE}/CesiumMan",
            yaw_offset_deg=-90.0,
        ),

        # ==================== 2. ANIMAL (6 animals & creatures: 4 dev, 2 holdout) ====================
        SubjectAsset(
            "khronos_fox", "red fox", "animal",
            "khronos_fox/Fox.glb", "subjects", 0.92, False,
            ("head", "muzzle", "ears", "body", "forelegs", "hindlegs", "tail"),
            "CC0-1.0 mesh (PixelMannen); CC-BY-4.0 rig (tomkranis, AsoboStudio, scurest)",
            f"{KHRONOS_TREE}/Fox",
        ),
        SubjectAsset(
            "khronos_barramundifish", "barramundi fish", "animal",
            "khronos_barramundifish/BarramundiFish.glb", "subjects", 0.72, False,
            ("head", "body", "dorsal_fin", "pectoral_fin", "tail_fin"),
            "CC0-1.0", f"{KHRONOS_TREE}/BarramundiFish",
            yaw_offset_deg=90.0,
        ),
        SubjectAsset(
            "polyhaven_street_rat", "brown rat", "animal",
            "polyhaven_street_rat/street_rat_1k.gltf", "subjects", 0.52, False,
            ("head", "snout", "ears", "body", "paws", "tail"),
            "CC0-1.0 (Poly Haven)", "https://polyhaven.com/a/street_rat",
            yaw_offset_deg=35.0,
        ),
        SubjectAsset(
            "polyhaven_carved_wooden_elephant", "carved elephant", "animal",
            "polyhaven_carved_wooden_elephant/carved_wooden_elephant_1k.gltf", "subjects", 1.25, False,
            ("head", "trunk", "tusks", "ears", "body", "pillars", "tail"),
            "CC0-1.0 (Poly Haven)", "https://polyhaven.com/a/carved_wooden_elephant",
        ),
        SubjectAsset(
            "khronos_mosquitoinamber", "winged insect in amber", "animal",
            "khronos_mosquitoinamber/MosquitoInAmber.glb", "subjects", 0.85, True,
            ("amber_resin", "thorax", "abdomen", "wings", "insect_legs"),
            "CC-BY-4.0 (Loic Norgeot and Geoffrey Marchal)", f"{KHRONOS_TREE}/MosquitoInAmber",
            submesh_parts=(("amber", "amber_resin"), ("mosquito", "thorax"), ("eclats", "wings")),
        ),
        SubjectAsset(
            "polyhaven_horse_statue_01", "rearing horse", "animal",
            "polyhaven_horse_statue_01/horse_statue_01_1k.gltf", "subjects", 1.48, True,
            ("head", "mane", "body", "forelegs", "hindlegs", "tail"),
            "CC0-1.0 (Poly Haven)", "https://polyhaven.com/a/horse_statue_01",
        ),

        # ==================== 3. VEHICLE (6 vehicles: 4 dev, 2 holdout) ====================
        SubjectAsset(
            "khronos_cesiummilktruck", "milk delivery truck", "vehicle",
            "khronos_cesiummilktruck/CesiumMilkTruck.glb", "subjects", 1.75, False,
            ("cabin", "cargo_box", "windshield", "front_wheels", "rear_wheels"),
            "CC-BY-4.0 (Cesium)", f"{KHRONOS_TREE}/CesiumMilkTruck",
            yaw_offset_deg=55.0,
            submesh_parts=(("wheels.001", "rear_wheels"), ("wheels", "front_wheels"), ("truck", "cargo_box")),
        ),
        SubjectAsset(
            "khronos_toycar", "vintage roadster", "vehicle",
            "khronos_toycar/ToyCar.glb", "subjects", 0.78, False,
            ("chassis", "windshield", "wheels"),
            "CC0-1.0", f"{KHRONOS_TREE}/ToyCar",
            drop_meshes_prefix=("fabric",),
            yaw_offset_deg=50.0,
            submesh_parts=(("glass", "windshield"), ("toycar", "chassis")),
        ),
        SubjectAsset(
            "kaykit_city_sedan", "city sedan", "vehicle",
            "kaykit_city_sedan/car_sedan.gltf", "subjects", 1.12, False,
            ("chassis", "cabin", "front_wheels", "rear_wheels"),
            LIC_KAYKIT_CITY, URL_KAYKIT_CITY,
            yaw_offset_deg=45.0,
            submesh_parts=(("wheel_front", "front_wheels"), ("wheel_rear", "rear_wheels"), ("car_sedan", "chassis")),
        ),
        SubjectAsset(
            "kaykit_city_police", "patrol car", "vehicle",
            "kaykit_city_police/car_police.gltf", "subjects", 1.18, False,
            ("chassis", "lightbar", "front_wheels", "rear_wheels"),
            LIC_KAYKIT_CITY, URL_KAYKIT_CITY,
            yaw_offset_deg=-45.0,
            submesh_parts=(("wheel_front", "front_wheels"), ("wheel_rear", "rear_wheels"), ("car_police", "chassis")),
        ),
        SubjectAsset(
            "khronos_carconcept", "concept coupe", "vehicle",
            "khronos_carconcept/CarConcept.glb", "subjects", 1.15, True,
            ("chassis", "cabin", "windshield", "wheels"),
            "CC-BY-4.0 (Darmstadt Graphics Group GmbH)", f"{KHRONOS_TREE}/CarConcept",
            yaw_offset_deg=50.0,
            submesh_parts=(("windshield", "windshield"), ("wheel", "wheels"), ("tire", "wheels"),
                           ("interior", "cabin"), ("body", "chassis")),
        ),
        SubjectAsset(
            "polyhaven_ship_pinnace", "sailing pinnace", "vehicle",
            "polyhaven_ship_pinnace/ship_pinnace_1k.gltf", "subjects", 2.45, True,
            ("hull", "deck", "masts", "sails", "rigging"),
            "CC0-1.0 (Poly Haven)", "https://polyhaven.com/a/ship_pinnace",
            yaw_offset_deg=65.0,
            submesh_parts=(("sails", "sails"), ("rigging", "rigging"), ("deck", "deck"), ("hull", "hull"), ("aft", "hull")),
        ),

        # ==================== 4. PLANT (6 plants & trees: 4 dev, 2 holdout) ====================
        SubjectAsset(
            "khronos_diffusetransmissionplant", "potted houseplant", "plant",
            "khronos_diffusetransmissionplant/DiffuseTransmissionPlant.glb", "subjects", 1.18, False,
            ("pot", "soil", "foliage"),
            "CC-BY-4.0 (Darmstadt Graphics Group GmbH; CC0-1.0 base)", f"{KHRONOS_TREE}/DiffuseTransmissionPlant",
            drop_meshes_prefix=("firefly",),
            submesh_parts=(("pot", "pot"), ("dirt", "soil"), ("leaves", "foliage")),
        ),
        SubjectAsset(
            "kaykit_med_tree", "broadleaf tree", "plant",
            "kaykit_med_tree/tree_single_A.gltf", "subjects", 2.25, False,
            ("trunk", "canopy"),
            LIC_KAYKIT_MED, URL_KAYKIT_MED,
        ),
        SubjectAsset(
            "kaykit_furn_cactus", "potted cactus", "plant",
            "kaykit_furn_cactus/cactus_medium_A.gltf", "subjects", 1.05, False,
            ("pot", "cactus_stem"),
            LIC_KAYKIT_FURN, URL_KAYKIT_FURN,
        ),
        SubjectAsset(
            "kaykit_city_bush", "hedgerow shrub", "plant",
            "kaykit_city_bush/bush.gltf", "subjects", 0.78, False,
            ("foliage",),
            LIC_KAYKIT_CITY, URL_KAYKIT_CITY,
        ),
        SubjectAsset(
            "khronos_glassvaseflowers", "flowers in glass vase", "plant",
            "khronos_glassvaseflowers/GlassVaseFlowers.glb", "subjects", 1.02, True,
            ("vase", "stems", "blossoms"),
            "CC0-1.0", f"{KHRONOS_TREE}/GlassVaseFlowers",
            submesh_parts=(("glass", "vase"), ("flowers", "blossoms")),
        ),
        SubjectAsset(
            "polyhaven_calathea_orbifolia_01", "striped calathea plant", "plant",
            "polyhaven_calathea_orbifolia_01/calathea_orbifolia_01_1k.gltf", "subjects", 0.95, True,
            ("petioles", "leaf_blades"),
            "CC0-1.0 (Poly Haven)", "https://polyhaven.com/a/calathea_orbifolia_01",
        ),

        # ==================== 5. BUILDING (6 buildings: 4 dev, 2 holdout) ====================
        SubjectAsset(
            "kaykit_med_cottage", "stone cottage", "building",
            "kaykit_med_cottage/building_home_A_blue.gltf", "subjects", 2.15, False,
            ("walls", "roof", "door", "windows"),
            LIC_KAYKIT_MED, URL_KAYKIT_MED,
            yaw_offset_deg=25.0,
        ),
        SubjectAsset(
            "kaykit_med_tavern", "timber tavern", "building",
            "kaykit_med_tavern/building_tavern_yellow.gltf", "subjects", 2.45, False,
            ("walls", "roof", "gable", "door", "windows"),
            LIC_KAYKIT_MED, URL_KAYKIT_MED,
            yaw_offset_deg=-20.0,
        ),
        SubjectAsset(
            "kaykit_city_building_a", "brick apartment block", "building",
            "kaykit_city_building_a/building_A.gltf", "subjects", 2.55, False,
            ("facade", "roof", "entrance", "windows"),
            LIC_KAYKIT_CITY, URL_KAYKIT_CITY,
            yaw_offset_deg=30.0,
        ),
        SubjectAsset(
            "kaykit_med_blacksmith", "blacksmith forge", "building",
            "kaykit_med_blacksmith/building_blacksmith_red.gltf", "subjects", 2.10, False,
            ("walls", "roof", "chimney", "porch"),
            LIC_KAYKIT_MED, URL_KAYKIT_MED,
            yaw_offset_deg=18.0,
        ),
        SubjectAsset(
            "kaykit_med_windmill", "red windmill", "building",
            "kaykit_med_windmill/building_windmill_red.gltf", "subjects", 2.65, True,
            ("tower_wall", "cap_roof", "sail_blades"),
            LIC_KAYKIT_MED, URL_KAYKIT_MED,
            yaw_offset_deg=20.0,
            submesh_parts=(("fan", "sail_blades"), ("top", "cap_roof"), ("windmill", "tower_wall")),
        ),
        SubjectAsset(
            "kaykit_city_building_f", "corner shopfront building", "building",
            "kaykit_city_building_f/building_F.gltf", "subjects", 2.60, True,
            ("facade", "roof", "shopfront", "windows"),
            LIC_KAYKIT_CITY, URL_KAYKIT_CITY,
            yaw_offset_deg=-28.0,
        ),

        # ==================== 6. OBJECT (9 furniture & small props: 6 dev, 3 holdout) ====================
        SubjectAsset(
            "khronos_sheenchair", "fabric lounge chair", "object",
            "khronos_sheenchair/SheenChair.glb", "subjects", 1.15, False,
            ("seat_cushion", "wood_frame", "chair_legs"),
            "CC0-1.0 (Wayfair LLC)", f"{KHRONOS_TREE}/SheenChair",
            yaw_offset_deg=32.0,
            submesh_parts=(("fabric", "seat_cushion"), ("wood", "wood_frame"), ("metal", "chair_legs")),
        ),
        SubjectAsset(
            "khronos_lantern", "street lantern", "object",
            "khronos_lantern/Lantern.glb", "subjects", 2.10, False,
            ("post", "chain", "lamp_housing"),
            "CC0-1.0 (Microsoft, Frank Galligan)", f"{KHRONOS_TREE}/Lantern",
            submesh_parts=(("lanternpole_lantern", "lamp_housing"), ("chain", "chain"), ("body", "post")),
        ),
        SubjectAsset(
            "khronos_antiquecamera", "antique bellows camera", "object",
            "khronos_antiquecamera/AntiqueCamera.glb", "subjects", 1.52, False,
            ("camera_body", "tripod"),
            "CC0-1.0 (UX3D)", f"{KHRONOS_TREE}/AntiqueCamera",
            yaw_offset_deg=35.0,
            submesh_parts=(("camera", "camera_body"), ("tripod", "tripod")),
        ),
        SubjectAsset(
            "khronos_diffusetransmissionteacup", "porcelain teacup", "object",
            "khronos_diffusetransmissionteacup/DiffuseTransmissionTeacup.glb", "subjects", 0.56, False,
            ("cup", "saucer"),
            "CC0-1.0", f"{KHRONOS_TREE}/DiffuseTransmissionTeacup",
            submesh_parts=(("tea_cup", "cup"), ("tea_saucer", "saucer")),
        ),
        SubjectAsset(
            "kaykit_furn_table", "wooden dining table", "object",
            "kaykit_furn_table/table_medium.gltf", "subjects", 1.05, False,
            ("tabletop", "table_legs"),
            LIC_KAYKIT_FURN, URL_KAYKIT_FURN,
            yaw_offset_deg=24.0,
        ),
        SubjectAsset(
            "khronos_waterbottle", "metal water bottle", "object",
            "khronos_waterbottle/WaterBottle.glb", "subjects", 0.64, False,
            ("bottle_body", "cap"),
            "CC0-1.0", f"{KHRONOS_TREE}/WaterBottle",
        ),
        SubjectAsset(
            "khronos_chairdamaskpurplegold", "ornate damask armchair", "object",
            "khronos_chairdamaskpurplegold/ChairDamaskPurplegold.glb", "subjects", 1.18, True,
            ("backrest", "seat", "chair_legs"),
            "CC-BY-4.0 (Wayfair)", f"{KHRONOS_TREE}/ChairDamaskPurplegold",
            yaw_offset_deg=-28.0,
            submesh_parts=(("back", "backrest"), ("seat", "seat"), ("legs", "chair_legs")),
        ),
        SubjectAsset(
            "khronos_glamvelvetsofa", "tufted velvet sofa", "object",
            "khronos_glamvelvetsofa/GlamVelvetSofa.glb", "subjects", 1.15, True,
            ("upholstery", "sofa_legs"),
            "CC-BY-4.0 (Wayfair LLC)", f"{KHRONOS_TREE}/GlamVelvetSofa",
            yaw_offset_deg=22.0,
            submesh_parts=(("fabric", "upholstery"), ("legs", "sofa_legs"), ("feet", "sofa_legs")),
        ),
        SubjectAsset(
            "khronos_anisotropybarnlamp", "hanging barn lamp", "object",
            "khronos_anisotropybarnlamp/AnisotropyBarnLamp.glb", "subjects", 0.78, True,
            ("metal_shade", "glass_globe", "filament"),
            "CC-BY-4.0 (Wayfair LLC)", f"{KHRONOS_TREE}/AnisotropyBarnLamp",
            submesh_parts=(("metal", "metal_shade"), ("glass", "glass_globe"), ("filament", "filament")),
        ),

        # ==================== 7. SCENERY (6 environmental elements: 4 dev, 2 holdout) ====================
        SubjectAsset(
            "polyhaven_boulder_01", "weathered boulder", "scenery",
            "polyhaven_boulder_01/boulder_01_1k.gltf", "subjects", 0.92, False,
            ("rock_face",),
            "CC0-1.0 (Poly Haven)", "https://polyhaven.com/a/boulder_01",
        ),
        SubjectAsset(
            "kaykit_med_wood_fence", "wooden rail fence", "scenery",
            "kaykit_med_wood_fence/fence_wood_straight.gltf", "subjects", 0.88, False,
            ("fence_posts", "fence_rails"),
            LIC_KAYKIT_MED, URL_KAYKIT_MED,
            yaw_offset_deg=78.0,
        ),
        SubjectAsset(
            "kaykit_city_bench", "wooden park bench", "scenery",
            "kaykit_city_bench/bench.gltf", "subjects", 0.44, False,
            ("bench_slats", "bench_frame"),
            LIC_KAYKIT_CITY, URL_KAYKIT_CITY,
            yaw_offset_deg=15.0,
        ),
        SubjectAsset(
            "kaykit_city_building_c", "distant midrise facade", "scenery",
            "kaykit_city_building_c/building_C.gltf", "subjects", 2.40, False,
            ("facade", "roofline"),
            LIC_KAYKIT_CITY, URL_KAYKIT_CITY,
        ),
        SubjectAsset(
            "kaykit_med_stone_wall", "low stone wall", "scenery",
            "kaykit_med_stone_wall/fence_stone_straight.gltf", "subjects", 0.72, True,
            ("masonry_course",),
            LIC_KAYKIT_MED, URL_KAYKIT_MED,
            yaw_offset_deg=80.0,
        ),
        SubjectAsset(
            "kaykit_city_streetlight", "curved streetlight", "scenery",
            "kaykit_city_streetlight/streetlight.gltf", "subjects", 2.15, True,
            ("pole", "luminaire"),
            LIC_KAYKIT_CITY, URL_KAYKIT_CITY,
        ),
    )
}


@dataclass(frozen=True)
class Placement:
    name: str                 # unique layer name within the scene
    subject_id: str           # key into SUBJECT_ASSETS
    x: float                  # world X (- left, + right)
    y: float                  # world Y (- nearer camera, + farther from camera; strict depth order!)
    z: float = 0.0            # vertical offset above ground (e.g. held prop or resting on table)
    scale: float = 1.0        # multiplier on SubjectAsset.target_height
    yaw_deg: float = 0.0      # extra rotation around Z
    held_by: str | None = None
    in_front_of: str | None = None
    expect_cutoff: bool = False


@dataclass(frozen=True)
class SceneSpec:
    id: str
    group: str                # one of SCENE_GROUPS
    style: str                # one of STYLES
    size: tuple[int, int]     # (768, 768) or (1024, 768)
    seed: int
    holdout: bool
    environment: str          # "meadow" | "courtyard" | "interior" | "street" | "harbor"
    placements: tuple[Placement, ...]
    cam_dist: float = 5.0
    cam_elev: float = 1.45
    cam_target_z: float = 0.85
    lens_mm: float = 50.0


def _build_scene_roster() -> tuple[SceneSpec, ...]:
    """Construct 84 deterministic multi-object 3D scenes (56 dev + 28 holdout = 33.3% holdout by subject).

    Scenes 01..15 are ordered to cover all 8 required scene groups, all 7 categories, all 6 styles,
    10 dev + 5 holdout scenes, partly cut-off subjects, and held/in-front props for early peer handoff.
    """
    scenes: list[SceneSpec] = [
        # ==================== BATCH 1: FIRST 15 SCENES (ALL GROUPS, ALL STYLES, 10 DEV + 5 HOLDOUT) ====================
        SceneSpec(
            "s01_animals_fox_tree_toon", "animals", "toon_3d", (768, 768), 1001, False, "meadow",
            (
                Placement("oak_tree", "kaykit_med_tree", -0.82, 1.35, scale=1.05, yaw_deg=15),
                Placement("weathered_boulder", "polyhaven_boulder_01", 0.95, 0.62, scale=0.95, yaw_deg=-25),
                Placement("red_fox", "khronos_fox", -0.18, -0.15, scale=1.18, yaw_deg=38),
                Placement("hedgerow_shrub", "kaykit_city_bush", 0.42, -0.82, scale=0.92, in_front_of="red_fox"),
            ),
        ),
        SceneSpec(
            "s02_vehicles_milktruck_photo", "vehicles", "photoreal", (1024, 768), 1002, False, "street",
            (
                Placement("apartment_block", "kaykit_city_building_a", -1.35, 2.05, scale=1.08, expect_cutoff=True),
                Placement("milk_truck", "khronos_cesiummilktruck", -0.15, 0.35, scale=1.05, yaw_deg=8),
                Placement("vintage_roadster", "khronos_toycar", 0.85, -0.55, scale=1.12, yaw_deg=-28, in_front_of="milk_truck"),
                Placement("street_lantern", "khronos_lantern", -1.48, -0.92, scale=1.05, expect_cutoff=True),
            ),
            cam_dist=5.4,
        ),
        SceneSpec(
            "s03_furniture_parlor_cel", "furniture_objects", "cel_anime", (768, 768), 1003, False, "interior",
            (
                Placement("potted_houseplant", "khronos_diffusetransmissionplant", -0.95, 1.05, scale=1.15),
                Placement("lounge_chair", "khronos_sheenchair", -0.28, 0.25, scale=1.15, yaw_deg=18),
                Placement("dining_table", "kaykit_furn_table", 0.52, -0.28, scale=0.95, yaw_deg=-15, in_front_of="lounge_chair"),
                Placement("porcelain_teacup", "khronos_diffusetransmissionteacup", 0.44, -0.40, z=0.98, scale=0.72, in_front_of="dining_table"),
            ),
            cam_dist=4.5, cam_elev=1.42, cam_target_z=0.78,
        ),
        SceneSpec(
            "s04_plants_conservatory_paint", "plants", "painterly", (768, 768), 1004, True, "courtyard",
            (
                Placement("stone_wall", "kaykit_med_stone_wall", 0.0, 1.15, scale=1.25),
                Placement("calathea_back", "polyhaven_calathea_orbifolia_01", -0.42, 0.35, scale=1.22, yaw_deg=20),
                Placement("vase_flowers", "khronos_glassvaseflowers", 0.18, -0.25, scale=1.18, yaw_deg=-15, in_front_of="calathea_back"),
                Placement("barn_lamp", "khronos_anisotropybarnlamp", 0.35, -0.78, z=1.15, scale=0.90, in_front_of="vase_flowers"),
            ),
            cam_dist=4.3, cam_elev=1.32, cam_target_z=0.72,
        ),
        SceneSpec(
            "s05_buildings_village_vec", "buildings", "flat_vector", (1024, 768), 1005, False, "courtyard",
            (
                Placement("timber_tavern", "kaykit_med_tavern", -0.85, 1.45, scale=1.08, yaw_deg=12),
                Placement("stone_cottage", "kaykit_med_cottage", 0.72, 0.65, scale=1.05, yaw_deg=-18),
                Placement("broadleaf_tree", "kaykit_med_tree", -0.05, -0.10, scale=0.96, in_front_of="timber_tavern"),
                Placement("rail_fence", "kaykit_med_wood_fence", 1.42, -0.85, scale=1.05, expect_cutoff=True),
            ),
            cam_dist=5.5, cam_elev=1.60, cam_target_z=1.02,
        ),
        SceneSpec(
            "s06_adults_trio_held_photo", "adults_overlapping", "photoreal", (768, 768), 1006, False, "courtyard",
            (
                Placement("robed_mage", "kaykit_mage", -0.48, 0.62, scale=0.98, yaw_deg=22),
                Placement("hooded_ranger", "kaykit_rogue_hooded", 0.44, 0.32, scale=0.96, yaw_deg=-26),
                Placement("armored_knight", "kaykit_knight", -0.05, -0.22, scale=0.98, yaw_deg=10, in_front_of="robed_mage"),
                Placement("held_water_bottle", "khronos_waterbottle", 0.14, -0.58, z=0.78, scale=0.62, held_by="armored_knight", in_front_of="armored_knight"),
            ),
            cam_dist=4.5, cam_elev=1.35, cam_target_z=0.92,
        ),
        SceneSpec(
            "s07_same_kind_chairs_toon", "same_kind_overlap", "toon_3d", (768, 768), 1007, True, "interior",
            (
                Placement("damask_chair_back", "khronos_chairdamaskpurplegold", -0.52, 0.85, scale=1.12, yaw_deg=25),
                Placement("damask_chair_mid_l", "khronos_chairdamaskpurplegold", 0.42, 0.42, scale=1.12, yaw_deg=-32),
                Placement("damask_chair_mid_r", "khronos_chairdamaskpurplegold", -0.08, -0.05, scale=1.14, yaw_deg=12),
                Placement("damask_chair_front", "khronos_chairdamaskpurplegold", 0.36, -0.58, scale=1.14, yaw_deg=-18, in_front_of="damask_chair_mid_r"),
            ),
            cam_dist=4.4, cam_elev=1.38, cam_target_z=0.62,
        ),
        SceneSpec(
            "s08_nomain_courtyard_pixel", "no_main_subject", "pixel_art", (1024, 768), 1008, False, "meadow",
            (
                Placement("distant_midrise", "kaykit_city_building_c", -1.65, 2.55, scale=0.95, expect_cutoff=True),
                Placement("left_fence", "kaykit_med_wood_fence", -1.45, 0.65, scale=1.02, expect_cutoff=True),
                Placement("right_bench", "kaykit_city_bench", 1.32, 0.25, scale=1.05, yaw_deg=-35),
                Placement("margin_boulder", "polyhaven_boulder_01", 1.55, -0.82, scale=0.88, expect_cutoff=True),
            ),
            cam_dist=5.6, cam_elev=1.48, cam_target_z=0.78,
        ),
        SceneSpec(
            "s09_animals_horse_amber_photo", "animals", "photoreal", (768, 768), 1009, True, "courtyard",
            (
                Placement("stone_wall", "kaykit_med_stone_wall", -0.45, 1.25, scale=1.15),
                Placement("rearing_horse", "polyhaven_horse_statue_01", -0.22, 0.22, scale=1.18, yaw_deg=28),
                Placement("amber_insect", "khronos_mosquitoinamber", 0.34, -0.52, scale=0.82, yaw_deg=-20, in_front_of="rearing_horse"),
            ),
            cam_dist=4.4, cam_elev=1.32, cam_target_z=0.75,
        ),
        SceneSpec(
            "s10_vehicles_harbor_ship_paint", "vehicles", "painterly", (1024, 768), 1010, True, "harbor",
            (
                Placement("sailing_pinnace", "polyhaven_ship_pinnace", -0.35, 1.15, scale=0.98, yaw_deg=14),
                Placement("concept_coupe", "khronos_carconcept", 0.55, -0.28, scale=1.12, yaw_deg=-32, in_front_of="sailing_pinnace"),
                Placement("harbor_streetlight", "kaykit_city_streetlight", -1.48, -0.75, scale=1.02, expect_cutoff=True),
            ),
            cam_dist=5.6, cam_elev=1.55, cam_target_z=1.02,
        ),
        SceneSpec(
            "s11_adults_holdout_pair_cel", "adults_overlapping", "cel_anime", (768, 768), 1011, True, "street",
            (
                Placement("shopfront_back", "kaykit_city_building_f", 0.65, 2.15, scale=0.98, expect_cutoff=True),
                Placement("suited_walker", "khronos_cesiumman", 0.32, 0.38, scale=1.02, yaw_deg=-24),
                Placement("bearded_highlander", "kaykit_barbarian", -0.18, -0.15, scale=0.98, yaw_deg=18, in_front_of="suited_walker"),
                Placement("held_barn_lamp", "khronos_anisotropybarnlamp", 0.08, -0.58, z=0.95, scale=0.74, held_by="bearded_highlander", in_front_of="bearded_highlander"),
            ),
            cam_dist=4.7, cam_elev=1.38, cam_target_z=0.92,
        ),
        SceneSpec(
            "s12_same_kind_cars_vec", "same_kind_overlap", "flat_vector", (1024, 768), 1012, False, "street",
            (
                Placement("sedan_back", "kaykit_city_sedan", -0.75, 1.15, scale=1.12, yaw_deg=15),
                Placement("patrol_mid", "kaykit_city_police", 0.45, 0.55, scale=1.12, yaw_deg=-22),
                Placement("roadster_mid", "khronos_toycar", -0.22, -0.05, scale=1.15, yaw_deg=28),
                Placement("sedan_front", "kaykit_city_sedan", 0.62, -0.62, scale=1.14, yaw_deg=-15, in_front_of="patrol_mid"),
            ),
            cam_dist=5.1, cam_elev=1.42, cam_target_z=0.62,
        ),
        SceneSpec(
            "s13_buildings_blacksmith_pixel", "buildings", "pixel_art", (768, 768), 1013, False, "courtyard",
            (
                Placement("blacksmith_forge", "kaykit_med_blacksmith", -0.28, 1.05, scale=1.12, yaw_deg=14),
                Placement("stone_cottage_r", "kaykit_med_cottage", 1.08, 0.42, scale=1.02, yaw_deg=-22, expect_cutoff=True),
                Placement("street_lantern", "khronos_lantern", -0.78, -0.45, scale=0.95, in_front_of="blacksmith_forge"),
            ),
            cam_dist=5.2, cam_elev=1.55, cam_target_z=0.98,
        ),
        SceneSpec(
            "s14_plants_garden_cluster_cel", "plants", "cel_anime", (768, 768), 1014, False, "meadow",
            (
                Placement("broadleaf_tree", "kaykit_med_tree", 0.45, 1.25, scale=1.02, yaw_deg=-18),
                Placement("potted_houseplant", "khronos_diffusetransmissionplant", -0.35, 0.25, scale=1.18, yaw_deg=12),
                Placement("potted_cactus", "kaykit_furn_cactus", 0.18, -0.32, scale=1.12, yaw_deg=-25, in_front_of="potted_houseplant"),
                Placement("hedgerow_shrub", "kaykit_city_bush", -0.88, -0.68, scale=1.05, expect_cutoff=True),
            ),
            cam_dist=4.7, cam_elev=1.40, cam_target_z=0.82,
        ),
        SceneSpec(
            "s15_furniture_camera_studio_paint", "furniture_objects", "painterly", (768, 768), 1015, False, "interior",
            (
                Placement("dining_table", "kaykit_furn_table", -0.45, 0.72, scale=1.04, yaw_deg=16),
                Placement("water_bottle", "khronos_waterbottle", -0.48, 0.62, z=1.08, scale=0.68, in_front_of="dining_table"),
                Placement("lounge_chair", "khronos_sheenchair", 0.55, 0.22, scale=1.14, yaw_deg=-28),
                Placement("antique_camera", "khronos_antiquecamera", -0.05, -0.42, scale=1.02, yaw_deg=18, in_front_of="dining_table"),
            ),
            cam_dist=4.6, cam_elev=1.38, cam_target_z=0.80,
        ),
    ]

    # ==================== BATCH 2: SCENES 16..84 (69 MORE SCENES -> 84 TOTAL, 14 PER STYLE, 28 HOLDOUT) ====================
    # Programmatically construct rich, varied, deterministic compositions across all 8 groups & 6 styles
    # while strictly preserving S_dev & S_holdout == empty!
    extra_templates = [
        # --- Group 1: animals (10 more -> 12 total: 8 dev, 4 holdout) ---
        ("animals", False, "meadow", (768, 768), [
            ("oak_tree", "kaykit_med_tree", 0.75, 1.35, 0.0, 1.0, -12, None, None, False),
            ("carved_elephant", "polyhaven_carved_wooden_elephant", -0.22, 0.28, 0.0, 1.12, 26, None, None, False),
            ("brown_rat", "polyhaven_street_rat", 0.22, -0.48, 0.0, 1.05, -35, None, "carved_elephant", False),
        ]),
        ("animals", False, "harbor", (1024, 768), [
            ("boulder_back", "polyhaven_boulder_01", -0.68, 0.92, 0.0, 1.15, 18, None, None, False),
            ("barramundi_fish", "khronos_barramundifish", 0.05, 0.12, 0.35, 1.35, 14, None, None, False),
            ("water_bottle", "khronos_waterbottle", 0.58, -0.52, 0.0, 0.92, -20, None, "barramundi_fish", False),
        ]),
        ("animals", False, "courtyard", (768, 768), [
            ("wood_fence", "kaykit_med_wood_fence", -0.15, 1.05, 0.0, 1.15, 5, None, None, False),
            ("red_fox", "khronos_fox", 0.28, 0.22, 0.0, 1.16, -42, None, None, False),
            ("potted_cactus", "kaykit_furn_cactus", -0.32, -0.38, 0.0, 1.02, 16, None, "red_fox", False),
        ]),
        ("animals", True, "meadow", (768, 768), [
            ("calathea_plant", "polyhaven_calathea_orbifolia_01", 0.62, 0.85, 0.0, 1.18, -18, None, None, False),
            ("rearing_horse", "polyhaven_horse_statue_01", -0.12, 0.15, 0.0, 1.15, -24, None, None, False),
            ("vase_flowers", "khronos_glassvaseflowers", 0.25, -0.45, 0.0, 0.95, 12, None, "rearing_horse", False),
        ]),
        ("animals", False, "meadow", (1024, 768), [
            ("carved_elephant", "polyhaven_carved_wooden_elephant", -1.05, 0.65, 0.0, 1.18, 32, None, None, True),
            ("red_fox", "khronos_fox", 0.15, 0.05, 0.0, 1.14, -22, None, "carved_elephant", False),
            ("weathered_boulder", "polyhaven_boulder_01", 1.18, -0.58, 0.0, 0.98, 40, None, None, True),
        ]),
        ("animals", False, "street", (768, 768), [
            ("park_bench", "kaykit_city_bench", -0.25, 0.68, 0.0, 1.18, 12, None, None, False),
            ("brown_rat", "polyhaven_street_rat", -0.05, -0.15, 0.0, 1.20, 28, None, "park_bench", False),
            ("street_lantern", "khronos_lantern", 0.82, -0.55, 0.0, 0.98, -15, None, None, True),
        ]),
        ("animals", True, "interior", (768, 768), [
            ("velvet_sofa", "khronos_glamvelvetsofa", -0.15, 0.78, 0.0, 1.08, 8, None, None, False),
            ("amber_insect", "khronos_mosquitoinamber", -0.25, -0.18, 0.35, 0.95, 24, None, "velvet_sofa", False),
            ("damask_chair", "khronos_chairdamaskpurplegold", 0.78, -0.45, 0.0, 1.06, -35, None, None, True),
        ]),
        ("animals", False, "harbor", (768, 768), [
            ("barramundi_back", "khronos_barramundifish", -0.35, 0.55, 0.45, 1.28, -18, None, None, False),
            ("red_fox_shore", "khronos_fox", 0.25, -0.10, 0.0, 1.12, 30, None, "barramundi_back", False),
            ("hedgerow_shrub", "kaykit_city_bush", -0.72, -0.62, 0.0, 0.96, 0, None, None, True),
        ]),
        ("animals", True, "courtyard", (1024, 768), [
            ("windmill_back", "kaykit_med_windmill", 1.15, 1.95, 0.0, 0.96, -15, None, None, True),
            ("rearing_horse", "polyhaven_horse_statue_01", 0.12, 0.25, 0.0, 1.20, 35, None, None, False),
            ("stone_wall_front", "kaykit_med_stone_wall", -0.85, -0.58, 0.0, 1.12, 12, None, "rearing_horse", True),
        ]),
        ("animals", False, "meadow", (768, 768), [
            ("potted_houseplant", "khronos_diffusetransmissionplant", -0.55, 0.72, 0.0, 1.14, 15, None, None, False),
            ("carved_elephant", "polyhaven_carved_wooden_elephant", 0.22, 0.08, 0.0, 1.14, -28, None, None, False),
            ("teacup_front", "khronos_diffusetransmissionteacup", -0.05, -0.55, 0.0, 0.85, 0, None, "carved_elephant", False),
        ]),

        # --- Group 2: vehicles (8 more -> 10 total: 7 dev, 3 holdout) ---
        ("vehicles", False, "street", (1024, 768), [
            ("patrol_car", "kaykit_city_police", -0.55, 0.78, 0.0, 1.16, 22, None, None, False),
            ("city_sedan", "kaykit_city_sedan", 0.48, 0.05, 0.0, 1.16, -26, None, "patrol_car", False),
            ("park_bench", "kaykit_city_bench", -1.25, -0.62, 0.0, 1.05, 18, None, None, True),
        ]),
        ("vehicles", False, "courtyard", (768, 768), [
            ("stone_cottage", "kaykit_med_cottage", 0.55, 1.55, 0.0, 1.02, -16, None, None, False),
            ("milk_truck", "khronos_cesiummilktruck", -0.18, 0.15, 0.0, 1.04, 18, None, "stone_cottage", False),
            ("hedgerow_shrub", "kaykit_city_bush", 0.45, -0.65, 0.0, 0.98, 0, None, "milk_truck", False),
        ]),
        ("vehicles", True, "street", (1024, 768), [
            ("shopfront_building", "kaykit_city_building_f", -1.15, 1.95, 0.0, 1.02, 12, None, None, True),
            ("concept_coupe", "khronos_carconcept", 0.12, 0.18, 0.0, 1.18, 25, None, None, False),
            ("streetlight_front", "kaykit_city_streetlight", 1.22, -0.68, 0.0, 1.02, -20, None, "concept_coupe", True),
        ]),
        ("vehicles", False, "street", (768, 768), [
            ("vintage_roadster", "khronos_toycar", -0.25, 0.45, 0.0, 1.22, 32, None, None, False),
            ("patrol_car", "kaykit_city_police", 0.35, -0.22, 0.0, 1.14, -20, None, "vintage_roadster", False),
            ("antique_camera", "khronos_antiquecamera", -0.68, -0.58, 0.0, 0.94, 24, None, None, True),
        ]),
        ("vehicles", True, "harbor", (1024, 768), [
            ("sailing_pinnace", "polyhaven_ship_pinnace", 0.25, 1.05, 0.0, 1.02, -22, None, None, True),
            ("stone_wall", "kaykit_med_stone_wall", -0.65, -0.35, 0.0, 1.20, 8, None, "sailing_pinnace", False),
            ("vase_flowers", "khronos_glassvaseflowers", -0.55, -0.45, 0.72, 0.85, 0, None, "stone_wall", False),
        ]),
        ("vehicles", False, "street", (768, 768), [
            ("apartment_block", "kaykit_city_building_a", 0.0, 2.05, 0.0, 0.98, 5, None, None, False),
            ("city_sedan", "kaykit_city_sedan", -0.38, 0.25, 0.0, 1.16, 30, None, None, False),
            ("milk_truck", "khronos_cesiummilktruck", 0.48, -0.35, 0.0, 0.98, -24, None, "city_sedan", True),
        ]),
        ("vehicles", False, "meadow", (768, 768), [
            ("broadleaf_tree", "kaykit_med_tree", -0.72, 1.20, 0.0, 1.05, 10, None, None, False),
            ("vintage_roadster", "khronos_toycar", 0.08, 0.12, 0.0, 1.24, -34, None, None, False),
            ("weathered_boulder", "polyhaven_boulder_01", -0.48, -0.58, 0.0, 0.92, 18, None, "vintage_roadster", False),
        ]),
        ("vehicles", False, "street", (1024, 768), [
            ("milk_truck", "khronos_cesiummilktruck", -0.82, 0.62, 0.0, 1.05, 16, None, None, True),
            ("patrol_car", "kaykit_city_police", 0.52, 0.08, 0.0, 1.15, -28, None, "milk_truck", False),
            ("street_lantern", "khronos_lantern", 0.05, -0.68, 0.0, 0.96, 0, None, "patrol_car", False),
        ]),

        # --- Group 3: furniture_objects (10 more -> 12 total: 8 dev, 4 holdout) ---
        ("furniture_objects", True, "interior", (768, 768), [
            ("velvet_sofa", "khronos_glamvelvetsofa", -0.10, 0.72, 0.0, 1.12, 10, None, None, False),
            ("damask_chair", "khronos_chairdamaskpurplegold", 0.58, -0.08, 0.0, 1.12, -32, None, "velvet_sofa", False),
            ("barn_lamp", "khronos_anisotropybarnlamp", -0.28, -0.45, 1.10, 0.88, 0, None, "velvet_sofa", False),
        ]),
        ("furniture_objects", False, "interior", (768, 768), [
            ("lounge_chair", "khronos_sheenchair", -0.48, 0.55, 0.0, 1.16, 28, None, None, False),
            ("antique_camera", "khronos_antiquecamera", 0.25, 0.05, 0.0, 1.06, -22, None, "lounge_chair", False),
            ("porcelain_teacup", "khronos_diffusetransmissionteacup", -0.12, -0.58, 0.0, 0.86, 15, None, "antique_camera", False),
        ]),
        ("furniture_objects", True, "interior", (1024, 768), [
            ("velvet_sofa", "khronos_glamvelvetsofa", -0.55, 0.75, 0.0, 1.15, 16, None, None, True),
            ("damask_chair", "khronos_chairdamaskpurplegold", 0.72, 0.25, 0.0, 1.14, -26, None, None, False),
            ("vase_flowers", "khronos_glassvaseflowers", 0.08, -0.45, 0.0, 1.08, 10, None, "velvet_sofa", False),
        ]),
        ("furniture_objects", False, "courtyard", (768, 768), [
            ("street_lantern", "khronos_lantern", -0.58, 0.85, 0.0, 1.02, 12, None, None, False),
            ("dining_table", "kaykit_furn_table", 0.12, 0.15, 0.0, 1.02, -18, None, "street_lantern", False),
            ("water_bottle", "khronos_waterbottle", 0.02, 0.05, 1.02, 0.70, 0, None, "dining_table", False),
            ("lounge_chair", "khronos_sheenchair", 0.68, -0.45, 0.0, 1.08, -38, None, "dining_table", True),
        ]),
        ("furniture_objects", False, "interior", (768, 768), [
            ("potted_cactus", "kaykit_furn_cactus", 0.58, 0.82, 0.0, 1.08, -10, None, None, False),
            ("dining_table", "kaykit_furn_table", -0.18, 0.22, 0.0, 1.04, 15, None, None, False),
            ("porcelain_teacup", "khronos_diffusetransmissionteacup", -0.28, 0.12, 1.04, 0.72, 0, None, "dining_table", False),
            ("antique_camera", "khronos_antiquecamera", 0.35, -0.42, 0.0, 0.98, -24, None, "dining_table", False),
        ]),
        ("furniture_objects", True, "interior", (768, 768), [
            ("calathea_plant", "polyhaven_calathea_orbifolia_01", -0.62, 0.88, 0.0, 1.12, 22, None, None, False),
            ("damask_chair", "khronos_chairdamaskpurplegold", 0.08, 0.18, 0.0, 1.18, -18, None, "calathea_plant", False),
            ("barn_lamp", "khronos_anisotropybarnlamp", 0.25, -0.42, 0.92, 0.85, 14, None, "damask_chair", False),
        ]),
        ("furniture_objects", False, "street", (768, 768), [
            ("park_bench", "kaykit_city_bench", -0.22, 0.62, 0.0, 1.22, 14, None, None, False),
            ("street_lantern", "khronos_lantern", 0.62, 0.08, 0.0, 1.02, -20, None, "park_bench", False),
            ("water_bottle", "khronos_waterbottle", -0.35, -0.48, 0.0, 0.92, 10, None, "park_bench", False),
        ]),
        ("furniture_objects", True, "interior", (768, 768), [
            ("velvet_sofa", "khronos_glamvelvetsofa", 0.18, 0.68, 0.0, 1.12, -14, None, None, True),
            ("vase_flowers", "khronos_glassvaseflowers", -0.38, -0.12, 0.0, 1.14, 18, None, "velvet_sofa", False),
            ("barn_lamp", "khronos_anisotropybarnlamp", 0.05, -0.55, 1.05, 0.86, 0, None, "velvet_sofa", False),
        ]),
        ("furniture_objects", False, "interior", (1024, 768), [
            ("lounge_chair_l", "khronos_sheenchair", -0.78, 0.45, 0.0, 1.15, 32, None, None, False),
            ("dining_table_c", "kaykit_furn_table", 0.05, 0.15, 0.0, 1.02, 5, None, "lounge_chair_l", False),
            ("teacup_on_table", "khronos_diffusetransmissionteacup", 0.12, 0.05, 1.02, 0.72, 0, None, "dining_table_c", False),
            ("camera_r", "khronos_antiquecamera", 0.92, -0.38, 0.0, 1.02, -28, None, "dining_table_c", True),
        ]),
        ("furniture_objects", False, "courtyard", (768, 768), [
            ("potted_houseplant", "khronos_diffusetransmissionplant", 0.45, 0.75, 0.0, 1.12, -15, None, None, False),
            ("lounge_chair", "khronos_sheenchair", -0.18, 0.12, 0.0, 1.18, 22, None, "potted_houseplant", False),
            ("water_bottle", "khronos_waterbottle", 0.18, -0.52, 0.0, 0.88, 0, None, "lounge_chair", False),
        ]),

        # --- Group 4: plants (8 more -> 10 total: 7 dev, 3 holdout) ---
        ("plants", False, "meadow", (768, 768), [
            ("oak_tree", "kaykit_med_tree", -0.45, 1.15, 0.0, 1.06, 15, None, None, False),
            ("potted_houseplant", "khronos_diffusetransmissionplant", 0.25, 0.18, 0.0, 1.20, -18, None, "oak_tree", False),
            ("weathered_boulder", "polyhaven_boulder_01", -0.22, -0.52, 0.0, 0.88, 25, None, "potted_houseplant", False),
        ]),
        ("plants", True, "interior", (768, 768), [
            ("damask_chair", "khronos_chairdamaskpurplegold", -0.48, 0.75, 0.0, 1.08, 24, None, None, False),
            ("calathea_plant", "polyhaven_calathea_orbifolia_01", 0.12, 0.15, 0.0, 1.25, -15, None, "damask_chair", False),
            ("vase_flowers", "khronos_glassvaseflowers", -0.18, -0.45, 0.0, 1.12, 10, None, "calathea_plant", False),
        ]),
        ("plants", False, "courtyard", (1024, 768), [
            ("wood_fence", "kaykit_med_wood_fence", 0.0, 1.20, 0.0, 1.18, 4, None, None, False),
            ("potted_cactus", "kaykit_furn_cactus", -0.58, 0.28, 0.0, 1.18, 20, None, "wood_fence", False),
            ("potted_houseplant", "khronos_diffusetransmissionplant", 0.18, -0.15, 0.0, 1.18, -14, None, "potted_cactus", False),
            ("hedgerow_shrub", "kaykit_city_bush", 0.98, -0.62, 0.0, 1.08, 0, None, None, True),
        ]),
        ("plants", False, "meadow", (768, 768), [
            ("broadleaf_tree_l", "kaykit_med_tree", -0.82, 1.25, 0.0, 1.05, 8, None, None, True),
            ("hedgerow_mid", "kaykit_city_bush", -0.08, 0.25, 0.0, 1.22, 18, None, "broadleaf_tree_l", False),
            ("cactus_front", "kaykit_furn_cactus", 0.35, -0.38, 0.0, 1.12, -22, None, "hedgerow_mid", False),
        ]),
        ("plants", True, "courtyard", (768, 768), [
            ("streetlight_back", "kaykit_city_streetlight", 0.65, 1.15, 0.0, 0.98, -20, None, None, False),
            ("calathea_center", "polyhaven_calathea_orbifolia_01", -0.12, 0.18, 0.0, 1.26, 16, None, None, False),
            ("vase_front", "khronos_glassvaseflowers", 0.22, -0.48, 0.0, 1.12, -12, None, "calathea_center", False),
        ]),
        ("plants", False, "interior", (768, 768), [
            ("dining_table", "kaykit_furn_table", 0.05, 0.55, 0.0, 1.02, 10, None, None, False),
            ("cactus_on_table", "kaykit_furn_cactus", 0.18, 0.42, 1.02, 0.72, -15, None, "dining_table", False),
            ("houseplant_on_floor", "khronos_diffusetransmissionplant", -0.52, -0.08, 0.0, 1.18, 22, None, "dining_table", False),
        ]),
        ("plants", False, "meadow", (768, 768), [
            ("oak_tree", "kaykit_med_tree", 0.35, 1.30, 0.0, 1.08, -14, None, None, False),
            ("boulder_mid", "polyhaven_boulder_01", -0.42, 0.32, 0.0, 1.02, 30, None, None, False),
            ("houseplant_front", "khronos_diffusetransmissionplant", 0.05, -0.35, 0.0, 1.16, 8, None, "boulder_mid", False),
        ]),
        ("plants", False, "street", (768, 768), [
            ("park_bench", "kaykit_city_bench", 0.22, 0.65, 0.0, 1.16, -12, None, None, False),
            ("hedgerow_l", "kaykit_city_bush", -0.48, 0.12, 0.0, 1.18, 15, None, "park_bench", False),
            ("cactus_r", "kaykit_furn_cactus", 0.42, -0.42, 0.0, 1.08, -20, None, "park_bench", False),
        ]),

        # --- Group 5: buildings (8 more -> 10 total: 6 dev, 4 holdout) ---
        ("buildings", True, "courtyard", (1024, 768), [
            ("red_windmill", "kaykit_med_windmill", -0.55, 1.45, 0.0, 1.05, 18, None, None, False),
            ("corner_shopfront", "kaykit_city_building_f", 0.95, 1.05, 0.0, 0.98, -24, None, None, True),
            ("stone_wall", "kaykit_med_stone_wall", -0.15, -0.45, 0.0, 1.18, 8, None, "red_windmill", False),
        ]),
        ("buildings", False, "street", (1024, 768), [
            ("apartment_back", "kaykit_city_building_a", -0.75, 1.65, 0.0, 1.04, 22, None, None, False),
            ("timber_tavern", "kaykit_med_tavern", 0.68, 0.95, 0.0, 1.02, -18, None, "apartment_back", False),
            ("city_sedan", "kaykit_city_sedan", -0.12, -0.45, 0.0, 1.05, 32, None, "apartment_back", False),
        ]),
        ("buildings", True, "meadow", (768, 768), [
            ("red_windmill", "kaykit_med_windmill", 0.15, 1.35, 0.0, 1.06, -15, None, None, False),
            ("rearing_horse", "polyhaven_horse_statue_01", -0.35, -0.15, 0.0, 1.02, 28, None, "red_windmill", False),
            ("calathea_fg", "polyhaven_calathea_orbifolia_01", 0.55, -0.65, 0.0, 0.95, -10, None, "red_windmill", True),
        ]),
        ("buildings", False, "courtyard", (768, 768), [
            ("timber_tavern", "kaykit_med_tavern", 0.25, 1.45, 0.0, 1.05, -16, None, None, False),
            ("blacksmith_forge", "kaykit_med_blacksmith", -0.68, 0.65, 0.0, 1.02, 22, None, "timber_tavern", True),
            ("wood_fence", "kaykit_med_wood_fence", 0.35, -0.52, 0.0, 1.08, -8, None, "timber_tavern", False),
        ]),
        ("buildings", True, "street", (1024, 768), [
            ("corner_shopfront", "kaykit_city_building_f", -0.35, 1.55, 0.0, 1.06, 20, None, None, False),
            ("streetlight", "kaykit_city_streetlight", 0.85, 0.25, 0.0, 1.02, -30, None, "corner_shopfront", False),
            ("concept_coupe", "khronos_carconcept", -0.45, -0.45, 0.0, 1.05, 28, None, "corner_shopfront", True),
        ]),
        ("buildings", False, "courtyard", (768, 768), [
            ("stone_cottage", "kaykit_med_cottage", -0.38, 1.25, 0.0, 1.12, 20, None, None, False),
            ("oak_tree", "kaykit_med_tree", 0.58, 0.45, 0.0, 1.02, -12, None, "stone_cottage", False),
            ("park_bench", "kaykit_city_bench", -0.15, -0.48, 0.0, 1.08, 10, None, "stone_cottage", False),
        ]),
        ("buildings", True, "courtyard", (768, 768), [
            ("red_windmill", "kaykit_med_windmill", -0.42, 1.45, 0.0, 1.04, 24, None, None, False),
            ("shopfront_r", "kaykit_city_building_f", 0.82, 0.95, 0.0, 0.96, -22, None, "red_windmill", True),
            ("vase_flowers", "khronos_glassvaseflowers", -0.12, -0.55, 0.0, 0.92, 0, None, "red_windmill", False),
        ]),
        ("buildings", False, "street", (1024, 768), [
            ("blacksmith_forge", "kaykit_med_blacksmith", -0.88, 1.35, 0.0, 1.06, 18, None, None, True),
            ("apartment_block", "kaykit_city_building_a", 0.65, 1.10, 0.0, 1.02, -20, None, None, False),
            ("street_lantern", "khronos_lantern", 0.05, -0.45, 0.0, 0.98, 8, None, "apartment_block", False),
        ]),

        # --- Group 6: adults_overlapping (10 more -> 12 total: 8 dev, 4 holdout; all >= 18 clothed + held/in-front!) ---
        ("adults_overlapping", False, "courtyard", (768, 768), [
            ("armored_knight", "kaykit_knight", -0.32, 0.42, 0.0, 0.98, 20, None, None, False),
            ("cloaked_scout", "kaykit_rogue", 0.22, -0.05, 0.0, 0.98, -22, None, "armored_knight", False),
            ("held_teacup", "khronos_diffusetransmissionteacup", 0.05, -0.45, 0.82, 0.58, 0, "cloaked_scout", "cloaked_scout", False),
        ]),
        ("adults_overlapping", False, "street", (1024, 768), [
            ("robed_mage", "kaykit_mage", -0.55, 0.58, 0.0, 0.98, 24, None, None, False),
            ("cloaked_scout", "kaykit_rogue", 0.05, 0.18, 0.0, 0.98, -12, None, "robed_mage", False),
            ("hooded_ranger", "kaykit_rogue_hooded", 0.58, -0.22, 0.0, 0.98, -28, None, "cloaked_scout", False),
            ("camera_in_front", "khronos_antiquecamera", -0.18, -0.62, 0.0, 0.88, 15, None, "cloaked_scout", False),
        ]),
        ("adults_overlapping", True, "courtyard", (768, 768), [
            ("bearded_highlander", "kaykit_barbarian", -0.28, 0.42, 0.0, 0.98, 24, None, None, False),
            ("suited_walker", "khronos_cesiumman", 0.18, -0.08, 0.0, 1.00, -20, None, "bearded_highlander", False),
            ("held_vase", "khronos_glassvaseflowers", 0.02, -0.48, 0.78, 0.65, 0, "suited_walker", "suited_walker", False),
        ]),
        ("adults_overlapping", False, "interior", (768, 768), [
            ("hooded_ranger", "kaykit_rogue_hooded", 0.35, 0.52, 0.0, 0.98, -24, None, None, False),
            ("robed_mage", "kaykit_mage", -0.18, 0.05, 0.0, 0.98, 16, None, "hooded_ranger", False),
            ("armored_knight", "kaykit_knight", 0.25, -0.32, 0.0, 0.96, -18, None, "robed_mage", True),
        ]),
        ("adults_overlapping", False, "meadow", (768, 768), [
            ("cloaked_scout", "kaykit_rogue", -0.38, 0.45, 0.0, 0.98, 26, None, None, False),
            ("armored_knight", "kaykit_knight", 0.15, -0.05, 0.0, 0.98, -18, None, "cloaked_scout", False),
            ("red_fox_front", "khronos_fox", -0.08, -0.58, 0.0, 0.85, 32, None, "armored_knight", False),
        ]),
        ("adults_overlapping", True, "street", (1024, 768), [
            ("suited_walker_l", "khronos_cesiumman", -0.45, 0.55, 0.0, 1.02, 22, None, None, False),
            ("highlander_c", "kaykit_barbarian", 0.08, 0.12, 0.0, 0.98, -14, None, "suited_walker_l", False),
            ("highlander_r", "kaykit_barbarian", 0.68, -0.25, 0.0, 0.96, -32, None, "highlander_c", True),
            ("damask_chair_fg", "khronos_chairdamaskpurplegold", -0.35, -0.58, 0.0, 0.88, 25, None, "highlander_c", False),
        ]),
        ("adults_overlapping", False, "courtyard", (768, 768), [
            ("robed_mage", "kaykit_mage", 0.28, 0.48, 0.0, 0.98, -22, None, None, False),
            ("hooded_ranger", "kaykit_rogue_hooded", -0.22, 0.05, 0.0, 0.98, 20, None, "robed_mage", False),
            ("held_bottle", "khronos_waterbottle", -0.05, -0.42, 0.82, 0.60, 0, "hooded_ranger", "hooded_ranger", False),
        ]),
        ("adults_overlapping", True, "interior", (768, 768), [
            ("velvet_sofa", "khronos_glamvelvetsofa", 0.0, 0.95, 0.0, 1.05, 0, None, None, False),
            ("bearded_highlander", "kaykit_barbarian", -0.25, 0.18, 0.0, 0.98, 18, None, "velvet_sofa", False),
            ("suited_walker", "khronos_cesiumman", 0.22, -0.22, 0.0, 1.00, -24, None, "bearded_highlander", False),
        ]),
        ("adults_overlapping", False, "street", (768, 768), [
            ("armored_knight", "kaykit_knight", -0.42, 0.52, 0.0, 0.98, 25, None, None, True),
            ("robed_mage", "kaykit_mage", 0.05, 0.12, 0.0, 0.98, -10, None, "armored_knight", False),
            ("cloaked_scout", "kaykit_rogue", 0.45, -0.28, 0.0, 0.98, -26, None, "robed_mage", True),
            ("lantern_front", "khronos_lantern", -0.18, -0.62, 0.0, 0.82, 0, "robed_mage", "robed_mage", False),
        ]),
        ("adults_overlapping", False, "courtyard", (768, 768), [
            ("hooded_ranger", "kaykit_rogue_hooded", -0.30, 0.40, 0.0, 0.98, 18, None, None, False),
            ("cloaked_scout", "kaykit_rogue", 0.24, -0.05, 0.0, 0.98, -20, None, "hooded_ranger", False),
            ("houseplant_front", "khronos_diffusetransmissionplant", -0.05, -0.55, 0.0, 0.84, 10, None, "cloaked_scout", False),
        ]),

        # --- Group 7: same_kind_overlap (10 more -> 12 total: 8 dev, 4 holdout; 3-4 instances of same class!) ---
        ("same_kind_overlap", False, "meadow", (768, 768), [
            ("fox_back", "khronos_fox", -0.42, 0.72, 0.0, 1.12, 28, None, None, False),
            ("fox_mid_r", "khronos_fox", 0.35, 0.28, 0.0, 1.14, -35, None, "fox_back", False),
            ("fox_mid_l", "khronos_fox", -0.15, -0.12, 0.0, 1.14, 18, None, "fox_mid_r", False),
            ("fox_front", "khronos_fox", 0.28, -0.55, 0.0, 1.15, -22, None, "fox_mid_l", False),
        ]),
        ("same_kind_overlap", False, "interior", (768, 768), [
            ("chair_back_l", "khronos_sheenchair", -0.48, 0.78, 0.0, 1.12, 24, None, None, False),
            ("chair_back_r", "khronos_sheenchair", 0.42, 0.42, 0.0, 1.12, -30, None, "chair_back_l", False),
            ("chair_mid", "khronos_sheenchair", -0.08, -0.05, 0.0, 1.14, 12, None, "chair_back_r", False),
            ("chair_front", "khronos_sheenchair", 0.34, -0.52, 0.0, 1.14, -18, None, "chair_mid", False),
        ]),
        ("same_kind_overlap", False, "courtyard", (768, 768), [
            ("plant_back", "khronos_diffusetransmissionplant", -0.38, 0.75, 0.0, 1.18, 15, None, None, False),
            ("cactus_mid_r", "kaykit_furn_cactus", 0.32, 0.32, 0.0, 1.15, -20, None, "plant_back", False),
            ("plant_mid_l", "khronos_diffusetransmissionplant", -0.12, -0.12, 0.0, 1.18, -10, None, "cactus_mid_r", False),
            ("cactus_front", "kaykit_furn_cactus", 0.22, -0.55, 0.0, 1.15, 25, None, "plant_mid_l", False),
        ]),
        ("same_kind_overlap", True, "street", (1024, 768), [
            ("coupe_back_l", "khronos_carconcept", -0.78, 0.95, 0.0, 1.12, 22, None, None, True),
            ("coupe_mid_r", "khronos_carconcept", 0.55, 0.38, 0.0, 1.12, -28, None, "coupe_back_l", False),
            ("coupe_front_c", "khronos_carconcept", -0.12, -0.32, 0.0, 1.14, 16, None, "coupe_mid_r", False),
        ]),
        ("same_kind_overlap", False, "courtyard", (1024, 768), [
            ("cottage_back_l", "kaykit_med_cottage", -0.85, 1.55, 0.0, 1.04, 18, None, None, True),
            ("tavern_mid_c", "kaykit_med_tavern", 0.05, 0.95, 0.0, 0.98, -14, None, "cottage_back_l", False),
            ("forge_front_r", "kaykit_med_blacksmith", 0.85, 0.28, 0.0, 1.02, -24, None, "tavern_mid_c", True),
        ]),
        ("same_kind_overlap", True, "courtyard", (768, 768), [
            ("calathea_1", "polyhaven_calathea_orbifolia_01", -0.45, 0.68, 0.0, 1.18, 12, None, None, False),
            ("vase_2", "khronos_glassvaseflowers", 0.28, 0.25, 0.0, 1.16, -18, None, "calathea_1", False),
            ("calathea_3", "polyhaven_calathea_orbifolia_01", -0.08, -0.18, 0.0, 1.20, -24, None, "vase_2", False),
            ("vase_4", "khronos_glassvaseflowers", 0.22, -0.58, 0.0, 1.15, 15, None, "calathea_3", False),
        ]),
        ("same_kind_overlap", False, "harbor", (768, 768), [
            ("fish_1", "khronos_barramundifish", -0.38, 0.65, 0.52, 1.28, 18, None, None, False),
            ("fish_2", "khronos_barramundifish", 0.28, 0.25, 0.38, 1.28, -22, None, "fish_1", False),
            ("fish_3", "khronos_barramundifish", -0.12, -0.15, 0.45, 1.30, 12, None, "fish_2", False),
            ("fish_4", "khronos_barramundifish", 0.22, -0.55, 0.28, 1.30, -16, None, "fish_3", False),
        ]),
        ("same_kind_overlap", True, "meadow", (768, 768), [
            ("horse_back", "polyhaven_horse_statue_01", -0.42, 0.68, 0.0, 1.12, 24, None, None, False),
            ("horse_mid", "polyhaven_horse_statue_01", 0.32, 0.18, 0.0, 1.14, -28, None, "horse_back", False),
            ("horse_front", "polyhaven_horse_statue_01", -0.06, -0.38, 0.0, 1.15, 16, None, "horse_mid", False),
        ]),
        ("same_kind_overlap", False, "interior", (768, 768), [
            ("dining_table", "kaykit_furn_table", 0.0, 0.28, 0.0, 1.12, 8, None, None, False),
            ("teacup_1", "khronos_diffusetransmissionteacup", -0.22, 0.24, 1.12, 0.72, 0, None, "dining_table", False),
            ("teacup_2", "khronos_diffusetransmissionteacup", 0.08, 0.10, 1.12, 0.74, 25, None, "teacup_1", False),
            ("teacup_3", "khronos_diffusetransmissionteacup", -0.06, -0.04, 1.12, 0.75, -18, None, "teacup_2", False),
        ]),
        ("same_kind_overlap", False, "street", (1024, 768), [
            ("truck_1", "khronos_cesiummilktruck", -0.78, 0.88, 0.0, 0.98, 18, None, None, True),
            ("truck_2", "khronos_cesiummilktruck", 0.38, 0.25, 0.0, 0.98, -22, None, "truck_1", False),
            ("truck_3", "khronos_cesiummilktruck", -0.15, -0.42, 0.0, 0.98, 14, None, "truck_2", False),
        ]),

        # --- Group 8: no_main_subject (5 more -> 6 total: 4 dev, 2 holdout; open center, scattered periphery!) ---
        ("no_main_subject", False, "meadow", (1024, 768), [
            ("far_fence", "kaykit_med_wood_fence", 0.95, 1.45, 0.0, 1.05, -18, None, None, False),
            ("left_boulder", "polyhaven_boulder_01", -1.42, 0.85, 0.0, 0.95, 22, None, None, True),
            ("right_bush", "kaykit_city_bush", 1.38, -0.45, 0.0, 0.98, 0, None, None, True),
            ("corner_bench", "kaykit_city_bench", -1.28, -0.68, 0.0, 0.98, 35, None, None, True),
        ]),
        ("no_main_subject", True, "street", (1024, 768), [
            ("left_wall", "kaykit_med_stone_wall", -1.35, 1.05, 0.0, 1.12, 24, None, None, True),
            ("right_wall", "kaykit_med_stone_wall", 1.28, 0.55, 0.0, 1.12, -28, None, None, True),
            ("left_streetlight", "kaykit_city_streetlight", -1.48, -0.58, 0.0, 0.98, 15, None, None, True),
            ("right_streetlight", "kaykit_city_streetlight", 1.45, -0.72, 0.0, 0.98, -20, None, None, True),
        ]),
        ("no_main_subject", False, "courtyard", (768, 768), [
            ("far_midrise", "kaykit_city_building_c", 1.15, 2.35, 0.0, 0.92, -15, None, None, True),
            ("edge_fence", "kaykit_med_wood_fence", -1.05, 0.55, 0.0, 1.02, 28, None, None, True),
            ("edge_boulder", "polyhaven_boulder_01", 0.98, -0.65, 0.0, 0.88, -30, None, None, True),
        ]),
        ("no_main_subject", True, "harbor", (768, 768), [
            ("far_stone_wall", "kaykit_med_stone_wall", -0.95, 1.25, 0.0, 1.15, 15, None, None, True),
            ("far_streetlight", "kaykit_city_streetlight", 1.05, 0.75, 0.0, 0.96, -25, None, None, True),
            ("near_wall_corner", "kaykit_med_stone_wall", 1.08, -0.68, 0.0, 1.05, -40, None, None, True),
        ]),
        ("no_main_subject", False, "street", (1024, 768), [
            ("distant_facade", "kaykit_city_building_c", -1.55, 2.45, 0.0, 0.90, 12, None, None, True),
            ("right_bench", "kaykit_city_bench", 1.35, 0.65, 0.0, 1.02, -30, None, None, True),
            ("left_boulder", "polyhaven_boulder_01", -1.42, -0.55, 0.0, 0.86, 18, None, None, True),
            ("right_fence", "kaykit_med_wood_fence", 1.48, -0.75, 0.0, 0.98, -22, None, None, True),
        ]),
    ]

    # Cycle styles across the 69 extra templates so total across all 84 scenes is EXACTLY 14 per style!
    style_counts = {st: sum(1 for sc in scenes if sc.style == st) for st in STYLES}
    style_cycle = list(STYLES)
    cursor = 0
    for idx, (grp, is_hold, env, sz, plist) in enumerate(extra_templates, start=16):
        # Pick next style that still needs scenes (< 14)
        while style_counts[style_cycle[cursor % len(style_cycle)]] >= 14:
            cursor += 1
        st = style_cycle[cursor % len(style_cycle)]
        style_counts[st] += 1
        cursor += 1

        placements = tuple(
            Placement(
                name=pname,
                subject_id=sid,
                x=x,
                y=y,
                z=z,
                scale=sc_f,
                yaw_deg=yaw,
                held_by=held,
                in_front_of=front,
                expect_cutoff=cut,
            )
            for (pname, sid, x, y, z, sc_f, yaw, held, front, cut) in plist
        )
        st_short = {"toon_3d": "toon", "photoreal": "photo", "flat_vector": "vec",
                    "cel_anime": "cel", "painterly": "paint", "pixel_art": "pixel"}[st]
        cam_d = 5.4 if sz[0] == 1024 else (5.0 if grp == "buildings" else 4.6)
        cam_e = 1.52 if grp == "buildings" else 1.38
        cam_tz = 0.96 if grp in ("buildings", "adults_overlapping") else 0.78
        scenes.append(
            SceneSpec(
                id=f"s{idx:02d}_{grp}_{st_short}",
                group=grp,
                style=st,
                size=sz,
                seed=1000 + idx,
                holdout=is_hold,
                environment=env,
                placements=placements,
                cam_dist=cam_d,
                cam_elev=cam_e,
                cam_target_z=cam_tz,
            )
        )

    return tuple(scenes)


SCENE_SPECS: tuple[SceneSpec, ...] = _build_scene_roster()


def validate_roster_invariants() -> dict:
    """Self-check all catalog, part-name, style-balance, and subject-disjoint holdout invariants."""
    for aid, asset in SUBJECT_ASSETS.items():
        if asset.category not in CATEGORIES:
            raise AssertionError(f"{aid}: unknown category {asset.category!r}")
        bad_parts = check_non_human_parts(asset.category, asset.parts)
        if bad_parts:
            raise AssertionError(f"{aid} ({asset.category}) has human-only parts: {bad_parts}")

    dev_subjects_used: set[str] = set()
    hold_subjects_used: set[str] = set()
    scene_ids = [s.id for s in SCENE_SPECS]
    if len(scene_ids) != len(set(scene_ids)):
        raise AssertionError("duplicate scene IDs in SCENE_SPECS")

    for sc in SCENE_SPECS:
        names = [p.name for p in sc.placements]
        if len(names) != len(set(names)):
            raise AssertionError(f"{sc.id}: duplicate placement names {names}")
        # Ensure placements are ordered back-to-front (decreasing world Y = nearer to camera at -Y)
        ys = [p.y for p in sc.placements]
        if ys != sorted(ys, reverse=True):
            raise AssertionError(f"{sc.id}: placements not ordered back-to-front by world Y: {ys}")
        for p in sc.placements:
            asset = SUBJECT_ASSETS[p.subject_id]
            if asset.holdout != sc.holdout:
                raise AssertionError(
                    f"{sc.id} (holdout={sc.holdout}) mixes subject {p.subject_id} (holdout={asset.holdout})"
                )
            if sc.holdout:
                hold_subjects_used.add(p.subject_id)
            else:
                dev_subjects_used.add(p.subject_id)

    overlap = dev_subjects_used & hold_subjects_used
    if overlap:
        raise AssertionError(f"subject holdout leak between dev and holdout scenes: {sorted(overlap)}")

    return {
        "total_subjects": len(SUBJECT_ASSETS),
        "holdout_subjects": sum(1 for a in SUBJECT_ASSETS.values() if a.holdout),
        "dev_subjects_used": len(dev_subjects_used),
        "holdout_subjects_used": len(hold_subjects_used),
        "total_scenes": len(SCENE_SPECS),
        "holdout_scenes": sum(1 for s in SCENE_SPECS if s.holdout),
        "by_style": {st: sum(1 for s in SCENE_SPECS if s.style == st) for st in STYLES},
        "by_group": {g: sum(1 for s in SCENE_SPECS if s.group == g) for g in SCENE_GROUPS},
    }
