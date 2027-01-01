"""Emission passes for materials imported from glTF."""


def glows(mat):
    """Whether the source shows light of its own on this material."""
    shader = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if not shader:
        return False
    color, strength = shader.inputs["Emission Color"], shader.inputs["Emission Strength"]
    return ((strength.is_linked or strength.default_value > 0)
            and (color.is_linked or max(color.default_value[:3]) > 0))


def emission_pass(mat, packing, glow=False):
    # Project unlit base color even for fully metallic surfaces. Reuse the
    # importer's factors, texture nodes and vertex colors without resampling UVs.
    tree = mat.node_tree
    shader = next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    unlit = next((n for n in tree.nodes if n.type == "EMISSION"), None)
    source = shader or unlit
    if not source:
        raise ValueError(f"Unsupported source material: {mat.name}")
    emit = tree.nodes.new("ShaderNodeEmission")
    surface = tree.get_output_node("ALL").inputs["Surface"]
    tree.links.new(emit.outputs[0], surface)

    def transfer(src, dst):
        if src.is_linked:
            tree.links.new(src.links[0].from_socket, dst)
        else:
            dst.default_value = src.default_value

    if glow:
        if glows(mat):
            transfer(shader.inputs["Emission Color"], emit.inputs["Color"])
            transfer(shader.inputs["Emission Strength"], emit.inputs["Strength"])
        else:
            emit.inputs["Color"].default_value = (0, 0, 0, 1)
    elif packing:
        rgb = tree.nodes.new("ShaderNodeCombineColor")
        rgb.inputs[0].default_value = 1.  # hit mask, replaced with low-mesh AO
        if shader:
            transfer(shader.inputs["Roughness"], rgb.inputs[1])
            transfer(shader.inputs["Metallic"], rgb.inputs[2])
        else:
            rgb.inputs[1].default_value = 1
        tree.links.new(rgb.outputs[0], emit.inputs["Color"])
    else:
        transfer(source.inputs["Base Color" if shader else "Color"], emit.inputs["Color"])


def original(mat, reach):
    """Switch a copied glTF material between its original surface and delivery passes."""
    tree = mat.node_tree
    output = tree.get_output_node("ALL").inputs["Surface"]
    prepared = {"normal": output.links[0].from_socket}

    def show(what):
        if what not in prepared:
            if what in ("color", "marked", "emissive"):
                emission_pass(mat, packing=what == "marked", glow=what == "emissive")
                prepared[what] = output.links[0].from_socket
            else:
                occlusion = next((n.inputs["Occlusion"].links[0].from_socket for n in tree.nodes
                                  if n.type == "GROUP" and n.node_tree.name.startswith("glTF Material Output")
                                  and "Occlusion" in n.inputs and n.inputs["Occlusion"].is_linked), None)
                if occlusion is None:
                    ambient = tree.nodes.new("ShaderNodeAmbientOcclusion")
                    ambient.samples = 8
                    ambient.inputs["Distance"].default_value = reach
                    occlusion = ambient.outputs["AO"]
                packed = tree.nodes.new("ShaderNodeCombineColor")
                tree.links.new(occlusion, packed.inputs[0])
                packed.inputs[1].default_value = 1.
                emit = tree.nodes.new("ShaderNodeEmission")
                tree.links.new(packed.outputs[0], emit.inputs["Color"])
                prepared[what] = emit.outputs[0]
        tree.links.new(prepared[what], output)

    return {"material": mat, "show": show, "glow": glows(mat)}
