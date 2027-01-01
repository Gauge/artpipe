import * as T from '/three/three.module.min.js'
import { GLTFLoader } from '/three/GLTFLoader.js'
import { MeshoptDecoder } from '/three/meshopt_decoder.module.js'

const manager = new T.LoadingManager()
manager.setURLModifier(url => {
  if (/^(blob:|data:)/.test(url)) return url
  throw new Error('Export this model with its data embedded. External dependencies are unavailable.')
})
const gltf = new GLTFLoader(manager).setMeshoptDecoder(MeshoptDecoder)
const loaders = {
  obj: async data => {
    const { OBJLoader } = await import('/three/OBJLoader.js')
    return new OBJLoader().parse(new TextDecoder().decode(data))
  },
  stl: async data => {
    const { STLLoader } = await import('/three/STLLoader.js')
    return mesh(new STLLoader().parse(data))
  },
  ply: async data => {
    const { PLYLoader } = await import('/three/PLYLoader.js')
    const geometry = new PLYLoader().parse(data)
    const header = new TextDecoder().decode(data.slice(0, 64 * 1024)).split('end_header', 1)[0]
    if (/^element\s+face\s+[1-9]\d*\s*$/m.test(header)) return mesh(geometry)
    return new T.Points(geometry, new T.PointsMaterial({ color: geometry.hasAttribute('color') ? 0xffffff : 0x90a6ad,
      vertexColors: geometry.hasAttribute('color'), size: 2.5, sizeAttenuation: false }))
  },
}

function mesh(geometry) {
  if (!geometry.getAttribute('normal') && geometry.getAttribute('position')) geometry.computeVertexNormals()
  return new T.Mesh(geometry, new T.MeshStandardMaterial({
    color: geometry.hasAttribute('color') ? 0xffffff : 0x90a6ad,
    vertexColors: geometry.hasAttribute('color'), roughness: 0.66,
  }))
}

function surface(source, look) {
  const clippingPlanes = source.clippingPlanes
  const options = { side: source.side, clippingPlanes }
  if (look === 'normal') return new T.MeshNormalMaterial({ ...options,
    normalMap: source.normalMap || null, bumpMap: source.bumpMap || null,
    ...(source.normalScale ? { normalScale: source.normalScale } : {}),
    flatShading: Boolean(source.flatShading),
  })
  if (look === 'clay') return new T.MeshStandardMaterial({ ...options, color: 0xb5a897, roughness: 0.85,
    flatShading: Boolean(source.flatShading) })
  if (look === 'color') return new T.MeshBasicMaterial({ ...options, color: source.color || 0xffffff,
    map: source.map || null, vertexColors: source.vertexColors, toneMapped: false,
    alphaMap: source.alphaMap || null, alphaTest: source.alphaTest,
    opacity: source.opacity, transparent: source.transparent })
  const metal = look === 'metal'
  const factor = (metal ? source.metalness : source.roughness) ?? (metal ? 0 : 1)
  const map = (metal ? source.metalnessMap : source.roughnessMap) || null
  const material = new T.MeshBasicMaterial({ ...options, color: new T.Color(factor, factor, factor), map, toneMapped: false })
  if (map) {
    material.customProgramCacheKey = () => look
    material.onBeforeCompile = shader => {
      const channel = metal ? 'b' : 'g'
      shader.fragmentShader = shader.fragmentShader.replace('#include <map_fragment>',
        `diffuseColor.rgb *= texture2D(map, vMapUv).${channel};`)
    }
  }
  return material
}

function partRoot(node, root) {
  if (node === root) return root
  let part = node
  while (part.parent && part.parent !== root && !part.parent.isMesh && part.parent.children.length === 1) {
    part = part.parent
  }
  const group = part.parent
  if (group && group !== root && !group.isMesh && group.name && group.children.length > 1 &&
      group.children.every(child => child.isMesh && (child.name === group.name || child.name.startsWith(`${group.name}_`)))) {
    return group
  }
  return part
}

function sizeLabel(width, height) {
  return `${width.toLocaleString()} × ${height.toLocaleString()}`
}

export class Model {
  constructor(root, clips, entry) {
    this.entry = entry
    this.root = root
    this.clips = clips
    this.scene = new T.Scene()
    this.scene.add(root)
    root.updateMatrixWorld(true)
    this.bounds = new T.Box3().setFromObject(root)
    if (this.bounds.isEmpty() || ![...this.bounds.min, ...this.bounds.max].every(Number.isFinite)) {
      throw new Error('No usable geometry was found in the file.')
    }
    this.sphere = this.bounds.getBoundingSphere(new T.Sphere())
    this.sphere.radius = Math.max(this.sphere.radius, 1e-8)
    this.meshes = []
    this.sources = new Set()
    this.textures = new Set()
    const groups = new Map()
    let triangles = 0
    root.traverse(node => {
      if (!node.isMesh && !node.isPoints && !node.isLine) return
      const geometry = node.geometry
      if (!geometry?.getAttribute('position')?.count) return
      const materials = [node.material].flat()
      this.meshes.push({ node, materials: node.material })
      for (const material of materials) {
        if (!material) continue
        this.sources.add(material)
        for (const value of Object.values(material)) if (value?.isTexture) this.textures.add(value)
      }
      if (node.isMesh) {
        triangles += Math.floor((geometry.index?.count ?? geometry.getAttribute('position').count) / 3) * (node.count ?? 1)
        node.castShadow = node.receiveShadow = true
      }
      const part = partRoot(node, root)
      if (!groups.has(part)) groups.set(part, [])
      groups.get(part).push(node)
    })
    if (!groups.size) throw new Error('This file contains no model geometry.')
    this.triangles = triangles
    this.parts = [...groups].map(([node, meshes], i) => this.makePart(node, meshes, i))
    this.sectionPlane = new T.Plane()
    this.section = false
    this.plane = new T.Mesh(new T.PlaneGeometry(1, 1), new T.ShadowMaterial({ opacity: 0.25 }))
    this.plane.rotation.x = -Math.PI / 2
    this.plane.position.copy(this.sphere.center)
    this.plane.position.y = this.bounds.min.y - this.sphere.radius * 0.004
    this.plane.scale.setScalar(this.sphere.radius * 24)
    this.plane.receiveShadow = true
    this.key = new T.DirectionalLight(0xfff4e4, 2.2)
    this.key.target.position.copy(this.sphere.center)
    this.key.shadow.mapSize.set(1024, 1024)
    this.key.shadow.bias = -0.0004
    this.key.shadow.normalBias = this.sphere.radius * 0.007
    this.key.shadow.autoUpdate = false
    const limit = this.sphere.radius * 3
    Object.assign(this.key.shadow.camera, { left: -limit, right: limit, top: limit, bottom: -limit,
      near: this.sphere.radius * 0.1, far: this.sphere.radius * 12 })
    this.key.shadow.camera.updateProjectionMatrix()
    this.fill = new T.HemisphereLight(0xe7f2ff, 0x61676b, 1.65)
    this.highlight = new T.Box3Helper(new T.Box3(), 0x19cabb)
    this.highlight.visible = false
    this.highlight.material.depthTest = false
    this.highlight.renderOrder = 9
    this.scene.add(this.plane, this.key, this.key.target, this.fill, this.highlight)
    this.variants = new Map()
    this.wire = new T.MeshBasicMaterial({ color: 0x142c36, wireframe: true,
      transparent: true, opacity: 0.48, depthWrite: false, toneMapped: false })
    this.mixer = clips.length ? new T.AnimationMixer(root) : null
    this.measurement = new T.Group()
    this.scene.add(this.measurement)
    this.points = []
  }

  makePart(node, meshes, index) {
    const bounds = new T.Box3().setFromObject(node)
    const offset = bounds.getCenter(new T.Vector3()).sub(this.sphere.center)
    if (offset.lengthSq() < this.sphere.radius ** 2 * 1e-6 && this.meshes.length > 1) {
      const axis = index * 2.399963
      offset.set(Math.cos(axis), 0.5, Math.sin(axis)).multiplyScalar(this.sphere.radius * 0.32)
    }
    let carrier
    if (node !== this.root) {
      const parent = node.parent
      carrier = new T.Group()
      offset.applyMatrix3(new T.Matrix3().setFromMatrix4(parent.matrixWorld).invert())
      parent.add(carrier)
      carrier.add(node)
    }
    return { node, meshes, offset, carrier, name: node.name || `Part ${index + 1}`, visible: true }
  }

  setParts(hidden, amount, picked) {
    this.parts.forEach((part, i) => {
      part.visible = !hidden.has(i)
      part.node.visible = part.visible
      part.carrier?.position.copy(part.offset).multiplyScalar(amount * 0.9)
    })
    this.key.shadow.needsUpdate = true
    this.highlightPart(picked)
  }

  highlightPart(picked) {
    this.picked = picked
    const part = this.parts[picked]
    this.highlight.visible = Boolean(part?.visible)
    if (this.highlight.visible) {
      this.scene.updateMatrixWorld(true)
      this.highlight.box.setFromObject(part.node)
    }
  }

  setLight(room, environments, angle, shadow) {
    this.scene.environment = environments(room)
    this.key.intensity = room === 'outdoor' ? 1.2 : 2.2
    this.fill.intensity = room === 'outdoor' ? 2.5 : 1.65
    const r = this.sphere.radius
    this.key.position.set(Math.sin(angle) * r * 3, r * 4.25, Math.cos(angle) * r * 3).add(this.sphere.center)
    this.key.castShadow = this.plane.visible = shadow
    this.key.shadow.needsUpdate = shadow
  }

  setSection(on, axis, amount) {
    this.section = on
    this.sectionPlane.normal.set(0, 0, 0)
    this.sectionPlane.normal[axis] = -1
    this.sectionPlane.constant = T.MathUtils.lerp(this.bounds.min[axis], this.bounds.max[axis], amount)
    const planes = on ? [this.sectionPlane] : null
    for (const material of [this.wire, ...this.sources, ...[...this.variants.values()].flatMap(items => [...items.values()])]) {
      material.clippingPlanes = planes
      material.clipShadows = on
    }
    this.key.shadow.needsUpdate = true
  }

  setLook(look) {
    this.look = look
    if (['finished', 'wire', 'uv'].includes(look)) {
      for (const { node, materials } of this.meshes) node.material = materials
      return
    }
    if (!this.variants.has(look)) {
      this.variants.set(look, new Map([...this.sources].map(source => [source, surface(source, look)])))
    }
    const replacements = this.variants.get(look)
    for (const { node, materials } of this.meshes) {
      if (!node.isMesh) continue
      node.material = Array.isArray(materials) ? materials.map(item => replacements.get(item)) : replacements.get(materials)
    }
  }

  render(renderer, camera) {
    renderer.render(this.scene, camera)
    if (this.look !== 'wire') return
    const elements = [this.plane, this.highlight, this.measurement]
    const visibility = elements.map(node => node.visible)
    for (const node of elements) node.visible = false
    const overlay = this.meshes.filter(({ node }) => node.isMesh)
    for (const { node } of overlay) node.material = this.wire
    renderer.render(this.scene, camera)
    for (const { node, materials } of overlay) node.material = materials
    elements.forEach((node, i) => { node.visible = visibility[i] })
  }

  facts() {
    const size = this.bounds.getSize(new T.Vector3()).toArray().map(formatNumber).join(' × ')
    const textures = [...this.textures].filter(({ image }) => image?.width && image?.height)
      .map(({ image }) => sizeLabel(image.width, image.height))
    const counts = new Map()
    for (const value of textures) counts.set(value, (counts.get(value) || 0) + 1)
    return [
      ['Triangles', this.triangles.toLocaleString()], ['Parts', this.parts.length], ['Materials', this.sources.size],
      ['Textures', textures.length ? [...counts].map(([size, n]) => `${n} at ${size}`).join(', ') : 'None'],
      ['Size (X × Y × Z)', `${size} ${this.unit}`],
      ...(this.entry.bytes ? [['File size', `${this.entry.bytes.toLocaleString()} bytes`]] : []),
      ...(this.entry.openEdges != null ? [['Open edges (recorded check)', this.entry.openEdges.toLocaleString()]] : []),
    ]
  }

  get unit() { return (this.entry.format || 'glb') === 'glb' ? 'm' : 'file units' }

  hit(raycaster) {
    const visible = this.parts.filter(part => part.visible).flatMap(part => part.meshes)
    return raycaster.intersectObjects(visible, false).find(hit =>
      !this.section || this.sectionPlane.distanceToPoint(hit.point) >= -this.sphere.radius * 1e-7)
  }

  mark(hit) {
    if (this.points.length === 2) this.clearMeasurement()
    const { point } = hit
    this.points.push(point)
    const dot = new T.Mesh(new T.SphereGeometry(this.sphere.radius * 0.014, 10, 6),
      new T.MeshBasicMaterial({ color: 0x23ddc6, depthTest: false, toneMapped: false }))
    dot.position.copy(point)
    dot.renderOrder = 12
    this.measurement.add(dot)
    if (this.points.length === 1) return 'Pick the second point.'
    const line = new T.Line(new T.BufferGeometry().setFromPoints(this.points),
      new T.LineBasicMaterial({ color: 0x23ddc6, depthTest: false, toneMapped: false }))
    line.renderOrder = 12
    this.measurement.add(line)
    return `${formatNumber(this.points[0].distanceTo(point))} ${this.unit}`
  }

  clearMeasurement() {
    dispose(this.measurement)
    this.measurement.clear()
    this.points = []
  }

  motion(index) {
    this.mixer.stopAllAction()
    this.action = this.mixer.clipAction(this.clips[index])
    this.action.reset().play().paused = true
    this.mixer.update(0)
  }

  dispose() {
    this.mixer?.stopAllAction()
    this.mixer?.uncacheRoot(this.root)
    for (const { node, materials } of this.meshes) node.material = materials
    dispose(this.scene)
    for (const variants of this.variants.values()) for (const material of variants.values()) material.dispose()
    this.key.shadow.dispose()
    this.wire.dispose()
  }
}

export function formatNumber(value) {
  return Number(value.toPrecision(5)).toLocaleString(undefined, { maximumSignificantDigits: 5 })
}

export async function openModel(url, entry) {
  const response = await fetch(url)
  if (!response.ok) throw new Error(await response.text())
  const data = await response.arrayBuffer()
  entry.bytes = data.byteLength
  let root, clips
  const format = entry.format || 'glb'
  if (format === 'glb') {
    if (data.byteLength < 12 || new DataView(data).getUint32(0, true) !== 0x46546c67) {
      throw new Error('This file is not a valid binary glTF model.')
    }
    const value = await gltf.parseAsync(data, '')
    root = value.scene
    clips = value.animations
  } else {
    if (!loaders[format]) throw new Error(`Unsupported format ${format}.`)
    root = await loaders[format](data)
    clips = []
  }
  try {
    return new Model(root, clips, entry)
  } catch (error) {
    dispose(root)
    throw error
  }
}

export function dispose(root) {
  const resources = new Set()
  root.traverse(node => {
    if (node.skeleton) resources.add(node.skeleton)
    if (node.geometry) resources.add(node.geometry)
    for (const material of [node.material].flat().filter(Boolean)) {
      resources.add(material)
      for (const value of Object.values(material)) if (value?.isTexture) resources.add(value)
    }
  })
  for (const item of resources) item.dispose()
  // GLTFLoader may decode texture images into ImageBitmaps independently of a WebGL upload.
  const images = new Set([...resources].filter(item => item.isTexture).map(item => item.image))
  for (const image of images) if (typeof ImageBitmap !== 'undefined' && image instanceof ImageBitmap) image.close()
}

const rooms = {
  studio: { wall: 0x777c85, lights: [[0, 4.9, 0, 6, 4, 6], [-4.9, 1, 2, 4, 3, 3.1], [4.9, 0, -2, 2, 4, 4.1]] },
  soft: { wall: 0x9da0a6, lights: [[-4.9, 0, 1, 7, 7, 4], [0, 4.9, 0, 5, 5, 2.4]] },
  outdoor: { wall: 0xa0c4d7, lights: [[0, 4.9, 0, 9, 9, 2.8], [0, 0, -4.9, 9, 7, 1.4]] },
}

export function roomLighting(renderer) {
  let generator = new T.PMREMGenerator(renderer)
  const cache = new Map()
  function lighting(name) {
    if (!cache.has(name)) {
      const { wall, lights } = rooms[name]
      const room = new T.Scene()
      room.add(new T.Mesh(new T.BoxGeometry(10, 10, 10), new T.MeshBasicMaterial({ color: wall, side: T.BackSide })))
      for (const [x, y, z, width, height, intensity] of lights) {
        const lamp = new T.Mesh(new T.PlaneGeometry(width, height),
          new T.MeshBasicMaterial({ color: new T.Color(intensity, intensity, intensity), side: T.DoubleSide }))
        lamp.position.set(x, y, z)
        lamp.lookAt(0, 0, 0)
        room.add(lamp)
      }
      cache.set(name, generator.fromScene(room, 0.04))
      dispose(room)
    }
    return cache.get(name).texture
  }
  lighting.reset = () => {
    for (const target of cache.values()) target.dispose()
    cache.clear()
    generator.dispose()
    generator = new T.PMREMGenerator(renderer)
  }
  return lighting
}

export function uvLayout(model) {
  const scene = new T.Scene()
  const material = new T.MeshBasicMaterial({ color: 0x22bab1, side: T.DoubleSide, wireframe: true,
    transparent: true, opacity: 0.55, toneMapped: false, depthTest: false })
  const meshes = new Set(model.parts.filter(part => part.visible).flatMap(part => part.meshes))
  const diffuse = new Set()
  for (const { node, materials } of model.meshes) {
    if (!meshes.has(node) || !node.isMesh) continue
    const uv = node.geometry.getAttribute('uv')
    if (!uv) continue
    const geometry = new T.BufferGeometry()
    const values = new Float32Array(uv.count * 3)
    for (let i = 0; i < uv.count; i++) {
      values[i * 3] = uv.getX(i)
      values[i * 3 + 1] = uv.getY(i)
    }
    geometry.setAttribute('position', new T.BufferAttribute(values, 3))
    if (node.geometry.index) geometry.setIndex(node.geometry.index.clone())
    const sheet = new T.Mesh(geometry, material)
    sheet.renderOrder = 1
    scene.add(sheet)
    for (const source of [materials].flat()) if (source.map) diffuse.add(source.map)
  }
  const hasUVs = scene.children.length > 0
  const tile = new T.Mesh(new T.PlaneGeometry(1, 1), new T.MeshBasicMaterial({ color: 0x394950, toneMapped: false }))
  tile.position.set(0.5, 0.5, -0.01)
  if (diffuse.size === 1) {
    tile.material.color.set(0xffffff)
    tile.material.map = diffuse.values().next().value
  }
  scene.add(tile)
  return { scene, hasUVs, dispose: () => { tile.material.map = null; dispose(scene) } }
}
