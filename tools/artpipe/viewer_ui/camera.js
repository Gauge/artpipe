import * as T from '/three/three.module.min.js'

const directions = {
  home: [0.82, 0.55, 1], front: [0, 0, 1], back: [0, 0, -1],
  left: [-1, 0, 0], right: [1, 0, 0], top: [0, 1, 0.0001], bottom: [0, -1, 0.0001],
}

export function viewRect(width, height, aspect) {
  const w = Math.min(width, height * aspect)
  const h = Math.min(height, width / aspect)
  return { x: (width - w) / 2, y: (height - h) / 2, width: w, height: h }
}

export function frame(camera, controls, box, view) {
  const { center, radius } = box.getBoundingSphere(new T.Sphere())
  const extent = Math.max(radius, 1e-8)
  const vertical = T.MathUtils.degToRad(camera.fov / 2)
  const halfFov = Math.min(vertical, Math.atan(Math.tan(vertical) * camera.aspect))
  const distance = extent / Math.sin(halfFov) * 1.12
  camera.near = extent * 0.001
  camera.far = distance + extent * 250
  controls.minDistance = Math.max(extent * 0.005, 1e-10)
  controls.maxDistance = extent * 150
  controls.target.copy(center)
  camera.position.fromArray(directions[view] || directions.home).normalize().multiplyScalar(distance).add(center)
  camera.updateProjectionMatrix()
  controls.update()
}

export function registeredCamera(spec, bounds) {
  if (!spec) return null
  const { size, scale, pixel, right, up, back, at, distance } = spec
  if (![size, pixel, right, up, back, at].every(Array.isArray) || ![...size, scale, ...pixel, ...right, ...up, ...back, ...at]
    .every(Number.isFinite) || scale <= 0 || Math.min(...size) <= 0) return null
  const axes = [right, up, back].map(values => new T.Vector3().fromArray(values))
  const target = new T.Vector3().fromArray(at)
  const corners = [bounds.min, bounds.max].map(point => point.distanceTo(target))
  const reach = Math.max(...corners, bounds.getSize(new T.Vector3()).length(), 1e-6)
  const left = -pixel[0] / scale
  const rightEdge = (size[0] - pixel[0]) / scale
  const top = pixel[1] / scale
  const bottom = (pixel[1] - size[1]) / scale
  const perspective = Number.isFinite(distance) && distance > 0
  const separation = perspective ? distance : reach * 3
  const near = Math.max(Math.min(reach / 1000, separation / 1000), 1e-8)
  const far = separation + reach * 5
  let camera
  if (perspective) {
    camera = new T.PerspectiveCamera(36, size[0] / size[1], near, far)
    const k = near / separation
    camera.projectionMatrix.makePerspective(left * k, rightEdge * k, top * k, bottom * k, near, far)
    camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert()
  } else {
    camera = new T.OrthographicCamera(left, rightEdge, top, bottom, near, far)
  }
  camera.position.copy(target).addScaledVector(axes[2], separation)
  camera.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(...axes))
  camera.updateMatrixWorld()
  return camera
}

export function keyboard(event, camera, controls, reset) {
  const key = event.key
  if (key === 'Home') {
    event.preventDefault()
    reset()
    return
  }
  if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', '+', '=', '-'].includes(key)) return
  event.preventDefault()
  const offset = camera.position.clone().sub(controls.target)
  const x = Number(key === 'ArrowRight') - Number(key === 'ArrowLeft')
  const y = Number(key === 'ArrowUp') - Number(key === 'ArrowDown')
  if (event.shiftKey && (x || y)) {
    const delta = new T.Vector3(x, y, 0).applyQuaternion(camera.quaternion).multiplyScalar(offset.length() * 0.045)
    controls.target.add(delta)
    camera.position.add(delta)
  } else {
    const orbit = new T.Spherical().setFromVector3(offset)
    orbit.theta += x * 0.12
    orbit.phi -= y * 0.12
    orbit.makeSafe()
    if (key === '+' || key === '=') orbit.radius *= 0.88
    if (key === '-') orbit.radius /= 0.88
    camera.position.copy(controls.target).add(offset.setFromSpherical(orbit))
  }
  controls.update()
}
