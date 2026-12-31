import * as T from './three/three.module.min.js'
import {GLTFLoader} from './three/GLTFLoader.js'
import {MeshoptDecoder} from './three/meshopt_decoder.module.js'
import {OrbitControls} from './three/OrbitControls.js'

export async function orbit(stage, url, control) {
  const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder)
  const glb = await loader.loadAsync(url)
  if (!stage.isConnected) return
  const renderer = new T.WebGLRenderer({antialias:true,alpha:true})
  renderer.setPixelRatio(Math.min(devicePixelRatio,2))
  renderer.domElement.className = 'orbit'
  stage.append(renderer.domElement)
  const scene = new T.Scene()
  const camera = new T.PerspectiveCamera(38,1,.01,1000)
  const controls = new OrbitControls(camera,renderer.domElement)
  scene.add(glb.scene,new T.HemisphereLight(0xffffff,0xb4c3df,2))
  const sun = new T.DirectionalLight(0xfff5dc,2.4)
  sun.position.set(4,7,5)
  scene.add(sun)
  const sphere = new T.Box3().setFromObject(glb.scene).getBoundingSphere(new T.Sphere())
  const r = Math.max(sphere.radius,0.0001)
  camera.near = r/1000
  camera.far = r*1000
  controls.target.copy(sphere.center)
  const draw = () => renderer.render(scene,camera)
  const resize = () => {
    const w = stage.clientWidth, h = stage.clientHeight
    if (!w || !h) return
    renderer.setSize(w,h,false)
    camera.aspect = w/h
    camera.updateProjectionMatrix()
    camera.position.set(.55,.33,1).normalize().multiplyScalar(3.3*r/Math.min(1,w/h)).add(sphere.center)
    controls.update()
    draw()
  }
  const observer = new ResizeObserver(resize)
  observer.observe(stage)
  controls.addEventListener('change',draw)
  resize()
  if (glb.animations.length) {
    const mixer = new T.AnimationMixer(glb.scene)
    mixer.clipAction(glb.animations[0]).play()
    const clock = new T.Clock()
    control.toggle = () => { mixer.timeScale = mixer.timeScale ? 0 : 1 }
    renderer.setAnimationLoop(() => { mixer.update(clock.getDelta()); draw() })
  }
  control.stop = () => {
    observer.disconnect()
    controls.dispose()
    renderer.setAnimationLoop(null)
    scene.traverse(node => {
      node.geometry?.dispose()
      for (const mat of [node.material].flat().filter(Boolean)) {
        for (const map of Object.values(mat)) if (map?.isTexture) map.dispose()
        mat.dispose()
      }
    })
    renderer.dispose()
    renderer.forceContextLoss()
  }
}
