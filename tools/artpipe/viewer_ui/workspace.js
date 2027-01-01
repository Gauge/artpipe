import * as T from '/three/three.module.min.js'
import { OrbitControls } from '/three/OrbitControls.js'
import { frame, keyboard, registeredCamera, viewRect } from './camera.js'
import { openModel, roomLighting, uvLayout } from './scene.js'

const el = id => document.getElementById(id)
const stage = el('stage')
const status = el('status')
const modelChoice = el('model')
const compareChoice = el('compare')
const look = el('look')
const view = el('view')
const overlay = el('overlay')
const base = location.pathname.replace(/\/$/, '')
const incoming = new URLSearchParams(location.hash.slice(1))
const signed = /^-?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i

function announce(message = '') {
  status.textContent = message
  status.hidden = !message
}

function pressed(id, value) {
  if (value != null) el(id).setAttribute('aria-pressed', String(value))
  return el(id).getAttribute('aria-pressed') === 'true'
}

function exactIndex(value, total) {
  if (!/^\d+$/.test(value ?? '')) return 0
  return Math.min(Number(value), total - 1)
}

function vector(text) {
  const values = text?.split(',') || []
  return values.length === 3 && values.every(value => signed.test(value) && Number.isFinite(Number(value)))
    ? new T.Vector3().fromArray(values.map(Number)) : null
}

async function start() {
  const response = await fetch(`${base}/selection`)
  if (!response.ok) throw new Error(await response.text())
  const { models: entries, references = [] } = await response.json()
  const renderer = new T.WebGLRenderer({ antialias: true })
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5))
  renderer.autoClear = false
  renderer.toneMapping = T.ACESFilmicToneMapping
  renderer.shadowMap.enabled = true
  renderer.shadowMap.type = T.PCFSoftShadowMap
  renderer.localClippingEnabled = true
  const canvas = renderer.domElement
  canvas.tabIndex = 0
  canvas.setAttribute('aria-label', 'Interactive model canvas')
  stage.prepend(canvas)
  const camera = new T.PerspectiveCamera(36, 1, 0.01, 100)
  const controls = new OrbitControls(camera, canvas)
  const environments = roomLighting(renderer)
  const raycaster = new T.Raycaster()
  const dark = matchMedia('(prefers-color-scheme: dark)')
  const measureOutput = el('distance')
  let current, comparison, registered, selectedPart, layouts = [], capture
  let hidden = new Set()
  let pending = false
  let graphicsLost = false
  let width = 1, height = 1
  let animationFrame = 0, previousTime = 0

  function theme() {
    const preference = el('theme').value
    const mode = preference === 'system' ? (dark.matches ? 'dark' : 'light') : preference
    document.documentElement.dataset.theme = mode
    draw()
  }

  function draw() {
    if (graphicsLost) return
    const background = el('background').value
    renderer.setClearColor(background === 'auto' ?
      getComputedStyle(document.documentElement).getPropertyValue('--stage').trim() : background)
    renderer.setScissorTest(false)
    renderer.setViewport(0, 0, width, height)
    renderer.clear()
    if (!current) return
    const models = comparison ? [current, comparison] : [current]
    const span = width / models.length
    renderer.setScissorTest(true)
    models.forEach((model, i) => {
      const x = span * i
      let area = { x: 0, y: 0, width: span, height }
      let lens = camera
      if (look.value === 'uv' && layouts[i]) {
        area = viewRect(span, height, 1)
        lens = new T.OrthographicCamera(-0.04, 1.04, 1.04, -0.04, 0.1, 10)
        lens.position.z = 1
      } else if (registered) {
        area = viewRect(span, height, registered.aspect)
        lens = registered.camera
      }
      renderer.setViewport(x + area.x, area.y, area.width, area.height)
      renderer.setScissor(x, 0, span, height)
      if (look.value === 'uv' && layouts[i]) renderer.render(layouts[i].scene, lens)
      else model.render(renderer, lens)
    })
    renderer.setScissorTest(false)
  }

  function drawOnFrame(time) {
    animationFrame = 0
    const delta = previousTime ? Math.min((time - previousTime) / 1000, 0.1) : 0
    previousTime = time
    if (controls.autoRotate) controls.update(delta)
    if (current?.action && !current.action.paused) {
      current.mixer.update(delta)
      current.key.shadow.needsUpdate = true
      current.highlightPart(selectedPart)
    }
    draw()
    schedule()
  }

  function schedule() {
    if (graphicsLost || animationFrame) return
    if (controls.autoRotate || current?.action && !current.action.paused) {
      animationFrame = requestAnimationFrame(drawOnFrame)
    } else {
      previousTime = 0
    }
  }

  function resize() {
    width = Math.max(stage.clientWidth, 1)
    height = Math.max(stage.clientHeight, 1)
    camera.aspect = width / (comparison ? 2 : 1) / height
    camera.updateProjectionMatrix()
    renderer.setSize(width, height, false)
    draw()
  }

  function leaveReference() {
    if (!registered) return
    registered = undefined
    el('blend').value = '0'
    el('blend').disabled = true
    overlay.hidden = true
  }

  function setView(direction = 'home') {
    if (!current) return
    leaveReference()
    const bounds = current.bounds.clone()
    if (comparison) bounds.union(comparison.bounds)
    frame(camera, controls, bounds, direction)
    view.value = direction
    draw()
  }

  function writeLink() {
    if (!current || pending) return
    const parameters = new URLSearchParams({ model: modelChoice.value, view: view.value })
    if (comparison) parameters.set('compare', compareChoice.value)
    if (look.value !== 'finished') parameters.set('surface', look.value)
    if (el('explode').value !== '0') parameters.set('apart', el('explode').value)
    if (hidden.size) parameters.set('hide', [...hidden].join(','))
    if (view.value === 'custom') {
      parameters.set('eye', camera.position.toArray().map(n => n.toPrecision(9)).join(','))
      parameters.set('target', controls.target.toArray().map(n => n.toPrecision(9)).join(','))
    }
    if (registered) {
      parameters.set('reference', el('reference').value)
      parameters.set('blend', el('blend').value)
    }
    const hash = `#${parameters}`
    if (hash !== location.hash) history.replaceState(null, '', hash)
  }

  function updateLighting() {
    const direction = T.MathUtils.degToRad(Number(el('light-angle').value))
    renderer.toneMappingExposure = Number(el('brightness').value) / 100
    for (const model of [current, comparison]) {
      model?.setLight(el('room').value, environments, direction, el('shadow').checked)
    }
    draw()
  }

  function section() {
    for (const model of [current, comparison]) {
      model?.setSection(el('section').checked, el('axis').value, Number(el('cut').value) / 100)
    }
    draw()
  }

  function updateLook() {
    for (const layout of layouts) layout.dispose()
    layouts = []
    if (look.value === 'uv') {
      leaveReference()
      layouts = [current, comparison].filter(Boolean).map(uvLayout)
      announce(layouts.some(layout => !layout.hasUVs) ? 'No UV coordinates on one or more visible models.' : '')
    } else {
      announce()
    }
    for (const model of [current, comparison]) model?.setLook(look.value)
    draw()
    writeLink()
  }

  function showFacts() {
    el('facts').replaceChildren(...current.facts().flatMap(([label, value]) => {
      const term = document.createElement('dt')
      const data = document.createElement('dd')
      term.textContent = label
      data.textContent = value
      return [term, data]
    }))
  }

  function updateParts() {
    if (!current) return
    const amount = Number(el('explode').value)
    el('explode-value').value = `${amount}%`
    current.setParts(hidden, amount / 100, selectedPart)
    for (const [i, row] of [...el('parts').children].entries()) {
      row.children[0].checked = !hidden.has(i)
      row.children[1].setAttribute('aria-pressed', String(selectedPart === i))
      const soloed = current.parts.length > 1 && !hidden.has(i) && hidden.size === current.parts.length - 1
      row.children[2].setAttribute('aria-pressed', String(soloed))
    }
    if (look.value === 'uv') updateLook()
    else draw()
    writeLink()
  }

  function listParts() {
    el('parts').replaceChildren(...current.parts.map((part, i) => {
      const item = document.createElement('li')
      const visible = document.createElement('input')
      visible.type = 'checkbox'
      visible.setAttribute('aria-label', `Show ${part.name}`)
      visible.onchange = () => {
        if (visible.checked) hidden.delete(i)
        else hidden.add(i)
        updateParts()
      }
      const highlight = document.createElement('button')
      highlight.type = 'button'
      highlight.textContent = part.name
      highlight.title = `Highlight ${part.name}`
      highlight.onclick = () => {
        selectedPart = selectedPart === i ? undefined : i
        updateParts()
      }
      const solo = document.createElement('button')
      solo.type = 'button'
      solo.textContent = 'Solo'
      solo.disabled = current.parts.length < 2
      solo.setAttribute('aria-label', `Solo ${part.name}`)
      solo.onclick = () => {
        const alone = solo.getAttribute('aria-pressed') === 'true'
        hidden = new Set(alone ? [] : current.parts.map((_, n) => n).filter(n => n !== i))
        selectedPart = alone ? undefined : i
        updateParts()
      }
      item.append(visible, highlight, solo)
      return item
    }))
    updateParts()
  }

  function setAnimation() {
    const select = el('clip')
    select.replaceChildren(...current.clips.map(({ name }, i) => new Option(name || `Movement ${i + 1}`, i)))
    el('animations').hidden = !current.clips.length
    pressed('play', false)
    el('play').textContent = 'Play'
    if (current.clips.length) current.motion(0)
  }

  function updateReference() {
    leaveReference()
    const entry = references[Number(el('reference').value)]
    if (!entry) return
    const url = `${base}/${entry.src}`
    el('reference-preview').src = url
    el('reference-preview').alt = entry.name
    overlay.src = url
    overlay.alt = entry.name
    el('reference-camera').disabled = !entry.camera || Boolean(comparison) || !current
    draw()
    writeLink()
  }

  function matchReference() {
    const entry = references[Number(el('reference').value)]
    if (!entry?.camera || !current || comparison) return
    if (look.value === 'uv') {
      look.value = 'finished'
      updateLook()
    }
    controls.autoRotate = false
    pressed('spin', false)
    const lens = registeredCamera(entry.camera, current.bounds)
    if (!lens) return announce('The reference camera could not be read.')
    const [w, h] = entry.camera.size
    registered = { camera: lens, aspect: w / h }
    el('blend').disabled = false
    blend()
  }

  function blend() {
    const opacity = registered ? Number(el('blend').value) / 100 : 0
    overlay.hidden = opacity === 0
    overlay.style.opacity = String(opacity)
    draw()
    writeLink()
  }

  function restoreView() {
    const direction = incoming.get('view')
    const eye = vector(incoming.get('eye'))
    const target = vector(incoming.get('target'))
    if ([...view.options].some(option => option.value === direction)) setView(direction)
    if (direction === 'custom' && eye && target && eye.distanceToSquared(target) > 0) {
      camera.position.copy(eye)
      controls.target.copy(target)
      controls.update()
      view.value = 'custom'
    }
    if (incoming.has('reference') && references.length && !comparison) {
      el('reference').value = String(exactIndex(incoming.get('reference'), references.length))
      updateReference()
      el('blend').value = incoming.get('blend') || '0'
      matchReference()
    }
  }

  async function show({ initial = false, comparisonOnly = false } = {}) {
    if (pending) return
    pending = true
    modelChoice.disabled = compareChoice.disabled = el('save').disabled = el('share').disabled = true
    announce('Loading model…')
    const entry = entries[Number(modelChoice.value)]
    const compare = compareChoice.value === '' ? null : entries[Number(compareChoice.value)]
    let problem = ''
    try {
      leaveReference()
      // Load sequentially so both large parse buffers do not peak at once.
      if (!comparisonOnly) {
        for (const layout of layouts) layout.dispose()
        layouts = []
        current?.dispose()
        current = undefined
        current = await openModel(`${base}/${entry.src}`, entry)
        hidden = new Set(initial && incoming.get('hide') ? incoming.get('hide').split(',').map(Number)
          .filter(i => Number.isInteger(i) && i >= 0 && i < current.parts.length) : [])
        selectedPart = undefined
        el('explode').value = initial ? incoming.get('apart') || '0' : '0'
        measureOutput.value = 'Pick two points on the model.'
        showFacts()
        setAnimation()
        listParts()
      }
      if (comparison?.entry !== compare) {
        comparison?.dispose()
        comparison = undefined
        if (compare) {
          try {
            comparison = await openModel(`${base}/${compare.src}`, compare)
          } catch (error) {
            compareChoice.value = ''
            problem = `Could not show ${compare.name}. ${error.message}`
          }
        }
      }
      el('labels').hidden = !comparison
      el('label-a').textContent = entry.name
      el('label-b').textContent = compare?.name || ''
      resize()
      updateLighting()
      section()
      updateLook()
      setView('home')
      updateReference()
      if (initial) restoreView()
    } catch (error) {
      problem = `Could not show ${entry.name}. ${error.message}`
      comparison?.dispose()
      comparison = undefined
      el('labels').hidden = true
      el('parts').replaceChildren()
      el('facts').replaceChildren()
      el('animations').hidden = true
      draw()
    } finally {
      pending = false
      if (renderer.getContext().isContextLost()) loseGraphics()
      modelChoice.disabled = false
      compareChoice.disabled = !current || entries.length < 2
      el('save').disabled = !current || graphicsLost
      el('share').disabled = !current
      if (problem && !graphicsLost) announce(problem)
      writeLink()
      schedule()
      document.body.dataset.ready = current && !graphicsLost ? 'true' : 'error'
    }
  }

  canvas.addEventListener('pointerdown', event => {
    if (event.isPrimary && event.button === 0) capture = [event.clientX, event.clientY]
  })
  function pick(x, y) {
    raycaster.setFromCamera(new T.Vector2(x * 2 - 1, 1 - y * 2), registered?.camera || camera)
    const hit = current.hit(raycaster)
    if (!hit) return
    if (pressed('measure')) {
      measureOutput.value = current.mark(hit)
      draw()
    } else {
      selectedPart = current.parts.findIndex(part => part.meshes.includes(hit.object))
      updateParts()
    }
  }
  canvas.addEventListener('pointerup', event => {
    if (!current || look.value === 'uv' || !capture || event.button !== 0) return
    const moved = Math.hypot(event.clientX - capture[0], event.clientY - capture[1])
    capture = null
    if (moved > 5) return
    const rect = canvas.getBoundingClientRect()
    const area = registered ? viewRect(rect.width, rect.height, registered.aspect) :
      { x: 0, y: 0, width: rect.width / (comparison ? 2 : 1), height: rect.height }
    const x = (event.clientX - rect.left - area.x) / area.width
    const y = (event.clientY - rect.top - area.y) / area.height
    if (x < 0 || x > 1 || y < 0 || y > 1) return
    pick(x, y)
  })
  canvas.addEventListener('pointercancel', () => { capture = null })
  function loseGraphics() {
    graphicsLost = true
    if (animationFrame) cancelAnimationFrame(animationFrame)
    animationFrame = 0
    previousTime = 0
    el('save').disabled = true
    el('graphics-recovery').hidden = false
    document.body.dataset.ready = 'error'
    announce()
    writeLink()
  }
  canvas.addEventListener('webglcontextlost', event => {
    event.preventDefault()
    loseGraphics()
  })
  canvas.addEventListener('webglcontextrestored', () => {
    if (!graphicsLost) return
    try {
      environments.reset()
      graphicsLost = false
      el('graphics-recovery').hidden = true
      el('save').disabled = !current || pending
      document.body.dataset.ready = current ? 'true' : 'error'
      updateLighting()
      schedule()
    } catch {
      loseGraphics()
    }
  })
  el('reload-viewer').onclick = () => { writeLink(); location.reload() }
  canvas.addEventListener('keydown', event => {
    if (!current) return
    if (event.key === 'Enter' && look.value !== 'uv') {
      event.preventDefault()
      pick(0.5, 0.5)
      return
    }
    keyboard(event, camera, controls, () => setView('home'))
    writeLink()
  })
  controls.addEventListener('change', () => {
    if (!pending && !controls.autoRotate) {
      view.value = 'custom'
      leaveReference()
    }
    if (!controls.autoRotate) draw()
  })
  controls.addEventListener('end', writeLink)
  new ResizeObserver(resize).observe(stage)
  dark.addEventListener('change', theme)

  for (const [i, entry] of entries.entries()) {
    modelChoice.add(new Option(entry.name, i))
    compareChoice.add(new Option(entry.name, i))
  }
  modelChoice.value = exactIndex(incoming.get('model'), entries.length)
  if (incoming.has('compare') && entries.length > 1) compareChoice.value = exactIndex(incoming.get('compare'), entries.length)
  if ([...look.options].some(option => option.value === incoming.get('surface'))) look.value = incoming.get('surface')
  el('references').hidden = !references.length
  for (const [i, entry] of references.entries()) el('reference').add(new Option(entry.name, i))

  modelChoice.onchange = () => {
    if (compareChoice.value === modelChoice.value) compareChoice.value = ''
    show()
  }
  compareChoice.onchange = () => {
    if (compareChoice.value === modelChoice.value) compareChoice.value = ''
    show({ comparisonOnly: true })
  }
  look.onchange = updateLook
  view.onchange = () => { setView(view.value); writeLink() }
  el('reset').onclick = () => { setView('home'); writeLink() }
  el('spin').onclick = () => {
    if (!current) return
    leaveReference()
    controls.autoRotate = pressed('spin', !controls.autoRotate)
    view.value = 'custom'
    writeLink()
    schedule()
  }
  el('explode').oninput = updateParts
  el('all-parts').onclick = () => { hidden.clear(); selectedPart = undefined; updateParts() }
  for (const id of ['room', 'brightness', 'light-angle', 'shadow']) el(id).oninput = updateLighting
  el('background').onchange = draw
  el('theme').onchange = theme
  for (const id of ['section', 'axis', 'cut']) el(id).oninput = section
  el('measure').onclick = () => {
    const measuring = pressed('measure', !pressed('measure'))
    if (measuring && look.value === 'uv') { look.value = 'finished'; updateLook() }
    if (measuring) canvas.focus()
  }
  el('clear-measure').onclick = () => {
    current?.clearMeasurement()
    measureOutput.value = 'Pick two points on the model.'
    draw()
  }
  el('reference').onchange = updateReference
  el('reference-camera').onclick = matchReference
  el('blend').oninput = blend
  el('clip').onchange = () => { setAnimationClip(Number(el('clip').value)) }
  el('rewind').onclick = () => { setAnimationClip(Number(el('clip').value)) }
  function setAnimationClip(index) {
    current.motion(index)
    pressed('play', false)
    el('play').textContent = 'Play'
    current.key.shadow.needsUpdate = true
    draw()
  }
  el('play').onclick = () => {
    if (!current?.action) return
    const playing = pressed('play', current.action.paused)
    current.action.paused = !playing
    el('play').textContent = playing ? 'Pause' : 'Play'
    schedule()
  }
  el('fullscreen').onclick = async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen()
      else await document.documentElement.requestFullscreen()
    } catch (error) { announce(`Could not change full screen. ${error.message}`) }
  }
  document.addEventListener('fullscreenchange', () => {
    el('fullscreen').textContent = document.fullscreenElement ? 'Exit full screen' : 'Full screen'
  })
  el('share').onclick = async () => {
    writeLink()
    try {
      await navigator.clipboard.writeText(location.href)
      announce('Link copied.')
    } catch {
      announce('Copy the current link from the address bar.')
    }
  }
  el('save').onclick = () => {
    draw()
    const image = document.createElement('canvas')
    image.width = canvas.width
    image.height = canvas.height
    const context = image.getContext('2d')
    context.drawImage(canvas, 0, 0)
    if (registered && !overlay.hidden && overlay.complete && overlay.naturalWidth) {
      const area = viewRect(image.width, image.height, registered.aspect)
      context.globalAlpha = Number(el('blend').value) / 100
      context.drawImage(overlay, area.x, area.y, area.width, area.height)
    }
    image.toBlob(blob => {
      if (!blob) return announce('Could not save the view.')
      const url = URL.createObjectURL(blob)
      const link = document.createElement('a')
      link.href = url
      link.download = `${current.entry.name.replace(/\.[^.]+$/, '')}-view.png`
      link.click()
      setTimeout(() => URL.revokeObjectURL(url), 1000)
    })
  }

  theme()
  await show({ initial: true })
}

start().catch(error => { announce(`Could not open the 3D viewer. ${error.message}`) })
