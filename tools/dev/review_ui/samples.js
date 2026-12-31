// Sample report: overview, one page per category, marks saved per reviewer.
const $ = id => document.getElementById(id)
const el = (tag, attrs = {}, ...kids) => {
  const node = Object.assign(document.createElement(tag), attrs)
  node.append(...kids.filter(k => k != null && k !== false && k !== undefined))
  return node
}
const names = {image: 'Pictures', edit: 'Edit and fix', layers: 'Layers', sprites: 'Sprites', '3d': '3D', rig: 'Rig and move', video: 'Video',
  voice: 'Voice', sound: 'Sounds', music: 'Music', delivery: 'Export', check: 'Checks'}
const words = {problem: 'problem', finding: 'automatic finding', limits: 'useful with limits', good: 'good', unmarked: 'not judged', 'not run': 'waiting to run'}
const query = new URLSearchParams(location.search)
let data
const link = (category, report = data.report) => `/samples?${new URLSearchParams({report, ...(category && {category})})}`

let who = 'owner'
try { who = localStorage.samplesReviewer || who } catch {}
$('reviewer').value = who
$('reviewer').onchange = () => {
  who = $('reviewer').value.trim() || 'owner'
  try { localStorage.samplesReviewer = who } catch {}
  render()
}

// One renderer draws all still views in turn: a phone allows only a few live 3D canvases.
let three, queue = Promise.resolve()
async function draw(url, box) {
  three ||= Promise.all([import('./three/three.module.min.js'), import('./three/GLTFLoader.js'), import('./three/meshopt_decoder.module.js')]).then(([T, {GLTFLoader}, {MeshoptDecoder}]) => {
    const renderer = new T.WebGLRenderer({antialias: true, alpha: true, preserveDrawingBuffer: true})
    renderer.setSize(420, 420, false)
    return {T, loader: new GLTFLoader().setMeshoptDecoder(MeshoptDecoder), renderer}
  })
  const {T, loader, renderer} = await three
  const glb = await loader.loadAsync(url)
  const scene = new T.Scene()
  const sun = new T.DirectionalLight(0xfff5dc, 2.4)
  scene.add(glb.scene, new T.HemisphereLight(0xffffff, 0xb4c3df, 2), sun, sun.target)
  glb.scene.updateMatrixWorld(true)
  const sphere = new T.Box3().setFromObject(glb.scene).getBoundingSphere(new T.Sphere())
  const r = Math.max(sphere.radius, 1e-4), camera = new T.PerspectiveCamera(30, 1, r / 100, r * 100)
  for (const [name, x, y, z] of [['front', 0, .15, 1], ['side', 1, .15, 0], ['back', -.5, .3, -1], ['above', .5, 1.4, .8]]) {
    camera.position.set(x, y, z).normalize().multiplyScalar(4.1 * r).add(sphere.center)
    camera.lookAt(sphere.center)
    sun.position.copy(camera.position).add(new T.Vector3(r, 2 * r, 0))
    sun.target.position.copy(sphere.center)
    renderer.render(scene, camera)
    box.append(el('img', {src: renderer.domElement.toDataURL('image/webp', .9), alt: name, title: name}))
  }
  scene.traverse(n => { n.geometry?.dispose(); for (const m of [n.material].flat().filter(Boolean)) m.dispose() })
}
const seen = new IntersectionObserver(rows => {
  for (const row of rows) if (row.isIntersecting) {
    seen.unobserve(row.target)
    queue = queue.then(() => draw(row.target.dataset.url, row.target)).catch(e => row.target.append(`Cannot show this model: ${e.message}`))
  }
}, {rootMargin: '300px'})

const control = {}
function closeZoom() {
  control.stop?.()
  control.stop = null
  $('stage').replaceChildren()
  $('zoom').close()
}
$('close').onclick = closeZoom
$('zoom').oncancel = e => { e.preventDefault(); closeZoom() }
function zoom(url) {
  $('stage').className = ''
  $('stage').replaceChildren(el('img', {src: url, alt: '', onclick: () => $('stage').classList.toggle('full')}))
  $('zoom').showModal()
}
async function turn(url) {
  $('stage').className = ''
  $('stage').replaceChildren()
  $('zoom').showModal()
  const {orbit} = await import('./orbit.js')
  await orbit($('stage'), url, control)
}

const src = (s, file) => `/samples/file/${data.report}/${s.id}/${file.split('/').map(encodeURIComponent).join('/')}`
function show(s, file, small) {
  const url = src(s, file), ext = file.split('.').pop().toLowerCase(), caption = el('figcaption', {}, el('a', {href: url, target: '_blank', textContent: file.replace(/^(in|out)\//, '')}))
  if (['png', 'jpg', 'jpeg', 'webp', 'gif', 'avif', 'svg'].includes(ext))
    return el('figure', {className: small ? 'small' : ''}, el('img', {src: url, loading: 'lazy', alt: '', onclick: () => zoom(url), onload: e => e.target.classList.toggle('pixels', e.target.naturalHeight < 200)}), caption)
  if (['mp4', 'webm'].includes(ext)) return el('figure', {}, el('video', {src: url, controls: true, loop: true, muted: true, playsInline: true, preload: 'metadata'}), caption)
  if (['wav', 'ogg', 'mp3', 'flac'].includes(ext)) return el('figure', {}, el('audio', {src: url, controls: true, preload: 'none'}), caption)
  if (ext === 'glb') {
    const box = el('div', {className: 'views', onclick: () => turn(url)})
    const live = () => { box.replaceChildren(); box.dataset.url = url; seen.observe(box) }
    if (s.views?.[file]) {  // the saved strip, or drawn here when there is none
      const strip = el('img', {src: src(s, s.views[file]), loading: 'lazy', alt: 'four views', className: 'strip'})
      strip.addEventListener('error', live)
      box.append(strip)
    } else live()
    return el('figure', {style: 'width:100%'}, box, caption)
  }
  if (['json', 'txt', 'vtt', 'srt', 'ttml'].includes(ext)) {
    const more = el('details', {}, el('summary', {textContent: file.replace(/^(in|out)\//, '')}))
    more.ontoggle = async () => {
      if (!more.open || more.children.length > 1) return
      const text = await (await fetch(url)).text()
      more.append(el('pre', {textContent: text.length > 20000 ? text.slice(0, 20000) + '\n… cut' : text}))
    }
    return more
  }
  return el('figure', {}, caption)
}

function files(s, list) {
  const media = el('div', {className: 'media'})
  list.slice(0, 8).forEach((f, i) => media.append(show(s, f, i > 3)))
  if (list.length > 8) {
    const more = el('button', {textContent: `${list.length - 8} more files`})
    more.onclick = () => more.replaceWith(...list.slice(8).map(f => show(s, f, true)))
    media.append(more)
  }
  return media
}

async function save(s, change, note) {
  const own = {mark: null, note: '', ...s.marks[who], ...change}
  $('status').textContent = 'Saving…'
  try {
    const r = await fetch('/samples/mark', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({report: data.report, sample: s.id, reviewer: who, mark: own.mark, note: own.note})})
    if (!r.ok) throw new Error(r.status)
    s.marks[who] = await r.json()
    $('status').textContent = 'Saved'
    return true
  } catch {
    $('status').textContent = 'Not saved, try again'
  }
}

let playing
function lead(s) {  // what the block did, drawn by the sample tool
  if (!s.lead) return null
  const url = src(s, s.lead.file), [wide, high] = s.lead.size
  const plays = (s.lead.sounds || []).filter(x => x.box).map(x => {  // on its waveform
    const sound = el('audio', {src: src(s, x.file), preload: 'none'}), b = el('button', {className: 'play', textContent: '▶ Play', title: x.say || 'Play'})
    b.style.left = `${(x.box[0] + 10) / wide * 100}%`
    b.style.top = `${(x.box[1] + 10) / high * 100}%`
    sound.onplay = () => { b.textContent = '■ Stop' }
    sound.onpause = () => { b.textContent = '▶ Play'; sound.currentTime = 0 }
    sound.onerror = () => { b.textContent = 'Cannot play' }
    b.onclick = () => {
      if (!sound.paused) return sound.pause()
      playing?.pause()
      playing = sound
      sound.play().catch(() => {})
    }
    return b
  })
  return el('div', {className: 'lead'},
    el('img', {src: url, width: wide, height: high, loading: 'lazy', alt: `${s.kind}: what went in and what came out`, onclick: () => zoom(url)}), ...plays)
}

function card(s) {
  const own = () => s.marks[who] || {}
  const box = el('section', {className: `item ${s.verdict}`, id: s.id})
  const text = [...new Set([...Object.values(s.inputs || {}).map(i => i.prompt || i.text), ...(s.steps || []).flatMap(t => [t.prompt, t.text])])].filter(t => typeof t === 'string')
  const input = Object.values(s.made).flatMap(m => m.files).concat(s.prepared)
  const left = el('div', {className: 'side'}, el('h3', {textContent: 'Input'}), input.length ? files(s, input) : null,
    ...text.map(t => el('p', {className: 'words', textContent: t})))
  const right = el('div', {className: 'side'}, el('h3', {textContent: 'Output'}), s.outputs.length ? files(s, s.outputs) : el('p', {textContent: 'Nothing to show.'}))
  const both = el('div', {className: `pair${input.length || text.length ? '' : ' solo'}`}, input.length || text.length ? left : null, right)
  const buttons = [['good', 'Good'], ['limits', 'Useful with limits'], ['problem', 'Problem']].map(([m, label]) => {
    const b = el('button', {textContent: label})
    b.dataset.m = m
    b.onclick = async () => { if (await save(s, {mark: own().mark === m ? null : m})) paint() }
    return b
  })
  const note = el('input', {placeholder: 'Note', value: own().note || '', maxLength: 4000, onchange: () => save(s, {note: note.value})})
  const paint = () => buttons.forEach(b => b.classList.toggle('on', own().mark === b.dataset.m))
  paint()
  const others = Object.values(s.marks).filter(m => m.reviewer !== who).map(m => `${m.reviewer}: ${words[m.mark] || ''} ${m.note}`).join(' · ')
  box.append(...[el('div', {className: 'top'}, el('b', {textContent: `${s.kind} ${s.index + 1} of ${s.number}`}),
      s.awkward && el('span', {textContent: `Hard case: ${s.awkward.replaceAll('_', ' ')}`, className: 'hard'}),
      el('span', {textContent: `seed ${s.seed}`}), s.version && el('span', {textContent: `version ${s.version}`}), s.seconds != null && el('span', {textContent: `${s.seconds} s${s.estimate ? ` (planned ${Math.round(s.estimate)} s)` : ''}${s.machine ? ` on the ${s.machine}` : ''}`}),
      s.gate && el('span', {textContent: `first-render gate: ${s.gate.accept ? 'accepted' : 'rejected'}`}),
      s.status !== 'done' ? el('span', {textContent: s.status}) : null),
    ...Object.entries(s.seen || {}).map(([id, kinds]) => el('div', {className: 'others',
      textContent: `Not a new 3D model: an earlier report showed ${id} in another size, with ${kinds.join(', ')}.`})),
    s.note ? el('div', {className: 'others', textContent: s.note}) : null,
    s.findings.length ? el('div', {className: 'found', textContent: s.findings.join('\n')}) : null,
    s.said ? el('p', {className: 'said', textContent: s.said}) : null,
    lead(s),
    s.lead ? el('details', {className: 'files'}, el('summary', {textContent: 'All files'}), both) : both,
    s.warnings?.length ? el('div', {className: 'others', textContent: `The block warns: ${s.warnings.join(' · ')}`}) : null,
    el('details', {}, el('summary', {textContent: 'Settings and command'}), el('pre', {textContent: s.replay}), el('pre', {textContent: JSON.stringify(s.steps, null, 1)}),
      s.manifest && el('p', {className: 'others', textContent: s.manifest})),
    el('div', {className: 'controls'}, ...buttons, note), others ? el('div', {className: 'others', textContent: others}) : null].filter(Boolean))
  return box
}

function overview() {
  const open = data.samples.filter(s => ['problem', 'finding'].includes(s.verdict))
  const count = {}
  for (const k of Object.values(data.kinds)) count[k.state] = (count[k.state] || 0) + 1
  const row = ([kind, k]) => el('tr', {}, el('td', {}, el('a', {href: `${link(k.category)}#${kind}`, textContent: kind})), el('td', {textContent: k.for || ''}), el('td', {textContent: names[k.category]}),
    el('td', {className: `s-${k.state}`, textContent: words[k.state] || ''}),
    el('td', {className: `s-${k.before?.state}`, textContent: k.before ? words[k.before.state] : data.pending ? '…' : 'first time'}),
    el('td', {textContent: Object.entries(k.verdicts || {}).map(([v, n]) => `${n} ${words[v]}`).join(', ')}))
  const head = (...t) => el('tr', {}, ...t.map(x => el('th', {textContent: x})))
  const missing = Object.entries(data.missing)
  return [el('p', {}, `${Object.keys(data.kinds).length} blocks, ${data.samples.length} samples. `,
      Object.entries(count).map(([v, n]) => `${n} ${words[v]}`).join(', ') + `. ${missing.length} without a sample.`),
    el('pre', {textContent: data.command}),
    data.waiting?.samples ? el('p', {}, `${data.waiting.samples} samples wait for the graphics card.`) : null,
    data.gate ? el('p', {className: 'others', textContent: `First-render gate: ${data.gate}`}) : null,
    el('h2', {textContent: `Open problems (${open.length})`}),
    el('table', {}, head('Sample', 'What', 'Run it again'), ...open.map(s => el('tr', {}, el('td', {}, el('a', {href: `${link(s.category)}#${s.id}`, textContent: s.id})),
      el('td', {textContent: [...Object.values(s.marks).map(m => m.note), ...s.findings].filter(Boolean).join(' · ').slice(0, 260)}), el('td', {}, el('code', {textContent: s.replay}))))),
    el('h2', {textContent: 'Blocks'}),
    el('table', {}, head('Block', 'What it is for', 'Category', 'This report', 'Report before', 'Samples'), ...Object.entries(data.kinds).sort((a, b) => a[1].category.localeCompare(b[1].category) || a[0].localeCompare(b[0])).map(row)),
    el('h2', {textContent: `No sample (${missing.length})`}),
    el('table', {}, ...missing.map(([k, why]) => el('tr', {}, el('td', {textContent: k}), el('td', {textContent: why}))))].filter(Boolean)
}

function page(category) {
  const kinds = [...new Set(data.samples.filter(s => s.category === category).map(s => s.kind))]
  return kinds.flatMap(kind => [el('h2', {id: kind, textContent: kind}), data.kinds[kind].for ? el('p', {className: 'for', textContent: data.kinds[kind].for}) : '',
    el('p', {className: 'look', textContent: `Check: ${data.kinds[kind].look_for}`}),
    ...data.samples.filter(s => s.kind === kind).sort((a, b) => a.index - b.index).map(card)])
}

function render() {
  const category = query.get('category')
  if (!data.reports.length) return $('main').replaceChildren('No sample report yet. Run: tools/dev/art-dev samples run')
  $('report').replaceChildren(...data.reports.map(r => el('option', {value: r, textContent: r, selected: r === data.report})))
  $('report').onchange = () => { location.href = link(category, $('report').value) }
  const open = c => data.samples.filter(s => s.category === c && ['problem', 'finding'].includes(s.verdict)).length
  const used = Object.keys(names).filter(c => data.samples.some(s => s.category === c))
  $('tabs').replaceChildren(el('a', {href: link(), className: category ? '' : 'on', textContent: 'Overview'}),
    ...used.map(c => el('a', {href: link(c), className: c === category ? 'on' : ''}, names[c], open(c) ? el('b', {textContent: ` ${open(c)}`}) : null)))
  $('main').replaceChildren(...(category ? page(category) : overview()))
  document.body.dataset.ready = category ? document.querySelectorAll('.item').length : data.samples.length
  if (location.hash) document.getElementById(decodeURIComponent(location.hash.slice(1)))?.scrollIntoView()
}

const load = () => fetch(`/samples/data?${new URLSearchParams(query.get('report') ? {report: query.get('report')} : {})}`, {cache: 'no-store'})
async function earlier() {  // the server reads earlier reports in the background, when the graphics card is free
  const answer = await load().catch(() => null), now = answer?.ok ? await answer.json() : null
  if (!now || now.pending) return setTimeout(earlier, 15000)
  data.pending = false
  for (const [kind, k] of Object.entries(data.kinds)) k.before = now.kinds[kind]?.before
  if (!query.get('category')) $('main').replaceChildren(...overview())
}
const answer = await load()
if (answer.ok) {
  data = await answer.json()
  document.querySelector('header a').hidden = data.only
  render()
  if (data.pending) setTimeout(earlier, 3000)
} else { $('main').textContent = 'This report could not be read.'; document.body.dataset.ready = 'failed' }
