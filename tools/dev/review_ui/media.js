const url = id => '/media/' + id
const el = (parent, tag, text='', css='') => {
  const child = document.createElement(tag)
  child.textContent = text
  child.className = css
  parent.append(child)
  return child
}
async function get(src) {
  const res = await fetch(src)
  if (!res.ok) throw Error('Preview unavailable')
  return res
}

function zoom(bar, target) {
  for (const n of [0,1,2,4,8]) {
    el(bar,'button',n ? n + '×' : 'Fit').onclick = () => {
      target.classList.toggle('fit', !n)
      target.style.width = n ? (target.naturalWidth || target.width) * n + 'px' : ''
    }
  }
}

async function sheet(item, stage, bar, control) {
  const spec = await (await get('/animation/' + item.id)).json()
  const frames = spec.frames
  if (frames.length < 2) throw Error('No sequence')
  const pics = new Map()
  for (const frame of frames) {
    if (pics.has(frame.src)) continue
    const img = new Image()
    img.src = url(frame.src)
    pics.set(frame.src,img)
  }
  await Promise.all([...pics.values()].map(img => img.decode()))
  if (!stage.isConnected) return
  const canvas = el(stage,'canvas','','fit')
  canvas.width = spec.frame_w
  canvas.height = spec.frame_h
  const ctx = canvas.getContext('2d')
  const play = el(bar,'button','Pause')
  const step = el(bar,'button','Step')
  const info = el(bar,'span')
  zoom(bar,canvas)
  let playing = true, i = 0, due = performance.now()
  const total = frames.reduce((s,f) => s + Math.max(1,f.ms),0)
  const draw = () => {
    const f = frames[i], img = pics.get(f.src)
    ctx.clearRect(0,0,canvas.width,canvas.height)
    ctx.save()
    ctx.translate(f.ox || 0, f.oy || 0)
    if (f.rot) { ctx.translate(0, f.w); ctx.rotate(-Math.PI/2) }
    if (f.w) ctx.drawImage(img,f.x,f.y,f.w,f.h,0,0,f.w,f.h)
    else ctx.drawImage(img,0,0)
    ctx.restore()
    info.textContent = (i+1) + '/' + frames.length + ' · ' + (1000*frames.length/total).toFixed(1) + ' fps'
  }
  const set = state => {
    playing = state
    play.textContent = playing ? 'Pause' : 'Play'
    due = performance.now() + frames[i].ms
  }
  control.toggle = play.onclick = () => set(!playing)
  step.onclick = () => { set(false); i = (i+1)%frames.length; draw() }
  function tick(now) {
    if (!canvas.isConnected) return
    if (playing && now >= due) {
      due = Math.max(now - total, due)
      while (now >= due) { i = (i+1)%frames.length; due += Math.max(1,frames[i].ms) }
      draw()
    }
    requestAnimationFrame(tick)
  }
  set(true)
  draw()
  requestAnimationFrame(tick)
}

async function player(item, stage, bar, control) {
  const sound = item.type !== 'video'
  const wrap = sound ? el(stage,'div','','sound') : stage
  const canvas = sound && el(wrap,'canvas')
  const media = el(wrap,sound ? 'audio' : 'video')
  media.controls = true
  media.src = url(item.wav || item.id)
  media.onerror = () => {
    if (sound || media.src.includes('/video/')) return el(bar,'span','Cannot decode this file')
    const status = el(bar,'span','Preparing WebM preview…')
    media.src = '/video/' + item.id
    media.onloadeddata = () => { status.textContent = 'WebM preview' }
  }
  control.toggle = () => media.paused ? media.play() : media.pause()
  control.stop = () => { media.onerror = null; media.pause(); media.removeAttribute('src'); media.load() }
  const label = el(bar,'label')
  const check = el(label,'input')
  check.type = 'checkbox'
  check.onchange = () => media.loop = check.checked
  label.append(' Loop')
  if (!sound) return
  if (item.wav) el(wrap,'span','Rendered WAV')
  const bytes = await (await get(media.src)).arrayBuffer()
  const buffer = await new OfflineAudioContext(1,1,24000).decodeAudioData(bytes)
  const samples = buffer.getChannelData(0)
  canvas.width = 1000
  canvas.height = 230
  const ctx = canvas.getContext('2d')
  const peaks = []
  for (let x=0; x<500; x++) {
    let peak = 0
    for (let j=Math.floor(x*samples.length/500); j<(x+1)*samples.length/500; j++)
      peak = Math.max(peak, Math.abs(samples[j]))
    peaks.push(peak)
  }
  const max = Math.max(.01,...peaks)
  const draw = () => {
    ctx.clearRect(0,0,1000,230)
    peaks.forEach((p,x) => {
      const h = Math.max(1,p/max*110)
      ctx.fillStyle = x/500 <= media.currentTime/buffer.duration ? '#f1bc6e' : '#89d7b4'
      ctx.fillRect(x*2,115-h,1.5,2*h)
    })
  }
  draw()
  canvas.onclick = e => media.currentTime = e.offsetX / canvas.clientWidth * buffer.duration
  media.ontimeupdate = draw
}

async function read(item,stage,bar) {
  const content = await (await get(url(item.id))).text()
  const pre = el(stage,'pre')
  try {
    const obj = JSON.parse(content)
    const pretty = JSON.stringify(obj,null,2)
    const lines = obj?.lines || obj?.dialogue || obj
    const text = obj?.text || obj?.prompt || (Array.isArray(lines) && lines.map(row =>
      row?.text && [row.speaker,row.text].filter(Boolean).join('   ')).filter(Boolean).join('\n\n'))
    if (typeof text !== 'string' || !text) pre.textContent = pretty
    else {
      const toggle = el(bar,'button')
      toggle.onclick = () => {
        const reading = pre.classList.toggle('reading')
        pre.textContent = reading ? text : pretty
        toggle.textContent = reading ? 'JSON' : 'Read'
      }
      toggle.click()
    }
  } catch { pre.textContent = content }
}

export function show(parent,item,pinned) {
  const wrap = el(parent,'div','','stage')
  el(wrap,'div',(pinned ? 'Pinned · ' : '') + item.path,'caption')
  const stage = el(wrap,'div','','viewport')
  const bar = el(wrap,'div','','row')
  const control = {dispose() { control.stop?.(); wrap.remove() }}
  function image() {
    const img = el(stage,'img','','fit')
    img.src = url(item.id)
    img.onload = () => el(bar,'span',img.naturalWidth + ' × ' + img.naturalHeight)
    img.onerror = () => el(bar,'span','Could not decode image')
    zoom(bar,img)
  }
  async function start() {
    if (item.animation) {
      try {
        await sheet(item,stage,bar,control)
        if (item.sequence) return
        const original = el(bar,'button',item.type === 'image' ? 'Full sheet' : 'JSON')
        original.onclick = () => {
          stage.replaceChildren()
          bar.replaceChildren()
          if (item.type === 'image') image()
          else read(item,stage,bar)
          el(bar,'button','Animate').onclick = () => {
            stage.replaceChildren()
            bar.replaceChildren()
            start()
          }
        }
        return
      } catch { el(bar,'span','Timing or frames unavailable') }
    }
    if (item.type === 'image') image()
    else if (item.type === 'text') await read(item,stage,bar)
    else if (item.type === 'font') {
      const font = await new FontFace('example' + item.id, 'url(' + url(item.id) + ')').load()
      if (!stage.isConnected) return
      document.fonts.add(font)
      const sample = el(stage,'p','Aa Bb Cc\n0123456789','fontSample')
      sample.style.fontFamily = font.family
      control.stop = () => document.fonts.delete(font)
    } else if (item.type === 'model') {
      el(bar,'span','Drag to orbit · Scroll to zoom')
      const {orbit} = await import('./orbit.js')
      await orbit(stage,url(item.id),control)
    } else if (['audio','video'].includes(item.type) || item.wav) await player(item,stage,bar,control)
    else el(stage,'p',item.type === 'midi' ? 'No rendered WAV found' : 'Download the original to inspect this format')
  }
  start().catch(err => el(bar,'span',err.message))
  return control
}
