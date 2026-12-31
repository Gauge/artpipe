import {show} from './media.js'
import {ownerQueue} from './queue.js'
import {noteEditor} from './notes.js'
import {clearCards, example, pair} from './showcase.js'
import {feedView} from './feed.js'

const $ = id => document.getElementById(id)
const dialog = document.querySelector('dialog')
const nav = document.querySelector('nav')
const make = (tag, text='', css='') => {
  const el = document.createElement(tag)
  el.textContent = text
  el.className = css
  return el
}
function button(text, click, css='') {
  const b = make('button', text, css)
  b.onclick = click
  return b
}
let mode = 'latest', shelf, archive, catalog, kind, current, pinned, visible, queue, media = []
let feedback = {}, quality = {}, writes = Promise.resolve(), pending = 0
let refreshTimer, archiveTimer
const notes = noteEditor(save, saveStatus)
const waiting = new Set()
const failed = new Set()
const filename = item => item.path.split('/').pop()
const reviewed = item => !!feedback[item.key || item.path] || item.human
const format = item => item.animation ? 'animation' : item.type
const count = items => items.reduce((n, i) => n + !!reviewed(i), 0)
const byKind = new Map()
const busy = () => dialog.open || notes.dirty || pending || failed.size || document.activeElement === $('kindNote') ||
  [...document.querySelectorAll('.preview audio, .preview video')].some(player => !player.paused)

async function request(url, body) {
  const res = await fetch(url, body ? {method:'POST', headers:{'Content-Type':'application/json'},
    body:JSON.stringify(body), keepalive:true} : {})
  if (!res.ok) throw Error('Request failed (' + res.status + ')')
  return res.json()
}

async function load() {
  clearTimeout(refreshTimer)
  try {
    if (busy()) return
    const data = await request('/showcase?' + (shelf?.version || ''))
    if (data.items && !busy()) {
      shelf = data
      feedback = data.feedback
      if (mode !== 'runs') select(mode, kind, true)
      else navigation()
    }
    if (!shelf) $('status').textContent = data.waiting ? 'The examples are read when the graphics card is free…' : ''
  } catch (err) {
    $('status').textContent = err.message + ' · Retrying…'
  } finally {
    refreshTimer = setTimeout(load, shelf ? 8000 : 1200)
  }
}

async function testRuns() {
  clearTimeout(archiveTimer)
  try {
    const state = await request('/state')
    if (mode !== 'runs') return
    $('rescan').disabled = state.busy
    $('status').textContent = state.error || (state.busy ? state.waiting ? 'New runs are read when the graphics card is free…' : 'Checking for new runs…' : '')
    if (state.ready && archive?.version !== state.version && !busy()) {
      const data = await request('/index')
      data.quality = await request('/quality')
      if (mode !== 'runs') return
      archive = {...data, version:state.version}
      if (!shelf) feedback = state.feedback
      select('runs', kind, true)
    }
    if (state.busy || busy()) archiveTimer = setTimeout(testRuns, 2000)
  } catch (err) { $('status').textContent = err.message }
}
$('rescan').onclick = async () => {
  await request('/refresh', {})
  testRuns()
}

function navigation() {
  const query = $('search').value.toLowerCase()
  const expanded = [...nav.querySelectorAll('details[open]')].map(d => d.dataset.area)
  const scroll = nav.scrollTop
  nav.replaceChildren()
  queue = ownerQueue(shelf?.items || [], feedback)
  $('home').lastElementChild.textContent = Object.keys(shelf?.kinds || {}).length
  $('queue').lastElementChild.textContent = queue.length
  for (const id of ['latest','home','queue','runs']) $(id).classList.toggle('active', mode === id)
  if (!catalog) return
  for (const area of catalog.areas) {
    const kinds = [...byKind.keys()].filter(k => {
      const m = catalog.kinds[k]
      const terms = [k, area, m.title, ...(m.sections || []).flatMap(s => [s.kind, s.title])]
      return m.area === area && terms.join(' ').toLowerCase().includes(query)
    }).sort()
    if (!kinds.length) continue
    const group = make('details')
    group.dataset.area = area
    group.open = !!query || kinds.includes(kind) || expanded.includes(area)
    group.append(make('summary', area))
    for (const k of kinds) {
      const rows = byKind.get(k)
      const b = button(catalog.kinds[k].title || k, () => select(mode === 'runs' ? 'runs' : 'home',k), kind === k ? 'active' : '')
      b.title = k
      if (rows.length) b.append(make('span', mode === 'runs' ? rows.length : count(rows) + '/' + rows.length))
      group.append(b)
    }
    nav.append(group)
  }
  nav.scrollTop = scroll
}

function showEvidence() {
  const panel = $('quality')
  const [summary, ...lines] = quality[kind] || []
  panel.hidden = !summary
  panel.replaceChildren(make('summary', 'Evidence · ' + (summary || '')), ...lines.map(line => make('p', line)))
}

function select(next, k=null, retain=false) {
  notes.flush()
  mode = next
  const runs = mode === 'runs'
  const newest = mode === 'latest'
  catalog = runs ? archive : shelf
  quality = catalog?.quality || {}
  byKind.clear()
  for (const k of Object.keys(catalog?.kinds || {})) byKind.set(k,[])
  for (const item of catalog?.items || []) {
    if (!byKind.has(item.kind)) byKind.set(item.kind, [])
    byKind.get(item.kind).push(item)
  }
  $('search').hidden = $('crumb').parentElement.hidden = newest
  document.querySelector('main > header').hidden = $('intro').hidden = newest
  kind = byKind.has(k) ? k : runs ? byKind.keys().next().value : null
  if (!retain) {
    $('filter').value = ''
    $('kindNote').hidden = true
    $('quality').open = false
    $('status').textContent = ''
    window.scrollTo(0,0)
  }
  const meta = catalog?.kinds[kind] || {}
  const reviewing = mode === 'queue'
  $('rescan').hidden = !runs
  $('stats').textContent = byKind.size + ' workflows · ' + (catalog?.items.length || 0).toLocaleString() + (runs ? ' files' : ' examples')
  $('crumb').textContent = runs ? 'TEST RUNS' : kind ? 'SHOWCASE   /   ' + meta.area.toUpperCase() + '   /   ' + kind : 'ARTPIPE'
  $('kind').textContent = newest ? 'Latest' : runs ? kind || 'Test runs' : reviewing ? 'Review queue' : meta.title || 'Showcase'
  $('intro').textContent = newest ? 'The newest pictures, video, 3D models and audio from recent runs. Updates by itself.' : runs ? 'All working files and past experiments. Choose Showcase to review finished examples.' :
    reviewing ? 'Rate each example as a whole. The queue starts with workflows used across many projects and skips examples you have reviewed.' :
    meta.summary || 'Compare each starting point with what the workflow makes. Open a workflow to see all its examples.'
  $('value').textContent = meta.value ? 'Value · ' + meta.value : ''
  $('score').textContent = meta.score ? 'Battery · ' + meta.score + ' / 5' : ''
  $('tools').hidden = !kind
  $('notes').hidden = runs
  $('notes').textContent = feedback[kind]?.note ? 'Workflow note ●' : 'Workflow note'
  $('kindNote').value = feedback[kind]?.note || ''
  for (const id of ['all','pending']) $(id).parentElement.hidden = !runs
  for (const id of ['filter','format']) $(id).hidden = !runs
  if (runs && kind) {
    const prior = $('format').value
    const types = new Set(byKind.get(kind).map(format))
    $('format').replaceChildren(new Option('All media',''), ...[...types].sort().map(t => new Option(t.toUpperCase(), t)))
    if (retain && types.has(prior)) $('format').value = prior
  }
  showEvidence()
  navigation()
  render()
}

function render() {
  const root = $('list')
  clearCards()
  $('pin').replaceChildren()
  $('progress').textContent = ''
  if (mode === 'latest') return recent.render()
  recent.leave()
  root.replaceChildren()
  if (!catalog) {
    root.append(make('p',mode === 'runs' ? 'Reading test runs…' : 'Loading examples…'))
    return
  }
  if (mode === 'runs') {
    if (kind) renderRuns()
    else root.append(make('p','No test runs available.'))
    return
  }
  const reviewing = mode === 'queue'
  const query = $('search').value.trim().toLowerCase()
  const groups = new Map()
  const rows = reviewing ? queue : kind ? byKind.get(kind) : catalog.items
  visible = rows.filter(item => {
    const meta = catalog.kinds[item.kind]
    return kind || [item.kind,item.section || '',item.section_title || '',meta.area,meta.title,meta.summary,item.title,item.style,item.caption].join(' ').toLowerCase().includes(query)
  })
  for (const item of visible) {
    const group = reviewing ? 'Ready to review' : item.kind
    if (!groups.has(group)) groups.set(group,[])
    groups.get(group).push(item)
  }
  if (!reviewing) {
    for (const [k,items] of byKind) {
      const meta = catalog.kinds[k]
      const terms = [k,meta.area,meta.title,meta.summary,...(meta.sections || []).flatMap(s => [s.kind,s.title])]
      if (!items.length && (kind ? kind === k : terms.join(' ').toLowerCase().includes(query)))
        groups.set(k,[])
    }
  }
  if (!groups.size) {
    root.append(make('p',query ? 'No examples match this search.' : reviewing ? 'All examples reviewed.' :
      'New examples appear here automatically. You can browse past work under Test runs.'))
    return
  }
  $('progress').textContent = reviewing ? visible.length + ' to review' : kind ?
    count(visible) + ' / ' + visible.length + ' reviewed' : groups.size + (groups.size === 1 ? ' workflow' : ' workflows')
  function addCard(grid,k,items) {
    const meta = catalog.kinds[k]
    const card = make('article','','workflow')
    if (!kind) {
      const head = make('div','','overview')
      head.append(make('strong',meta.area + '  /  ' + k))
      const title = make('h2')
      title.append(button(meta.title,() => select('home',k)))
      head.append(title,make('p',meta.summary))
      if (meta.sections?.length) {
        const chips = make('div','','sections')
        for (const sec of meta.sections) chips.append(make('span',sec.kind,'style'))
        head.append(chips)
      }
      card.append(head)
    }
    if (!items.length) card.append(make('p','No examples yet.','empty'))
    else if (kind && meta.sections?.length) {
      for (const sec of meta.sections) {
        const secItems = items.filter(i => (i.section || i.kind) === sec.kind)
        if (!secItems.length) continue
        const block = make('section','','former-section')
        const head = make('div','','overview')
        head.append(make('strong',k + '  /  ' + sec.kind),make('h2',sec.title))
        if (sec.summary) head.append(make('p',sec.summary))
        block.append(head)
        for (const item of secItems) example(block,item,feedback[item.key],openItem)
        card.append(block)
      }
    } else {
      for (const item of items) example(card,item,feedback[item.key],openItem)
    }
    if (!kind && !reviewing && byKind.get(k).length > 1) {
      const label = meta.sections?.length
        ? 'See all ' + byKind.get(k).length + ' examples across ' + meta.sections.length + ' sections →'
        : 'See all ' + byKind.get(k).length + ' examples →'
      card.append(button(label,() => select('home',k),'series'))
    }
    grid.append(card)
  }
  if (reviewing) {
    for (const [title,items] of groups) {
      const grid = make('div','','workflows')
      root.append(make('h2',title),grid)
      for (const item of items) addCard(grid,item.kind,[item])
    }
  } else {
    const grid = make('div','',kind ? 'workflows detail' : 'workflows')
    root.append(grid)
    for (const [k,items] of groups) addCard(grid,k,kind ? items : items.slice(0,1))
  }
}

function card(item) {
  const el = button('', () => openItem(item), 'card')
  el.title = item.path
  const art = make('div', '', 'art')
  const thumb = item.type === 'image' || item.type === 'video'
  if (thumb) {
    const img = make('img')
    img.loading = 'lazy'
    img.alt = ''
    img.onerror = () => {
      img.onerror = null
      if (item.type === 'image') img.src = '/media/' + item.id
    }
    img.src = '/thumb/' + item.id
    art.append(img)
  } else {
    const icon = {animation:'▸ Ⅱ', audio:'ıı▌▎▉▌ı▐▊ıı', midi:'♬', model:'◇ GLB', text:'{ … }', file:'↓'}
    art.append(make('span',icon[format(item)],'glyph'))
  }
  art.append(make('span',format(item),'badge'))
  const review = feedback[item.path]
  if (reviewed(item)) art.append(make('span',review?.rating ? '★ ' + review.rating : review?.verdict || '✓','badge mark'))
  const desc = make('div','','meta')
  const label = item.sequence ? item.sequence + ' frames' : filename(item)
  const prefix = item.section ? item.section + ' · ' : (kind ? '' : item.kind + ' · ')
  desc.append(make('b',prefix + label),
    make('div',item.title + (item.seed != null ? ' · Seed ' + item.seed : '')),
    make('div',item.source + ' · ' + item.run))
  el.append(art,desc)
  return el
}

function renderRuns() {
  const root = $('list')
  if (pinned) $('pin').append(button('Unpin ' + filename(pinned) + ' ×', () => { pinned = null; render() }))
  const rows = byKind.get(kind)
  $('progress').textContent = rows.length + ' files'
  const search = $('filter').value.toLowerCase()
  const type = $('format').value
  const all = !kind || $('all').checked || $('pending').checked || search || type
  visible = rows.filter(item => (all || item.featured) && (!kind || !$('pending').checked || !reviewed(item))
    && (!type || format(item) === type) && [item.kind,item.section || '',item.title,item.run,item.path].join(' ').toLowerCase().includes(search))
  const groups = new Map()
  const sections = kind && catalog.kinds[kind]?.sections
  if (sections?.length) {
    for (const sec of sections) {
      const secRows = visible.filter(item => (item.section || item.kind) === sec.kind)
      if (secRows.length) groups.set(sec.kind, secRows)
    }
    const direct = visible.filter(item => !item.section)
    if (direct.length) groups.set(kind, direct)
  } else {
    for (const item of visible) {
      const key = item.featured ? 'Representative runs' : 'More outputs'
      if (!groups.has(key)) groups.set(key, [])
      groups.get(key).push(item)
    }
    if (kind && groups.has('Representative runs')) {
      const order = ['Run','Battery','E2E','Validation','Review']
      groups.get('Representative runs').sort((a,b) => order.indexOf(a.source) - order.indexOf(b.source))
    }
  }
  visible = [...groups.values()].flat()
  if (!visible.length) root.append(make('p','No matching outputs. Try another filter or workflow.'))
  for (const [title, items] of groups) {
    const heading = make('h2',title)
    heading.append(make('span',items.length))
    const grid = make('div','','grid')
    let offset = 0
    function batch() {
      grid.append(...items.slice(offset,offset+24).map(card))
      offset += 24
      more.hidden = offset >= items.length
    }
    const more = button('Load more', batch, 'more')
    root.append(heading,grid,more)
    batch()
  }
  if (!all && visible.length < rows.length) root.append(button('Show all ' + rows.length + ' items', () => {
    $('all').checked = true
    render()
  },'more'))
}

function save(item, change) {
  const key = item.key || item.kind
  const data = {...feedback[key], ...change, scope:'showcase', kind:item.kind, id:item.id}
  if (data.note || data.tags?.length || data.verdict || data.rating) feedback[key] = data
  else delete feedback[key]
  pending++
  saveStatus()
  async function send() {
    if (!waiting.delete(send)) return
    try {
      const row = await request('/feedback', data)
      failed.delete(key)
      shelf.quality[row.kind] = row.quality
      if (archive) archive.quality[row.kind] = row.quality
      if (kind === row.kind) showEvidence()
    } catch { failed.add(key) }
    finally { pending--; saveStatus() }
  }
  waiting.add(send)
  writes = writes.then(send)
}
function saveStatus() {
  const msg = failed.size ? 'Save failed · edit to retry' : notes.dirty ? 'Editing…' : pending ? 'Saving…' : 'Saved'
  $('saved').textContent = $('status').textContent = msg
}
window.addEventListener('beforeunload', e => {
  if (pending || failed.size) { e.preventDefault(); e.returnValue = '' }
  notes.flush()
})
window.addEventListener('pagehide', () => {
  // A closing tab cannot wait for the previous POST to finish. Start the
  // remaining keepalive requests now, including any draft still in focus.
  notes.flush()
  for (const send of waiting) send()
})

function controls() {
  const r = feedback[current.key] || {}
  for (const [field,options] of Object.entries({
    rating:[1,2,3,4,5], verdict:['good','needs work','reject'],
    tags:['artifacts','style','timing','audio','wrong subject','color','clarity','loop','layout']
  })) {
    $(field).replaceChildren(...options.map(option => {
      const active = field === 'tags' ? r.tags?.includes(option) : r[field] === option
      const b = button(String(option), () => {
        const value = field === 'tags' ? active ? r.tags.filter(t => t !== option) : [...(r.tags || []), option]
          : active ? null : option
        save(current, {[field]:value})
        controls()
      }, (active ? 'active ' : '') + option)
      b.setAttribute('aria-pressed',String(!!active))
      return b
    }))
  }
}

function cleanup() {
  media.forEach(m => m.dispose())
  media = []
  $('stages').replaceChildren()
}
function openItem(item) {
  notes.flush()
  cleanup()
  current = item
  if (!dialog.open) dialog.showModal()
  const showcase = !!item.key
  $('assessment').hidden = !showcase
  $('compare').hidden = showcase || mode === 'latest'
  const compare = !showcase && mode !== 'latest' && pinned && pinned !== item
  $('compare').textContent = pinned ? 'Unpin comparison' : 'Pin to compare'
  $('position').textContent = (visible.indexOf(item)+1) + ' / ' + visible.length
  if (showcase) {
    document.querySelectorAll('.preview audio, .preview video').forEach(player => player.pause())
    media.push(pair($('stages'), item, true))
  } else {
    for (const i of compare ? [pinned,item] : [item]) media.push(show($('stages'), i, i !== item))
  }
  $('workflow').textContent = (item.section ? item.kind + ' / ' + item.section : item.kind).toUpperCase() + '   /   ' + item.source.toUpperCase()
  $('filename').textContent = showcase ? item.title : filename(item)
  $('path').hidden = showcase
  $('path').textContent = item.path
  $('path').href = '/media/' + item.id
  $('path').download = filename(item)
  $('seed').textContent = (showcase ? item.style + ' · ' + item.caption : item.title) +
    (item.seed != null ? ' · Seed ' + item.seed : '')
  $('evidence').hidden = !item.context && item.result !== 'limitation'
  $('evidence').open = showcase
  $('evidence').firstChild.textContent = showcase ? item.result === 'limitation' ? 'Limitation' : 'Notes' : 'Prior review'
  $('evidence').lastChild.textContent = item.context || ''
  $('note').value = feedback[item.key]?.note || ''
  $('inspector').scrollTop = 0
  $('saved').textContent = pending || failed.size ? $('status').textContent : ''
  controls()
}

function move(step) {
  let i = visible.indexOf(current)
  for (let n=0; n<visible.length; n++) {
    i = (i + step + visible.length) % visible.length
    if (mode !== 'queue' || !reviewed(visible[i])) return openItem(visible[i])
  }
  dialog.close()
}
$('close').onclick = () => dialog.close()
dialog.onclose = () => { notes.flush(); cleanup(); navigation(); render() }
$('compare').onclick = () => {
  if (pinned) { pinned = null; openItem(current) }
  else { pinned = current; if (visible.length > 1) move(1); else dialog.close() }
}
$('next').onclick = () => move(1)
$('prev').onclick = () => move(-1)
notes.bind($('note'), () => current)
$('notes').onclick = () => {
  $('kindNote').hidden = !$('kindNote').hidden
  if (!$('kindNote').hidden) $('kindNote').focus()
}
notes.bind($('kindNote'), () => ({kind}))
for (const id of ['latest','home','queue','runs']) $(id).onclick = () => {
  $('search').value = ''
  select(id)
  if (id === 'runs') testRuns()
}
$('search').oninput = () => {
  if (mode === 'runs') navigation()
  else select(mode,null,true)
}
for (const key of ['all','pending','format','filter']) $(key).oninput = render
dialog.onkeydown = e => {
  if (e.target.matches('input,textarea,select,audio,video') || e.altKey || e.metaKey || e.ctrlKey) return
  if (e.key === 'ArrowRight') move(1)
  else if (e.key === 'ArrowLeft') move(-1)
  else if (current.key && /^[1-5]$/.test(e.key)) { save(current, {rating:Number(e.key)}); controls() }
  else if (e.key === ' ') media.at(-1)?.toggle?.()
  else return
  e.preventDefault()
}
const recent = feedView({root:$('list'), active:() => mode === 'latest'})
select('latest')
load()
