// The feed: every render in one masonry grid, newest first. Filters and search live in the address bar.
const COLUMN = 210, GAP = 8, PAGE = 120, MIN_RATIO = 0.3, MAX_RATIO = 3.5
const make = (parent, tag, text = '', css = '') => {
  const node = document.createElement(tag)
  node.textContent = text
  node.className = css
  parent?.append(node)
  return node
}
const TYPES = [['image', 'Images'], ['animation', 'Animations'], ['sheet', 'Sheets']]
const GROUPS = [
  ['status', 'Status', [['final', 'Final pick'], ['notfinal', 'Not final'], ['rejected', 'Rejected'], ['unreviewed', 'Unreviewed']]],
  ['verdict', 'Reviewer', [['pass', 'Pass'], ['fail', 'Fail'], ['advisory', 'Advisory only'], ['defects', 'Has defect notes']]],
  ['wf', 'Workflow / block'], ['engine', 'Engine / model'], ['style', 'Style'], ['subject', 'Subject / character'],
  ['shape', 'Shape', [['portrait', 'Portrait'], ['landscape', 'Landscape'], ['square', 'Square']]]]
const DATES = [['today', 'Today'], ['week', 'This week'], ['month', 'This month'], ['all', 'All time']]
const SORTS = [['newest', 'Newest'], ['oldest', 'Oldest'], ['largest', 'Largest'], ['smallest', 'Smallest']]
const SIZES = [['0', 'Any size'], ['256', '256 px +'], ['512', '512 px +'], ['1024', '1024 px +'], ['2048', '2048 px +']]
const LIST_KEYS = ['type', 'status', 'verdict', 'wf', 'engine', 'style', 'subject', 'shape']
const DEFAULT_TYPES = ['animation', 'image']

export function defaults() {
  // `not` holds the excluded values of each group; the lists beside it hold the included ones.
  return {q: '', type: [...DEFAULT_TYPES], nv: true, audio: false, m3d: false, status: [], verdict: [], wf: [], engine: [],
    style: [], subject: [], shape: [], min: '0', date: 'all', sort: 'newest', not: Object.fromEntries(LIST_KEYS.map(k => [k, []]))}
}
// Every value has three states: '' (neutral), 'in' (include) and 'out' (exclude). A click moves it one step on.
export const stateOf = (st, key, value) => st[key].includes(value) ? 'in' : st.not[key].includes(value) ? 'out' : ''
export function cycle(st, key, value) {
  const now = stateOf(st, key, value)
  for (const list of [st[key], st.not[key]]) if (list.includes(value)) list.splice(list.indexOf(value), 1)
  if (now === '') st[key].push(value)
  else if (now === 'in') st.not[key].push(value)
}
// The same three states for words in the search box: `tag:blue`, then `-tag:blue`, then gone.
const TERM = /(-?)(?:([a-z]+):)?("[^"]*"|\S+)/g
const quoted = v => /\s/.test(v) ? '"' + v + '"' : v
const terms = q => [...q.matchAll(TERM)].map(m => ({neg: !!m[1], field: m[2] || '', text: m[3].replace(/^"|"$/g, ''), raw: m[0]}))
const same = (t, field, value) => t.field === field && t.text.toLowerCase() === value.toLowerCase()
export function termState(q, field, value) {
  const hit = terms(q).find(t => same(t, field, value))
  return hit ? (hit.neg ? 'out' : 'in') : ''
}
export function cycleTerm(q, field, value) {
  const now = termState(q, field, value), keep = terms(q).filter(t => !same(t, field, value)).map(t => t.raw)
  const word = (field ? field + ':' : '') + quoted(value)
  if (now === '') keep.push(word)
  else if (now === 'in') keep.push('-' + word)
  return keep.join(' ')
}
// Only non-default values are written, so a bookmark stays short and old bookmarks keep working.
export function toQuery(st) {
  const base = defaults(), p = new URLSearchParams()
  if (st.q) p.set('q', st.q)
  for (const k of LIST_KEYS) {
    if (JSON.stringify([...st[k]].sort()) !== JSON.stringify([...base[k]].sort())) p.set(k, st[k].join(','))
    if (st.not[k].length) p.set(k + '_not', st.not[k].join(','))
  }
  if (!st.nv) p.set('nv', '0')
  if (st.audio) p.set('audio', '1')
  if (st.m3d) p.set('m3d', '1')
  for (const k of ['min', 'date', 'sort']) if (st[k] !== base[k]) p.set(k, st[k])
  return p
}
export function fromQuery(search) {
  const p = new URLSearchParams(search), st = defaults()
  st.q = p.get('q') || ''
  for (const k of LIST_KEYS) {
    if (p.has(k)) st[k] = p.get(k).split(',').filter(Boolean)
    if (p.has(k + '_not')) st.not[k] = p.get(k + '_not').split(',').filter(Boolean)
  }
  st.nv = p.get('nv') !== '0'
  st.audio = p.get('audio') === '1'
  st.m3d = p.get('m3d') === '1'
  for (const k of ['min', 'date', 'sort']) if (p.has(k)) st[k] = p.get(k)
  return st
}
export function layout(widths, ratios, gap = GAP, column = COLUMN) {
  // Fixed column width: as many columns as fit (at least two); each tile goes to the shortest column.
  const cols = Math.max(2, Math.floor((widths + gap) / (column + gap)))
  const cw = (widths - (cols - 1) * gap) / cols
  const heights = Array(cols).fill(0), out = []
  for (const r of ratios) {
    const c = heights.indexOf(Math.min(...heights)), h = cw * Math.min(MAX_RATIO, Math.max(MIN_RATIO, r))
    out.push({x: c * (cw + gap), y: heights[c], w: cw, h})
    heights[c] += h + gap
  }
  return {items: out, height: Math.max(0, ...heights), cw}
}

export function feedView({root, active}) {
  let st = fromQuery(location.search), items = [], total = 0, version = 0, loading = false, request = 0, facets = null
  let top, grid, count, panel, chips, detail, pill, sentinel, input, timer, poll, facetTimer, opened = null, placed = 0, laidWidth = 0, columnWidth = 0
  const params = new URLSearchParams(location.search)
  const tiles = new Map()
  const observer = new IntersectionObserver(changes => {
    if (changes.some(c => c.isIntersecting) && active() && items.length < total && !loading) more()
  }, {rootMargin: '1200px'})

  async function get(url) {
    const res = await fetch(url)
    if (!res.ok) throw Error('Request failed (' + res.status + ')')
    return res.json()
  }
  const query = (extra = {}) => {
    const p = toQuery(st)
    // The server's defaults differ from "nothing chosen": send the types and the viewable switch explicitly.
    p.set('type', st.type.join(',') || '-')
    p.set('nv', st.nv ? '1' : '0')
    for (const [k, v] of Object.entries(extra)) p.set(k, v)
    return p.toString()
  }
  function syncUrl() {
    const p = toQuery(st)
    if (opened) p.set('open', opened)
    history.replaceState(null, '', p.toString() ? '?' + p : location.pathname)
  }

  // ---------------------------------------------------------------- loading
  async function reload() {
    const mine = ++request
    loading = true
    try {
      const data = await get('/feed?' + query({limit: PAGE}))
      if (mine !== request) return
      items = data.items
      total = data.total
      version = data.version
      notice(data)
      redraw()
    } catch (err) {
      count.textContent = err.message
    } finally { if (mine === request) loading = false }
    syncUrl()
  }
  async function more() {
    const mine = request
    loading = true
    try {
      const data = await get('/feed?' + query({offset: items.length, limit: PAGE}))
      if (mine !== request) return
      items = items.concat(data.items)
      total = data.total
      append()
    } catch (err) {
      count.textContent = err.message
    } finally { loading = false }
  }
  function notice(data) {
    const parts = [total.toLocaleString() + (total === 1 ? ' render' : ' renders')]
    if (!data.ready) parts.push('indexing…')
    else if (data.measuring) parts.push('indexing ' + data.measuring.toLocaleString() + ' more…')
    if (data.waiting) parts.push('new files wait for the graphics card')
    const tag = data.tagging
    if (tag) parts.push(tag.error ? 'tagging paused' : tag.running ? 'tagging in background' : data.tagged ? data.tagged.toLocaleString() + ' tagged' : '')
    count.textContent = parts.filter(Boolean).join(' · ')
    pill.hidden = true
  }
  async function watch() {
    clearTimeout(poll)
    if (!active()) return
    if (!document.hidden) {
      try {
        const data = await get('/feed/state')
        if (data.version !== version && !loading) {
          if (window.scrollY < 80 && !opened) await reload()
          else { pill.hidden = false; pill.textContent = 'New renders · show' }
        } else if (version) notice({...data, tagging: data.tagging})
      } catch { /* the next tick retries */ }
    }
    poll = setTimeout(watch, items.length ? 15000 : 2500)
  }

  // ------------------------------------------------------------------- grid
  function tile(item) {
    let el = tiles.get(item.id)
    if (el) return el
    el = make(null, 'button', '', 'tile')
    el.dataset.id = item.id
    el.setAttribute('aria-label', item.t + ' ' + item.id)
    el.style.background = '#1d2027'
    if (item.g) {
      make(el, 'span', {audio: '♪', model: '◇ 3D', data: '{ }'}[item.t] || '▪', 'glyph')
    } else {
      const img = make(el, 'img')
      img.loading = 'lazy'
      img.alt = ''
      img.decoding = 'async'
      if (item.w < 200) img.classList.add('crisp')
      img.onerror = () => { img.remove(); make(el, 'span', '▪', 'glyph') }
      img.src = '/feed/thumb/' + item.id + '?' + item.m
    }
    if (item.t === 'animation' || item.t === 'video' || item.n > 1) make(el, 'span', '▶ animation', 'badge')
    else if (item.t === 'sheet') make(el, 'span', 'sheet', 'badge')
    el.onclick = () => open(item.id)
    tiles.set(item.id, el)
    return el
  }
  function place(from) {
    const width = grid.clientWidth
    const ratios = items.map(i => (i.g ? 1 : i.h / i.w))
    const out = layout(width, ratios)
    columnWidth = out.cw
    for (let i = from; i < items.length; i++) {
      const el = tile(items[i]), p = out.items[i]
      el.style.width = p.w + 'px'
      el.style.height = p.h + 'px'
      el.style.transform = `translate(${p.x}px,${p.y}px)`
      if (!el.isConnected) grid.append(el)
    }
    grid.style.height = out.height + 'px'
    placed = items.length
    laidWidth = width
  }
  function redraw() {
    window.scrollTo(0, 0)
    tiles.clear()
    grid.replaceChildren()
    place(0)
    placeholder()
    watchEnd()
  }
  function append() {
    place(placed)
    placeholder()
    watchEnd()
  }
  // An observer only reports changes, so look again after every layout: the end may still be in view.
  function watchEnd() {
    observer.disconnect()
    observer.observe(sentinel)
  }
  function placeholder() {
    grid.classList.toggle('empty', !items.length)
    grid.dataset.empty = items.length ? '' : total ? '' : 'Nothing matches these filters.'
  }
  new ResizeObserver(() => {
    if (grid?.isConnected && Math.abs(grid.clientWidth - laidWidth) > 1 && items.length) place(0)
  }).observe(document.body)

  // ---------------------------------------------------------------- controls
  const changed = () => { clearTimeout(timer); timer = setTimeout(() => { reload(); drawChips(); drawTypes() }, 120) }
  function drawTypes() {
    for (const b of top.querySelectorAll('[data-type]')) {
      const now = stateOf(st, 'type', b.dataset.type)
      b.classList.toggle('on', now === 'in')
      b.classList.toggle('out', now === 'out')
    }
    top.querySelector('.filters').classList.toggle('on', !panel.hidden)
  }
  function drawChips() {
    chips.replaceChildren()
    const chip = (label, now, click, key) => {
      const b = make(chips, 'button', label, 'chip' + (now === 'in' || now === true ? ' on' : now === 'out' ? ' out' : '') + (key ? '' : ' plain'))
      if (key) b.title = 'Click to include, again to exclude, again to clear'
      b.onclick = () => { click(); syncPanel(); changed() }
    }
    const group = (key, value, label = value) => chip(label, stateOf(st, key, value), () => cycle(st, key, value), key)
    const any = LIST_KEYS.some(k => st.not[k].length || (k !== 'type' && st[k].length)) || st.not.type.length || st.q || st.min !== '0' || st.date !== 'all' || !st.nv || st.audio || st.m3d
    chip('All', !any, () => { const keep = st.sort; st = defaults(); st.sort = keep; input.value = '' })
    for (const [name] of (facets?.style || []).slice(0, 4)) group('style', name)
    for (const [name] of (facets?.wf || []).slice(0, 5)) group('wf', name)
    group('status', 'final', 'final picks')
    group('verdict', 'fail', 'failed review')
  }
  function option(parent, name, value, label, checked, click, count) {
    const l = make(parent, 'label')
    const box = make(l, 'input')
    box.type = name === 'date' ? 'radio' : 'checkbox'
    box.name = name
    box.checked = checked
    box.onchange = () => { click(box.checked); drawChips(); changed() }
    l.append(' ' + label)
    if (count !== undefined) make(l, 'small', ' ' + count.toLocaleString(), 'n')
  }
  function tri(parent, key, value, label, count) {
    const b = make(parent, 'button', '', 'opt ' + stateOf(st, key, value))
    make(b, 'span', '', 'box')
    make(b, 'span', label, 'label')
    if (count !== undefined) make(b, 'small', ' ' + count.toLocaleString(), 'n')
    b.title = 'Click to include, again to exclude, again to clear'
    b.onclick = () => { cycle(st, key, value); b.className = 'opt ' + stateOf(st, key, value); drawChips(); changed() }
  }
  function syncPanel() {
    panel.replaceChildren()
    const show = make(panel, 'div')
    make(show, 'h4', 'Show')
    option(show, 'nv', '1', 'Hide non-viewable (JSON, audio, 3D without preview)', st.nv, v => { st.nv = v })
    option(show, 'audio', '1', 'Show audio', st.audio, v => { st.audio = v })
    option(show, 'm3d', '1', 'Show 3D with preview', st.m3d, v => { st.m3d = v })
    for (const [key, title, fixed] of GROUPS) {
      const box = make(panel, 'div')
      make(box, 'h4', title)
      const rows = fixed || (facets?.[key] || []).map(([n, c]) => [n, n, c])
      const counts = key === 'status' ? facets?.status : null
      const scroll = make(box, 'div', '', rows.length > 7 ? 'scroll' : '')
      for (const [value, label, n] of rows)
        tri(scroll, key, value, label, counts ? counts[value] || 0 : n)
      if (!rows.length) make(box, 'small', 'None yet', 'n')
    }
    const size = make(panel, 'div')
    make(size, 'h4', 'Minimum size')
    const select = make(size, 'select')
    for (const [v, label] of SIZES) select.append(new Option(label, v))
    select.value = st.min
    select.onchange = () => { st.min = select.value; drawChips(); changed() }
    const date = make(panel, 'div')
    make(date, 'h4', 'Date')
    for (const [value, label] of DATES) option(date, 'date', value, label, st.date === value, () => { st.date = value })
  }
  async function loadFacets() {
    try { facets = await get('/feed/facets') } catch { return }
    drawChips()
    if (!panel.hidden) syncPanel()
  }

  // ------------------------------------------------------------------ detail
  // Tags and characters toggle through include, exclude and clear in the search box; styles do the same in the filters.
  function row(dl, term, value, link, group) {
    if (value === undefined || value === null || value === '' || (Array.isArray(value) && !value.length)) return
    make(dl, 'dt', term)
    const dd = make(dl, 'dd')
    if (typeof value === 'string' || typeof value === 'number') return void (dd.textContent = value)
    for (const v of value) {
      const now = () => group ? stateOf(st, group, v) : termState(st.q, link || '', v)
      const t = make(dd, 'button', v, 'tag ' + now())
      t.title = 'Click to include, again to exclude, again to clear'
      t.onclick = () => {
        if (group) cycle(st, group, v)
        else { st.q = cycleTerm(st.q, link || '', v); input.value = st.q }
        t.className = 'tag ' + now()
        drawChips()
        changed()
      }
    }
  }
  function search(text) {
    st.q = text
    input.value = text
    close()
    drawChips()
    changed()
  }
  function media(box, d) {
    box.replaceChildren()
    if (d.type === 'audio') {
      const a = make(box, 'audio')
      a.controls = true
      a.src = d.media
    } else if (d.type === 'video') {
      const v = make(box, 'video')
      v.controls = v.loop = v.muted = v.autoplay = true
      v.src = d.media
      v.onerror = () => { v.onerror = null; v.src = '/video/' + d.id }
    } else if (d.sequence) {
      const img = make(box, 'img')
      get('/animation/' + d.id).then(spec => {
        const frames = spec.frames
        let i = 0
        const tick = () => { if (!img.isConnected) return; img.src = '/media/' + frames[i].src; setTimeout(tick, Math.max(40, frames[i].ms || 83)); i = (i + 1) % frames.length }
        tick()
      }).catch(() => { img.src = d.media })
    } else if (d.thumb || d.preview) {
      const img = make(box, 'img')
      img.src = '/feed/thumb/' + d.id + '?' + d.time
      const full = new Image()
      full.onload = () => { if (img.isConnected) img.src = full.src }
      full.src = d.preview || d.media
    } else make(box, 'span', {model: '◇ 3D model', data: '{ }'}[d.type] || '▪', 'glyph')
  }
  async function open(id) {
    opened = id
    detail.hidden = false
    detail.classList.add('show')
    syncUrl()
    for (const [k, el] of tiles) el.classList.toggle('current', k === id)
    let d
    try { d = await get('/feed/item/' + id) } catch (err) { detail.replaceChildren(make(null, 'p', err.message)); return }
    if (opened !== id) return
    detail.replaceChildren()
    const bar = make(detail, 'div', '', 'bar')
    make(bar, 'strong', d.name)
    const x = make(bar, 'button', 'Close')
    x.onclick = close
    media(make(detail, 'div', '', 'preview'), d)
    const dl = make(detail, 'dl')
    row(dl, 'Run / take', d.run ? d.run + (d.step ? ' · ' + d.step + (d.position ? ' (step ' + d.position[0] + ' of ' + d.position[1] + ')' : '') : '') : d.worker ? d.source + ' · ' + d.worker : d.source)
    row(dl, 'Workflow · block · engine · seed', [d.workflow, d.block, d.engine && d.model && d.model !== d.engine ? d.engine + ' / ' + d.model : d.engine || d.model, d.seed !== null ? 'seed ' + d.seed : null].filter(Boolean).join(' · '))
    row(dl, 'Size', d.w ? d.w + ' × ' + d.h + (d.frames > 1 ? ' · ' + d.frames + ' frames' : '') + (d.bytes ? ' · ' + (d.bytes / 1024).toFixed(0) + ' KB' : '') : d.bytes ? (d.bytes / 1024).toFixed(0) + ' KB' : '')
    row(dl, 'Character', d.chars.length || d.character ? [d.character, ...d.chars].filter(Boolean) : '', 'character')
    row(dl, 'Style', d.styles, null, 'style')
    row(dl, 'Tags', [...d.tags, ...d.auto], 'tag')
    row(dl, 'Caption', d.caption)
    const review = [d.status === 'final' ? 'final pick' : d.status === 'notfinal' ? 'not final' : d.status]
    for (const r of d.review.reviews) review.push(r.reviewer + ': ' + r.verdict + (r.score != null ? ' (' + r.score + ')' : ''))
    if (d.review.owner?.verdict) review.push('owner: ' + d.review.owner.verdict + (d.review.owner.rating ? ' · ' + d.review.owner.rating + '★' : ''))
    row(dl, 'Review', review.join(' · '))
    row(dl, 'Defect notes', d.review.defects.join('\n'))
    row(dl, 'Owner note', d.review.owner?.note)
    if (d.prompt) { make(dl, 'dt', 'Prompt'); make(dl, 'dd', d.prompt, 'prompt') }
    row(dl, 'Created', new Date(d.time * 1000).toLocaleString())
    row(dl, 'File', d.path)
    const links = make(detail, 'div', '', 'links')
    const full = make(links, 'a', 'Open full size')
    full.href = d.media
    full.target = '_blank'
    full.rel = 'noopener'
    if (d.run) {
      const run = make(links, 'button', 'More from this run')
      run.onclick = () => search('run:' + d.run)
      const manifest = make(links, 'a', 'Run manifest')
      manifest.href = '/feed/manifest/' + d.id
      manifest.target = '_blank'
      manifest.rel = 'noopener'
    }
  }
  function close() {
    opened = null
    detail.hidden = true
    detail.classList.remove('show')
    for (const el of tiles.values()) el.classList.remove('current')
    syncUrl()
  }
  function step(by) {
    const at = items.findIndex(i => i.id === opened)
    if (at >= 0 && items[at + by]) open(items[at + by].id)
  }
  document.addEventListener('keydown', e => {
    if (!active() || !opened || /input|textarea|select/i.test(e.target.tagName)) return
    if (e.key === 'Escape') close()
    else if (e.key === 'ArrowRight') step(1)
    else if (e.key === 'ArrowLeft') step(-1)
    else return
    e.preventDefault()
  })

  return {
    render() {
      if (grid?.isConnected) return watch()
      root.replaceChildren()
      const wrap = make(root, 'div', '', 'feed')
      top = make(wrap, 'div', '', 'feed-top')
      input = make(top, 'input', '', 'feed-search')
      input.type = 'search'
      input.placeholder = 'Search tags, prompt words, character, run…  e.g. twintails forest  ·  run:2026…  ·  -sketch'
      input.title = 'Words must all match. Use "quotes" for a phrase, -word to exclude, and run: seed: tag: engine: wf: char: prompt: path: to search one field.'
      input.value = st.q
      input.oninput = () => { st.q = input.value.trim(); changed() }
      for (const [type, label] of TYPES) {
        const b = make(top, 'button', label, 'btn')
        b.dataset.type = type
        b.title = 'Click to include, again to exclude, again to clear'
        b.onclick = () => { cycle(st, 'type', type); changed() }
      }
      const filters = make(top, 'button', 'Filters ▾', 'btn filters')
      filters.onclick = () => { panel.hidden = !panel.hidden; if (!panel.hidden) syncPanel(); drawTypes() }
      const sort = make(top, 'select', '', 'btn')
      for (const [v, label] of SORTS) sort.append(new Option(label, v))
      sort.value = st.sort
      sort.onchange = () => { st.sort = sort.value; changed() }
      chips = make(wrap, 'div', '', 'chips')
      panel = make(wrap, 'div', '', 'panel')
      panel.hidden = true
      count = make(wrap, 'p', 'Loading…', 'note')
      pill = make(wrap, 'button', '', 'pill')
      pill.hidden = true
      pill.onclick = () => reload()
      grid = make(wrap, 'div', '', 'masonry')
      sentinel = make(wrap, 'div', '', 'sentinel')
      detail = make(wrap, 'aside', '', 'detail')
      detail.hidden = true
      drawTypes()
      drawChips()
      loadFacets()
      reload().then(() => { const id = params.get('open'); params.delete('open'); if (id) open(id) })
      watch()
      clearInterval(facetTimer)
      facetTimer = setInterval(() => { if (active() && !document.hidden) loadFacets() }, 60000)
    },
    leave() { clearTimeout(poll) }
  }
}
