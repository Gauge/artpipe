// Owner blind labelling page: reference beside render, pass/fail with optional kind chips.
const $ = id => document.getElementById(id)
let sets = [], current = null

const el = (tag, attrs = {}, ...kids) => {
  const node = Object.assign(document.createElement(tag), attrs)
  node.append(...kids)
  return node
}

async function load() {
  const r = await fetch('/label/sets', {cache: 'no-store'})
  sets = (await r.json()).sets
  const pick = $('set')
  pick.replaceChildren(...sets.map(s => el('option', {value: s.name, textContent: s.title})))
  pick.hidden = sets.length < 2
  if (!sets.length) return $('list').replaceChildren(el('p', {textContent: 'No label sets yet.'}))
  const want = new URLSearchParams(location.search).get('set')
  current = sets.find(s => s.name === want) || sets[sets.length - 1]
  pick.value = current.name
  render()
}

function progress() {
  const n = current.items.filter(i => current.answers[i.id]).length
  $('progress').textContent = `${n} / ${current.items.length} answered`
}

async function send(item, body, row, status) {
  status.textContent = 'Saving…'
  try {
    const r = await fetch('/label/answer', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({set: current.name, id: item.id, ...body})})
    if (!r.ok) throw new Error(r.status)
    if (body.verdict) current.answers[item.id] = {...body}
    else delete current.answers[item.id]
    status.textContent = 'Saved'
  } catch (e) {
    status.textContent = 'Not saved, try again'
  }
  paint(item, row)
  progress()
}

function paint(item, row) {
  const a = current.answers[item.id]
  row.classList.toggle('done', !!a)
  row.classList.toggle('fail', a?.verdict === 'fail')
  for (const b of row.querySelectorAll('.verdict')) b.classList.toggle('on', a?.verdict === b.dataset.v)
  row.querySelector('.chips').hidden = a?.verdict !== 'fail'
  for (const c of row.querySelectorAll('.chip')) c.classList.toggle('on', !!a?.kinds?.includes(c.dataset.k))
}

function zoom(src) {
  const d = $('zoom')
  d.classList.remove('full')
  d.querySelector('img').src = src
  d.showModal()
}

function render() {
  const media = (item, side) => `/label/media/${encodeURIComponent(current.name)}/${encodeURIComponent(item.id)}/${side}`
  const rows = current.items.map((item, n) => {
    const status = el('span', {className: 'saved'})
    const fig = (side, label) => {
      const img = el('img', {src: media(item, side), alt: label, loading: n < 2 ? 'eager' : 'lazy'})
      img.onclick = () => zoom(img.src)
      return el('figure', {}, img, el('figcaption', {textContent: label}))
    }
    const note = el('textarea', {className: 'note', rows: 1, maxLength: 2000, placeholder: 'Optional note'})
    note.value = current.answers[item.id]?.note || ''
    const row = el('section', {className: 'item'})
    const answer = () => current.answers[item.id] || {}
    const verdict = v => {
      const b = el('button', {className: `verdict ${v}`, textContent: v === 'pass' ? 'Pass' : 'Fail'})
      b.dataset.v = v
      b.onclick = () => {
        const a = answer()
        if (a.verdict === v) return send(item, {verdict: null}, row, status)
        send(item, {verdict: v, kinds: v === 'fail' ? (a.kinds || []) : [], note: note.value}, row, status)
      }
      return b
    }
    const chips = el('div', {className: 'chips'}, ...current.kinds.map(k => {
      const c = el('button', {className: 'chip', textContent: k})
      c.dataset.k = k
      c.onclick = () => {
        const a = answer(), kinds = new Set(a.kinds || [])
        kinds.has(k) ? kinds.delete(k) : kinds.add(k)
        send(item, {verdict: 'fail', kinds: [...kinds], note: note.value}, row, status)
      }
      return c
    }))
    note.onchange = () => {
      const a = answer()
      if (a.verdict) send(item, {verdict: a.verdict, kinds: a.kinds || [], note: note.value}, row, status)
    }
    row.append(el('div', {className: 'top'}, el('b', {textContent: `${n + 1}.`}), item.caption),
      el('div', {className: 'pair'}, fig('ref', 'Reference design'), fig('cand', 'Render')),
      el('div', {className: 'controls'}, verdict('pass'), verdict('fail'), chips, el('span', {className: 'grow'}), status),
      note)
    paint(item, row)
    return row
  })
  $('list').replaceChildren(...rows)
  progress()
}

$('set').onchange = e => {
  current = sets.find(s => s.name === e.target.value)
  history.replaceState(null, '', `?set=${encodeURIComponent(current.name)}`)
  render()
}
$('zoom').querySelector('img').onclick = () => $('zoom').classList.toggle('full')
$('close').onclick = () => $('zoom').close()
load()
