import {show} from './media.js'

function add(parent, tag, text='', cls='') {
  const node = document.createElement(tag)
  node.textContent = text
  node.className = cls
  parent.append(node)
  return node
}

// Only mount visible media. Each GLB needs a WebGL context and each waveform decodes audio.
const controls = new Map()
const observer = new IntersectionObserver(changes => {
  for (const {target, isIntersecting} of changes) {
    if (!target.isConnected) continue
    if (isIntersecting && !controls.has(target)) controls.set(target, target.mount())
    else if (!isIntersecting && controls.has(target)) {
      controls.get(target).dispose()
      controls.delete(target)
    }
  }
}, {rootMargin:'160px'})

export function clearCards() {
  observer.disconnect()
  for (const control of controls.values()) control.dispose()
  controls.clear()
}

export function pair(parent, item, full=false) {
  const block = add(parent, 'div', '', 'pair')
  const players = []
  function side(label, files) {
    const box = add(block, 'section', '', 'side')
    const bar = add(box, 'div', '', 'sidehead')
    add(bar, 'strong', label)
    if (!files.length) {
      add(box,'p','No source file needed.')
      return
    }
    const link = add(bar, 'a')
    const slot = add(box, 'div', '', 'slot')
    let player, select
    function choose(file) {
      player?.dispose()
      link.href = '/media/' + file.id
      link.title = file.path
      link.download = file.path.split('/').pop()
      link.setAttribute('aria-label', 'Download ' + file.label)
      link.textContent = select ? '↓' : file.label
      if (select) select.title = file.label
      player = show(slot, file, false)
    }
    if (files.length > 1) {
      select = document.createElement('select')
      select.setAttribute('aria-label', label + ' file')
      for (const file of files) select.add(new Option(file.label))
      select.onchange = () => choose(files[select.selectedIndex])
      bar.insertBefore(select,link)
    }
    choose(files[0])
    players.push({dispose:() => player.dispose(), toggle:() => player.toggle?.()})
  }
  side('Input', item.inputs)
  side('Output', item.outputs)
  if (full) block.classList.add('full')
  return {
    dispose() { players.forEach(p => p.dispose()); block.remove() },
    toggle() { players.at(-1)?.toggle() }
  }
}

export function example(parent, item, review, open) {
  const card = add(parent,'section','','example')
  const heading = add(card,'div','','casehead')
  add(heading,'h3',item.title)
  add(heading,'span',item.style,'style')
  if (item.result === 'limitation') add(heading,'span','Limitation','limit')
  const preview = add(card,'div','','preview')
  preview.mount = () => pair(preview,item)
  observer.observe(preview)
  add(card,'p',item.caption)
  if (item.context) add(card,'p',item.context,item.result === 'limitation' ? 'caution' : 'annotation')
  const foot = add(card,'div','','row')
  const status = review?.rating ? '★ ' + review.rating + ' / 5' : review?.verdict || (review ? 'Reviewed' : '')
  add(foot,'button',review ? 'View review' : 'Review example','review').onclick = () => open(item)
  add(foot,'span',status,'result')
  return card
}
