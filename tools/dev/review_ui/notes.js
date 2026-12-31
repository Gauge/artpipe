// Keep the identity from the edit, even if navigation changes the active card.
export function noteEditor(save, status) {
  let timer, draft
  function flush() {
    clearTimeout(timer)
    if (!draft) return
    const {item, note} = draft
    draft = null
    save(item, {note})
  }
  function bind(field, target) {
    field.oninput = () => {
      clearTimeout(timer)
      draft = {item:target(), note:field.value}
      timer = setTimeout(flush, 1500)
      status()
    }
    field.onblur = flush
  }
  return {bind, flush, get dirty() { return !!draft }}
}
