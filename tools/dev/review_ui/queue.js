// The server orders workflows by how widely they are used. Offer one
// example of each before repeating, preserving that order on every pass.
export function ownerQueue(items, feedback) {
  const rounds = []
  const seen = new Map()
  for (const item of items) {
    if (feedback[item.key]) continue
    const round = seen.get(item.kind) || 0
    if (!rounds[round]) rounds.push([])
    rounds[round].push(item)
    seen.set(item.kind, round + 1)
  }
  return rounds.flat()
}
