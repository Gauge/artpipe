import assert from 'node:assert/strict'
import { registerHooks } from 'node:module'
import { fileURLToPath, pathToFileURL } from 'node:url'

const three = fileURLToPath(new URL('../../tools/dev/review_ui', import.meta.url))
registerHooks({
  resolve(specifier, context, next) {
    const url = specifier.startsWith('/three/') ? pathToFileURL(three + specifier).href : specifier
    return next(url, context)
  },
})
const { openModel } = await import('../../tools/artpipe/viewer_ui/scene.js')
const stl = new DataView(new ArrayBuffer(134))
stl.setUint32(80, 1, true)
stl.setFloat32(92, 1, true)
stl.setFloat32(108, 1, true)
stl.setFloat32(124, 1, true)
const binaryPly = new DataView(new ArrayBuffer(49))
binaryPly.setFloat32(12, 1, true)
binaryPly.setFloat32(28, 1, true)
binaryPly.setUint8(36, 3)
binaryPly.setInt32(41, 1, true)
binaryPly.setInt32(45, 2, true)
const positions = '0 0 0\n1 0 0\n0 1 0\n'
const plyVertices = 'element vertex 3\nproperty float x\nproperty float y\nproperty float z\n'
const plyFaces = 'element face 1\nproperty list uchar int vertex_indices\n'
const assets = {
  obj: [
    ['o Triangle\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n', 1],
  ],
  stl: [
    ['solid t\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid t', 1],
    [stl.buffer, 1],
  ],
  ply: [
    [`ply\nformat ascii 1.0\n${plyVertices}${plyFaces}end_header\n${positions}3 0 1 2\n`, 1],
    [Buffer.concat([Buffer.from(`ply\nformat binary_little_endian 1.0\n${plyVertices}${plyFaces}end_header\n`),
      Buffer.from(binaryPly.buffer)]), 1],
    [`ply\nformat ascii 1.0\n${plyVertices}end_header\n${positions}`, 0],
  ],
}
for (const [format, files] of Object.entries(assets)) {
  for (const [file, triangles] of files) {
    globalThis.fetch = async () => new Response(file)
    const model = await openModel('file', { format })
    assert.equal(model.triangles, triangles, format)
    assert.equal(model.parts.length, 1, format)
    model.setParts(new Set([0]), 0.5)
    assert.equal(model.parts[0].node.visible, false)
    model.dispose()
  }
}
globalThis.fetch = async () => new Response('That is not a GLB file.')
await assert.rejects(openModel('file', { format: 'glb' }), /not a valid binary glTF/)
