import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { BoxXYXY, Pt } from '../api'
import { bboxOf, remap, type Obj } from '../editStore'

export type Tool = 'select' | 'box' | 'polygon'

type Handle = 'nw' | 'n' | 'ne' | 'e' | 'se' | 's' | 'sw' | 'w'
const HANDLES: Handle[] = ['nw', 'n', 'ne', 'e', 'se', 's', 'sw', 'w']

type Drag =
  | { kind: 'pan'; x: number; y: number; tx: number; ty: number; button: number }
  | { kind: 'move'; id: string; start: Pt; box: BoxXYXY; poly: Pt[] | null }
  | { kind: 'resize'; id: string; handle: Handle; box: BoxXYXY; poly: Pt[] | null }
  | { kind: 'vertex'; id: string; index: number; poly: Pt[] }
  | { kind: 'draw'; start: Pt; end: Pt }

const MIN_PX = 2

function resized(box: BoxXYXY, h: Handle, [x, y]: Pt): BoxXYXY {
  let [x0, y0, x1, y1] = box
  if (h.includes('w')) x0 = Math.min(x, x1 - MIN_PX)
  if (h.includes('e')) x1 = Math.max(x, x0 + MIN_PX)
  if (h.includes('n')) y0 = Math.min(y, y1 - MIN_PX)
  if (h.includes('s')) y1 = Math.max(y, y0 + MIN_PX)
  return [x0, y0, x1, y1]
}

function handlePos([x0, y0, x1, y1]: BoxXYXY, h: Handle): Pt {
  const x = h.includes('w') ? x0 : h.includes('e') ? x1 : (x0 + x1) / 2
  const y = h.includes('n') ? y0 : h.includes('s') ? y1 : (y0 + y1) / 2
  return [x, y]
}

/** Index to insert a new vertex at: after the start of the polygon edge nearest `p`. */
function nearestEdge(poly: Pt[], [px, py]: Pt): number {
  let best = 0, bestD = Infinity
  poly.forEach(([ax, ay], i) => {
    const [bx, by] = poly[(i + 1) % poly.length]
    const dx = bx - ax, dy = by - ay
    const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy || 1)))
    const d = (ax + t * dx - px) ** 2 + (ay + t * dy - py) ** 2
    if (d < bestD) { bestD = d; best = i + 1 }
  })
  return best
}

export default function ImageCanvas({
  src, width, height, objects, selectedId, colors, names, mouseMode, tool, showMasks, opacity,
  fitSignal, onSelect, onChange, onCheckpoint, onCreate, onToggleMode,
}: {
  src: string
  width: number
  height: number
  objects: Obj[]
  selectedId: string | null
  colors: Record<number, string>
  names: Record<number, string>
  mouseMode: 'edit' | 'navigate'
  tool: Tool
  showMasks: boolean
  opacity: number
  fitSignal: number
  onSelect: (id: string | null) => void
  /** Streams edits; never records undo history itself. */
  onChange: (id: string, patch: Partial<Obj>) => void
  /** Record an undo step: once per gesture, just before its first change. */
  onCheckpoint: () => void
  onCreate: (box: BoxXYXY, polygon: Pt[] | null) => void
  onToggleMode: () => void
}) {
  const boxRef = useRef<HTMLDivElement>(null)
  const svgRef = useRef<SVGSVGElement>(null)
  const [view, setView] = useState({ s: 1, tx: 0, ty: 0 })
  const [drag, setDrag] = useState<Drag | null>(null)
  const [draft, setDraft] = useState<Pt[]>([]) // polygon being drawn
  const [cursor, setCursor] = useState<Pt | null>(null)
  const panMoved = useRef(false)
  const gestureRecorded = useRef(false)

  // a drag records one undo step, and only once it actually changes something
  const dragChange = (id: string, patch: Partial<Obj>) => {
    if (!gestureRecorded.current) { onCheckpoint(); gestureRecorded.current = true }
    onChange(id, patch)
  }
  const recordedChange = (id: string, patch: Partial<Obj>) => { onCheckpoint(); onChange(id, patch) }

  const fit = useCallback(() => {
    const el = boxRef.current
    if (!el || !width || !height) return
    const s = Math.min(el.clientWidth / width, el.clientHeight / height) * 0.98
    setView({ s, tx: (el.clientWidth - width * s) / 2, ty: (el.clientHeight - height * s) / 2 })
  }, [width, height])

  // Refit on a new image size or on request (F); stepping through same-size frames keeps the zoom.
  useLayoutEffect(fit, [fit, fitSignal])
  useEffect(() => { setDraft([]) }, [tool, src])

  // React's onWheel is passive, so it cannot stop the page from scrolling.
  useEffect(() => {
    const el = boxRef.current
    if (!el) return
    const onWheel = (e: WheelEvent) => {
      e.preventDefault()
      const r = el.getBoundingClientRect()
      const mx = e.clientX - r.left, my = e.clientY - r.top
      const k = Math.pow(1.15, -e.deltaY / 100)
      setView(v => {
        const s = Math.min(40, Math.max(0.05, v.s * k))
        return { s, tx: mx - ((mx - v.tx) * s) / v.s, ty: my - ((my - v.ty) * s) / v.s }
      })
    }
    el.addEventListener('wheel', onWheel, { passive: false })
    return () => el.removeEventListener('wheel', onWheel)
  }, [])

  const toImg = useCallback((e: { clientX: number; clientY: number }): Pt => {
    const r = svgRef.current!.getBoundingClientRect()
    const x = (e.clientX - r.left - view.tx) / view.s
    const y = (e.clientY - r.top - view.ty) / view.s
    return [Math.max(0, Math.min(width, x)), Math.max(0, Math.min(height, y))]
  }, [view, width, height])

  const begin = (e: React.PointerEvent, d: Drag) => {
    e.stopPropagation()
    svgRef.current?.setPointerCapture(e.pointerId)
    panMoved.current = false
    gestureRecorded.current = false
    setDrag(d)
  }
  const pan = (e: React.PointerEvent) =>
    begin(e, { kind: 'pan', x: e.clientX, y: e.clientY, tx: view.tx, ty: view.ty, button: e.button })

  const closeDraft = useCallback(() => {
    if (draft.length >= 3) onCreate(bboxOf(draft), draft)
    setDraft([])
  }, [draft, onCreate])

  useEffect(() => {
    if (tool !== 'polygon') return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Enter') { e.preventDefault(); closeDraft() }
      if (e.key === 'Backspace') { e.preventDefault(); setDraft(d => d.slice(0, -1)) }
      // Ctrl+Z inside an unfinished polygon takes back the last point, not the last saved edit.
      // Capture phase + stopPropagation keeps it from also reaching the App's undo.
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z' && !e.shiftKey && draft.length) {
        e.preventDefault()
        e.stopPropagation()
        setDraft(d => d.slice(0, -1))
      }
    }
    window.addEventListener('keydown', onKey, true)
    return () => window.removeEventListener('keydown', onKey, true)
  }, [tool, closeDraft, draft.length])

  // ---------------------------------------------------------------- pointer
  const onBackgroundDown = (e: React.PointerEvent) => {
    if (e.button === 1 || e.button === 2 || mouseMode === 'navigate') return pan(e)
    if (e.button !== 0) return
    if (tool === 'box') {
      const p = toImg(e)
      return begin(e, { kind: 'draw', start: p, end: p })
    }
    if (tool === 'polygon') {
      const p = toImg(e)
      const first = draft[0]
      // clicking back on the first vertex closes the ring
      if (draft.length >= 3 && Math.hypot(p[0] - first[0], p[1] - first[1]) * view.s < 8) return closeDraft()
      setDraft(d => [...d, p])
      return
    }
    onSelect(null)
    pan(e)
  }

  const onObjectDown = (e: React.PointerEvent, o: Obj) => {
    if (e.button === 1 || tool !== 'select') return // bubble to the background: pan / draw
    if (e.button !== 0) return
    onSelect(o.localId)
    if (mouseMode === 'navigate') return pan(e)
    if (e.shiftKey && o.polygon && o.localId === selectedId) {
      const p = toImg(e)
      const i = nearestEdge(o.polygon, p)
      const poly = [...o.polygon.slice(0, i), p, ...o.polygon.slice(i)]
      recordedChange(o.localId, { polygon: poly, box: bboxOf(poly) })
      return begin(e, { kind: 'vertex', id: o.localId, index: i, poly })
    }
    begin(e, { kind: 'move', id: o.localId, start: toImg(e), box: o.box, poly: o.polygon })
  }

  const onVertexDown = (e: React.PointerEvent, o: Obj, i: number) => {
    if (e.button !== 0 || !o.polygon) return
    if (e.altKey) {
      e.stopPropagation()
      if (o.polygon.length > 3) {
        const poly = o.polygon.filter((_, k) => k !== i)
        recordedChange(o.localId, { polygon: poly, box: bboxOf(poly) })
      }
      return
    }
    begin(e, { kind: 'vertex', id: o.localId, index: i, poly: o.polygon })
  }

  const onMove = (e: React.PointerEvent) => {
    if (tool === 'polygon') setCursor(toImg(e))
    if (!drag) return
    if (drag.kind === 'pan') {
      if (Math.hypot(e.clientX - drag.x, e.clientY - drag.y) > 4) panMoved.current = true
      setView(v => ({ ...v, tx: drag.tx + e.clientX - drag.x, ty: drag.ty + e.clientY - drag.y }))
      return
    }
    const p = toImg(e)
    if (drag.kind === 'draw') return setDrag({ ...drag, end: p })
    if (drag.kind === 'move') {
      // clamp the shift so the box stays inside the image
      const [x0, y0, x1, y1] = drag.box
      const dx = Math.max(-x0, Math.min(width - x1, p[0] - drag.start[0]))
      const dy = Math.max(-y0, Math.min(height - y1, p[1] - drag.start[1]))
      if (!dx && !dy) return
      dragChange(drag.id, {
        box: [x0 + dx, y0 + dy, x1 + dx, y1 + dy],
        polygon: drag.poly?.map(([x, y]) => [x + dx, y + dy]) ?? null,
      })
    } else if (drag.kind === 'resize') {
      const box = resized(drag.box, drag.handle, p)
      dragChange(drag.id, { box, polygon: remap(drag.poly, drag.box, box) })
    } else if (drag.kind === 'vertex') {
      const poly = drag.poly.map((q, k) => (k === drag.index ? p : q))
      dragChange(drag.id, { polygon: poly, box: bboxOf(poly) })
    }
  }

  const onUp = () => {
    if (drag?.kind === 'draw') {
      const [ax, ay] = drag.start, [bx, by] = drag.end
      if (Math.abs(bx - ax) >= 3 && Math.abs(by - ay) >= 3) {
        onCreate([Math.min(ax, bx), Math.min(ay, by), Math.max(ax, bx), Math.max(ay, by)], null)
      }
    }
    // middle click without a drag toggles edit / navigate, as in the 3D annotator
    if (drag?.kind === 'pan' && drag.button === 1 && !panMoved.current) onToggleMode()
    setDrag(null)
  }

  // ---------------------------------------------------------------- render
  const k = 1 / view.s // one screen pixel, in image pixels
  const visible = objects
    .filter(o => !o.deleted || o.localId === selectedId)
    .sort((a, b) => (b.box[2] - b.box[0]) * (b.box[3] - b.box[1]) - (a.box[2] - a.box[0]) * (a.box[3] - a.box[1]))
  const selected = objects.find(o => o.localId === selectedId && !o.deleted) ?? null
  const cursorStyle = tool !== 'select' ? 'crosshair' : drag?.kind === 'pan' ? 'grabbing'
    : mouseMode === 'navigate' ? 'grab' : 'default'

  return (
    <div className="image-canvas" ref={boxRef} style={{ cursor: cursorStyle }}>
      <svg
        ref={svgRef}
        width="100%"
        height="100%"
        onPointerDown={onBackgroundDown}
        onPointerMove={onMove}
        onPointerUp={onUp}
        onPointerCancel={onUp}
        onPointerLeave={() => setCursor(null)}
        onDoubleClick={() => tool === 'polygon' && closeDraft()}
        onContextMenu={e => e.preventDefault()}
      >
        <g transform={`translate(${view.tx} ${view.ty}) scale(${view.s})`}>
          <image href={src} width={width} height={height} style={{ imageRendering: view.s > 3 ? 'pixelated' : 'auto' }} />
          {visible.map(o => {
            const c = colors[o.cls] ?? '#fff'
            const sel = o.localId === selectedId
            const [x0, y0, x1, y1] = o.box
            return (
              <g key={o.localId} opacity={o.deleted ? 0.35 : 1} onPointerDown={e => onObjectDown(e, o)}
                 style={{ cursor: tool === 'select' && mouseMode === 'edit' ? 'move' : undefined }}>
                {o.polygon && (
                  <polygon
                    points={o.polygon.map(p => p.join(',')).join(' ')}
                    fill={showMasks ? c : 'transparent'}
                    fillOpacity={showMasks ? opacity : 0}
                    stroke={c}
                    strokeWidth={(sel ? 2 : 1) * k}
                    strokeDasharray={o.deleted ? `${4 * k} ${3 * k}` : undefined}
                  />
                )}
                <rect
                  x={x0} y={y0} width={x1 - x0} height={y1 - y0}
                  fill={o.polygon ? 'transparent' : c}
                  fillOpacity={o.polygon || !showMasks ? 0 : opacity * 0.5}
                  stroke={c}
                  strokeWidth={(sel ? 2.5 : 1.5) * k}
                  strokeDasharray={o.deleted ? `${4 * k} ${3 * k}` : undefined}
                />
                <text x={x0} y={y0 - 3 * k} fontSize={12 * k} fill={c} stroke="#000" strokeWidth={3 * k}
                      paintOrder="stroke" style={{ pointerEvents: 'none', userSelect: 'none' }}>
                  {names[o.cls] ?? o.cls}{o.added ? ' (new)' : ''}
                </text>
              </g>
            )
          })}

          {selected && tool === 'select' && mouseMode === 'edit' && (
            <g>
              {HANDLES.map(h => {
                const [hx, hy] = handlePos(selected.box, h)
                return (
                  <rect key={h} className={`handle handle-${h}`}
                        x={hx - 4 * k} y={hy - 4 * k} width={8 * k} height={8 * k} strokeWidth={k}
                        onPointerDown={e => e.button === 0 &&
                          begin(e, { kind: 'resize', id: selected.localId, handle: h, box: selected.box, poly: selected.polygon })} />
                )
              })}
              {selected.polygon?.map(([vx, vy], i) => (
                <circle key={i} className="vertex" cx={vx} cy={vy} r={3.5 * k} strokeWidth={k}
                        onPointerDown={e => onVertexDown(e, selected, i)} />
              ))}
            </g>
          )}

          {drag?.kind === 'draw' && (
            <rect className="draft"
                  x={Math.min(drag.start[0], drag.end[0])} y={Math.min(drag.start[1], drag.end[1])}
                  width={Math.abs(drag.end[0] - drag.start[0])} height={Math.abs(drag.end[1] - drag.start[1])}
                  strokeWidth={1.5 * k} strokeDasharray={`${5 * k} ${3 * k}`} />
          )}
          {draft.length > 0 && (
            <g className="draft">
              <polyline points={[...draft, ...(cursor ? [cursor] : [])].map(p => p.join(',')).join(' ')}
                        strokeWidth={1.5 * k} strokeDasharray={`${5 * k} ${3 * k}`} />
              {draft.map(([x, y], i) => <circle key={i} cx={x} cy={y} r={3 * k} strokeWidth={k} />)}
            </g>
          )}
        </g>
      </svg>
    </div>
  )
}
