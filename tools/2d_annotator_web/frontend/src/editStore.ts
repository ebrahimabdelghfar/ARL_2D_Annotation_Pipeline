import { useCallback, useRef, useState } from 'react'
import { fetchLabels, type BoxXYXY, type Pt, type WireObject } from './api'

// Same design as the 3D annotator's store: the edited objects ARE the state, so frame navigation
// only changes which entry is shown and nothing is refetched over an unsaved edit.

export interface Obj {
  localId: string
  cls: number
  polygon: Pt[] | null
  box: BoxXYXY
  deleted: boolean
  added: boolean
}

interface Frame {
  width: number
  height: number
  original: Map<string, Obj>
  objects: Obj[]
  reviewed: string | null
}

const EPS = 1e-3
const near = (a: number[], b: number[]) => a.length === b.length && a.every((v, i) => Math.abs(v - b[i]) <= EPS)

export function isChanged(o: Obj, original: Obj | undefined): boolean {
  if (!original || o.deleted) return true
  if (o.cls !== original.cls || !near(o.box, original.box)) return true
  if (!o.polygon || !original.polygon) return o.polygon !== original.polygon
  return !near(o.polygon.flat(), original.polygon.flat())
}

export function bboxOf(poly: Pt[]): BoxXYXY {
  const xs = poly.map(p => p[0]), ys = poly.map(p => p[1])
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)]
}

/** Map a polygon from one box onto another, so resizing a box drags its mask along. */
export function remap(poly: Pt[] | null, a: BoxXYXY, b: BoxXYXY): Pt[] | null {
  if (!poly) return null
  const sx = (b[2] - b[0]) / Math.max(a[2] - a[0], 1e-6)
  const sy = (b[3] - b[1]) / Math.max(a[3] - a[1], 1e-6)
  return poly.map(([x, y]) => [b[0] + (x - a[0]) * sx, b[1] + (y - a[1]) * sy])
}

let seq = 0
const newId = () => `o${++seq}`
const HISTORY = 200 // undo steps kept per frame

export function useEditStore() {
  const [frames, setFrames] = useState<Record<string, Frame>>({})
  // Frames explicitly marked reviewed with no object change: they still have to be saved.
  const [accepted, setAccepted] = useState<Set<string>>(new Set())
  const [error, setError] = useState<string | null>(null)
  const loaded = useRef<Set<string>>(new Set())
  const inflight = useRef<Record<string, Promise<void>>>({})
  // Undo is per frame. A snapshot is just the frame's objects array: every edit builds a new one,
  // so an old array is never mutated. `framesRef` lets a checkpoint read the state synchronously.
  const framesRef = useRef(frames)
  framesRef.current = frames
  const undoStack = useRef<Record<string, Obj[][]>>({})
  const redoStack = useRef<Record<string, Obj[][]>>({})
  const [, setHistoryTick] = useState(0)

  const ensureFrame = useCallback((id: string): Promise<void> => {
    if (!id || loaded.current.has(id)) return Promise.resolve()
    const pending = inflight.current[id]
    if (pending) return pending
    const request = fetchLabels(id)
      .then(f => {
        const objects: Obj[] = f.objects.map(o => ({
          localId: newId(), cls: o.cls, polygon: o.polygon, box: o.box, deleted: false, added: false,
        }))
        loaded.current.add(id)
        setFrames(prev => ({
          ...prev,
          [id]: {
            width: f.width, height: f.height, reviewed: f.reviewed, objects,
            original: new Map(objects.map(o => [o.localId, { ...o }])),
          },
        }))
      })
      .catch(err => setError(String(err)))
      .finally(() => { delete inflight.current[id] })
    inflight.current[id] = request
    return request
  }, [])

  /** Remember the frame as it is now, so the next edit can be undone. A drag calls this once, at
   *  its first real movement, and then streams its updates with `record = false`. */
  const checkpoint = useCallback((id: string) => {
    const f = framesRef.current[id]
    if (!f) return
    const stack = (undoStack.current[id] ??= [])
    stack.push(f.objects)
    if (stack.length > HISTORY) stack.shift()
    redoStack.current[id] = []
    setHistoryTick(t => t + 1)
  }, [])

  const setObjects = useCallback((id: string, objects: Obj[]) =>
    setFrames(prev => (prev[id] ? { ...prev, [id]: { ...prev[id], objects } } : prev)), [])

  const step = useCallback((id: string, from: typeof undoStack, to: typeof undoStack): boolean => {
    const f = framesRef.current[id]
    const snapshot = from.current[id]?.pop()
    if (!f || !snapshot) return false
    ;(to.current[id] ??= []).push(f.objects)
    setObjects(id, snapshot)
    setHistoryTick(t => t + 1)
    return true
  }, [setObjects])

  const undo = useCallback((id: string) => step(id, undoStack, redoStack), [step])
  const redo = useCallback((id: string) => step(id, redoStack, undoStack), [step])

  const mutate = useCallback((id: string, fn: (objs: Obj[]) => Obj[], record = true) => {
    if (record) checkpoint(id)
    setFrames(prev => {
      const f = prev[id]
      return f ? { ...prev, [id]: { ...f, objects: fn(f.objects) } } : prev
    })
  }, [checkpoint])

  const update = useCallback((id: string, localId: string, patch: Partial<Obj>, record = true) =>
    mutate(id, objs => objs.map(o => (o.localId === localId ? { ...o, ...patch } : o)), record), [mutate])

  /** A tombstone, not a splice, so Restore works; an object added this session just goes. */
  const setDeleted = useCallback((id: string, localId: string, deleted: boolean) =>
    mutate(id, objs => objs.flatMap(o => {
      if (o.localId !== localId) return [o]
      if (o.added && deleted) return []
      return [{ ...o, deleted }]
    })), [mutate])

  const add = useCallback((id: string, cls: number, box: BoxXYXY, polygon: Pt[] | null): string => {
    const localId = newId()
    mutate(id, objs => [...objs, { localId, cls, box, polygon, deleted: false, added: true }])
    return localId
  }, [mutate])

  const revert = useCallback((id: string, localId: string) => {
    const o = framesRef.current[id]?.original.get(localId)
    if (o) mutate(id, objs => objs.map(x => (x.localId === localId ? { ...o } : x)))
  }, [mutate])

  const revertFrame = useCallback((id: string) => {
    const f = framesRef.current[id]
    if (f) mutate(id, () => [...f.original.values()].map(o => ({ ...o })))
    setAccepted(prev => { const s = new Set(prev); s.delete(id); return s })
  }, [mutate])

  const accept = useCallback((id: string) => setAccepted(prev => new Set(prev).add(id)), [])

  const dirtyFrames = new Set<string>()
  let dirtyObjects = 0
  for (const [id, f] of Object.entries(frames)) {
    const n = f.objects.filter(o => isChanged(o, f.original.get(o.localId))).length
    if (n) { dirtyFrames.add(id); dirtyObjects += n }
  }
  for (const id of accepted) dirtyFrames.add(id)

  /** A frame is saved whole: its surviving objects replace both label files. */
  const pendingFrames = (): { id: string; objects: WireObject[] }[] =>
    [...dirtyFrames].filter(id => frames[id]).map(id => ({
      id,
      objects: frames[id].objects.filter(o => !o.deleted)
        .map(o => ({ cls: o.cls, polygon: o.polygon, box: o.box })),
    }))

  const clearAfterSave = useCallback(() => {
    loaded.current = new Set()
    undoStack.current = {}
    redoStack.current = {}
    setFrames({})
    setAccepted(new Set())
  }, [])

  return {
    frame: useCallback((id: string): Frame | undefined => frames[id], [frames]),
    ensureFrame, update, setDeleted, add, revert, revertFrame, accept, checkpoint, undo, redo,
    canUndo: (id: string) => !!undoStack.current[id]?.length,
    canRedo: (id: string) => !!redoStack.current[id]?.length,
    dirtyFrames, dirtyObjects, pendingFrames, clearAfterSave, error,
  }
}
