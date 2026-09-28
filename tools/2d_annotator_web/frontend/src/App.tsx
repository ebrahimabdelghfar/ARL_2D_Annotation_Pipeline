import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  classColors, errorMessage, fetchClasses, fetchFrames, fetchHealth, fetchScenes, imageUrl, saveFrames,
  type BoxXYXY, type ClassInfo, type FrameRef, type Health, type Pt, type Scene,
} from './api'
import { remap, useEditStore, type Obj } from './editStore'
import ImageCanvas, { type Tool } from './components/ImageCanvas'
import DatasetImport from './components/DatasetImport'

// `new Image().src` is fire-and-forget; remember what was asked for so the lookahead does not
// re-request the same frames on every step (the 3D annotator measured 473 MB in 20 s without it).
const requestedImages = new Set<string>()
const LOOKAHEAD = 3

export default function App() {
  const [health, setHealth] = useState<Health | null>(null)
  const [classes, setClasses] = useState<ClassInfo[]>([])
  const [scenes, setScenes] = useState<Scene[]>([])
  const [scene, setScene] = useState<string | null>(null)
  const [group, setGroup] = useState('')
  const [groupFrames, setGroupFrames] = useState<Record<string, FrameRef[]>>({})
  const [frameIndex, setFrameIndex] = useState(0)
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [mouseMode, setMouseMode] = useState<'edit' | 'navigate'>('edit')
  const [tool, setTool] = useState<Tool>('select')
  const [showMasks, setShowMasks] = useState(true)
  const [opacity, setOpacity] = useState(0.35)
  const [newCls, setNewCls] = useState<number | null>(null)
  const [fitSignal, setFitSignal] = useState(0)
  const [isPlaying, setIsPlaying] = useState(false)
  const [playbackSpeed, setPlaybackSpeed] = useState(2)
  const [status, setStatus] = useState<{ kind: 'ok' | 'err' | 'busy'; text: string } | null>(null)
  const [frameDraft, setFrameDraft] = useState<string | null>(null)
  const [importing, setImporting] = useState(false)
  const frameInputRef = useRef<HTMLInputElement>(null)
  const frameJumpCancelled = useRef(false)

  const store = useEditStore()
  const frames = useMemo(() => groupFrames[group] ?? [], [groupFrames, group])
  const current = frames[frameIndex]
  const fid = current?.id ?? ''
  const frame = fid ? store.frame(fid) : undefined
  const objects = useMemo(() => frame?.objects ?? [], [frame])
  const selected = objects.find(o => o.localId === selectedId) ?? null

  const colors = useMemo(() => classColors(classes), [classes])
  const names = useMemo(() => Object.fromEntries(classes.map(c => [c.id, c.name])), [classes])
  const usedClasses = classes.filter(c => c.used)
  const otherClasses = classes.filter(c => !c.used)
  const addCls = newCls ?? usedClasses[0]?.id ?? classes[0]?.id ?? 0

  // ---------------------------------------------------------------- loading
  useEffect(() => {
    fetchHealth()
      .then(h => {
        setHealth(h)
        if (!h.ok) return
        return Promise.all([
          fetchClasses().then(setClasses),
          fetchScenes().then(list => {
            setScenes(list)
            setScene(list[0]?.name ?? null)
          }),
        ])
      })
      .catch(err => setStatus({ kind: 'err', text: errorMessage(err) }))
  }, [])

  const loadSceneFrames = useCallback((name: string) => {
    const sc = scenes.find(s => s.name === name)
    if (!sc) return Promise.resolve()
    return Promise.all(sc.groups.map(g => fetchFrames(name, g.name).then(f => [g.name, f] as const)))
      .then(entries => setGroupFrames(Object.fromEntries(entries)))
  }, [scenes])

  useEffect(() => {
    if (!scene) return
    const sc = scenes.find(s => s.name === scene)
    setGroup(sc?.groups[0]?.name ?? '')
    setFrameIndex(0)
    setSelectedId(null)
    loadSceneFrames(scene).catch(err => setStatus({ kind: 'err', text: errorMessage(err) }))
  }, [scene, scenes, loadSceneFrames])

  useEffect(() => {
    if (!fid) return
    store.ensureFrame(fid)
    setSelectedId(null)
    for (let i = 1; i <= LOOKAHEAD; i++) {
      const next = frames[frameIndex + i]
      if (!next) break
      store.ensureFrame(next.id)
      if (!requestedImages.has(next.id)) {
        requestedImages.add(next.id)
        new Image().src = imageUrl(next.id)
      }
    }
  }, [fid, store.ensureFrame])

  // groups of an image-folder scene need not have equal lengths
  useEffect(() => {
    if (frames.length && frameIndex >= frames.length) setFrameIndex(frames.length - 1)
  }, [frames.length, frameIndex])

  // ---------------------------------------------------------------- navigation
  const goTo = useCallback(
    (i: number) => setFrameIndex(Math.max(0, Math.min(frames.length - 1, i))),
    [frames.length],
  )

  const commitFrameDraft = useCallback(() => {
    const text = frameDraft
    const abort = frameJumpCancelled.current
    frameJumpCancelled.current = false
    setFrameDraft(null)
    if (abort || text === null || text === '') return
    const parsed = Number.parseInt(text, 10)
    if (Number.isFinite(parsed)) goTo(parsed)
  }, [frameDraft, goTo])

  const beginFrameJump = useCallback((digit: string) => {
    setFrameDraft(digit)
    frameInputRef.current?.focus()
  }, [])

  // Waits for the next image before stepping, so slow loads show as a pause, not a blank frame.
  const frameRef = useRef(frameIndex)
  frameRef.current = frameIndex
  useEffect(() => {
    if (!isPlaying || !frames.length) return
    const period = 1000 / playbackSpeed
    let timer = 0
    const tick = () => {
      const i = frameRef.current
      if (i >= frames.length - 1) return setIsPlaying(false)
      const img = new Image()
      img.src = imageUrl(frames[i + 1].id)
      const step = () => { setFrameIndex(i + 1); timer = window.setTimeout(tick, period) }
      if (img.complete) step()
      else { img.onload = step; img.onerror = step }
    }
    timer = window.setTimeout(tick, period)
    return () => window.clearTimeout(timer)
  }, [isPlaying, playbackSpeed, frames])

  const chooseScene = useCallback((name: string) => {
    if (name === scene) return
    if (store.dirtyFrames.size &&
        !window.confirm(`${store.dirtyFrames.size} unsaved frame(s) will be discarded. Switch scene?`)) return
    store.clearAfterSave()
    setScene(name)
  }, [scene, store])

  const cycleObject = useCallback((step: 1 | -1) => {
    const live = objects.filter(o => !o.deleted)
    if (!live.length) return
    const i = live.findIndex(o => o.localId === selectedId)
    setSelectedId(live[(i + step + live.length) % live.length].localId)
  }, [objects, selectedId])

  // ---------------------------------------------------------------- editing
  const patch = useCallback((localId: string, p: Partial<Obj>) => store.update(fid, localId, p), [store, fid])
  // the canvas records its own undo steps (one per gesture) through onCheckpoint
  const streamPatch = useCallback((localId: string, p: Partial<Obj>) => store.update(fid, localId, p, false), [store, fid])

  const create = useCallback((box: BoxXYXY, polygon: Pt[] | null) => {
    if (!fid) return
    setSelectedId(store.add(fid, addCls, box, polygon))
    setTool('select')
  }, [store, fid, addCls])

  const toggleDelete = useCallback(() => {
    if (!selected) return
    store.setDeleted(fid, selected.localId, !selected.deleted)
    if (selected.added) setSelectedId(null)
  }, [selected, store, fid])

  const setClass = useCallback((cls: number) => {
    if (selected) patch(selected.localId, { cls })
    setNewCls(cls) // the next object drawn gets the class last picked
  }, [selected, patch])

  // ---------------------------------------------------------------- save
  const save = useCallback(() => {
    const edits = store.pendingFrames()
    if (!edits.length) return setStatus({ kind: 'ok', text: 'Nothing changed.' })
    setStatus({ kind: 'busy', text: `Saving ${edits.length} frame(s)…` })
    saveFrames(edits)
      .then(r => {
        setStatus({ kind: 'ok', text: `Saved to ${r.version}: ${r.frames} frame(s), ${r.objects} object(s).` })
        store.clearAfterSave()
        setSelectedId(null)
        fetchHealth().then(setHealth).catch(() => undefined)
        fetchClasses().then(setClasses).catch(() => undefined)
        if (scene) loadSceneFrames(scene).catch(() => undefined)
      })
      .catch(err => setStatus({ kind: 'err', text: errorMessage(err) }))
  }, [store, scene, loadSceneFrames])

  const dirtyCount = store.dirtyFrames.size
  useEffect(() => {
    if (!dirtyCount) return
    const warn = (e: BeforeUnloadEvent) => e.preventDefault()
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [dirtyCount])

  const beginImport = useCallback(() => {
    if (dirtyCount && !window.confirm(`${dirtyCount} unsaved frame(s) will be discarded. Import a dataset?`)) return
    setImporting(true)
  }, [dirtyCount])

  // ---------------------------------------------------------------- keyboard
  const shortcuts = useRef({ goTo, frameIndex, toggleDelete, save, beginFrameJump, cycleObject, fid, tool, store })
  shortcuts.current = { goTo, frameIndex, toggleDelete, save, beginFrameJump, cycleObject, fid, tool, store }

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null
      if (target && (target.isContentEditable ||
        ['INPUT', 'SELECT', 'TEXTAREA', 'BUTTON'].includes(target.tagName))) return
      const s = shortcuts.current
      if (e.ctrlKey && e.key.toLowerCase() === 's') {
        e.preventDefault()
        return s.save()
      }
      const k = e.key.toLowerCase()
      if ((e.ctrlKey || e.metaKey) && (k === 'y' || (k === 'z' && e.shiftKey))) {
        e.preventDefault()
        return s.fid && s.store.redo(s.fid)
      }
      if ((e.ctrlKey || e.metaKey) && k === 'z') {
        e.preventDefault()
        return s.fid && s.store.undo(s.fid)
      }
      if (e.ctrlKey || e.metaKey || e.altKey) return
      if (/^[0-9]$/.test(e.key)) {
        e.preventDefault()
        return s.beginFrameJump(e.key)
      }
      // Enter / Backspace belong to the polygon being drawn (ImageCanvas)
      if (s.tool === 'polygon' && (e.key === 'Enter' || e.key === 'Backspace')) return
      const keys: Record<string, () => void> = {
        ArrowLeft: () => s.goTo(s.frameIndex - 1),
        ArrowRight: () => s.goTo(s.frameIndex + 1),
        Tab: () => s.cycleObject(e.shiftKey ? -1 : 1),
        q: () => setMouseMode(m => (m === 'edit' ? 'navigate' : 'edit')),
        b: () => setTool('box'),
        p: () => setTool('polygon'),
        Escape: () => (s.tool !== 'select' ? setTool('select') : setSelectedId(null)),
        x: s.toggleDelete,
        Delete: s.toggleDelete,
        f: () => setFitSignal(n => n + 1),
        h: () => setShowMasks(v => !v),
        a: () => s.fid && s.store.accept(s.fid),
        ' ': () => setIsPlaying(v => !v),
      }
      const action = keys[e.key]
      if (action) {
        e.preventDefault()
        action()
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [])

  // ---------------------------------------------------------------- render
  const importModal = importing ? (
    <DatasetImport
      startPath={health?.dataroot ?? ''}
      onClose={() => setImporting(false)}
      onLoaded={() => window.location.reload()}
    />
  ) : null

  if (health && !health.ok) {
    return (
      <div className="fatal">
        <h2>No dataset loaded</h2>
        <p>{health.error}</p>
        <p className="muted">
          Looked in <code>{health.dataroot}</code> for <code>{health.source_version}</code>.
        </p>
        <button className="button" onClick={() => setImporting(true)}>Import dataset…</button>
        {importModal}
      </div>
    )
  }

  const sceneInfo = scenes.find(s => s.name === scene)
  const live = objects.filter(o => !o.deleted)

  return (
    <div className="app-container">
      <header className="header">
        <div className="brand">
          <img src="/api/logo" alt="" />
          <h2>Micropilot 2D Annotator</h2>
          {health && (
            <span className="muted small">
              {health.version === health.to_version
                ? `${health.version} · reviewing${health.source_version !== health.version ? ` (source ${health.source_version})` : ' in place'}`
                : `${health.version} → ${health.to_version}`}
              {' · '}{health.n_scenes} scene{health.n_scenes === 1 ? '' : 's'} · {health.n_images} images
              {' · '}{health.n_reviewed} reviewed
            </span>
          )}
        </div>
        <div className="header-actions">
          {status && <span className={`status status-${status.kind}`}>{status.text}</span>}
          {dirtyCount > 0 && <span className="badge-dirty">{dirtyCount} unsaved</span>}
          <button className="button button-secondary" onClick={beginImport}>Import dataset…</button>
          <button className="button" onClick={save} disabled={dirtyCount === 0}>
            Save {dirtyCount > 0 ? `(${dirtyCount})` : ''}
          </button>
        </div>
      </header>
      {importModal}

      <div className="main-content">
        <aside className="sidebar">
          <section className="panel-section">
            <h3>Scene {scenes.findIndex(s => s.name === scene) + 1} / {scenes.length}</h3>
            <select value={scene ?? ''} onChange={e => chooseScene(e.target.value)} style={{ width: '100%' }}>
              {scenes.map(s => (
                <option key={s.name} value={s.name}>
                  {s.name} ({s.groups.reduce((n, g) => n + g.n, 0)})
                </option>
              ))}
            </select>
            {sceneInfo && sceneInfo.groups.length > 1 && (
              <div className="group-buttons">
                {sceneInfo.groups.map(g => (
                  <button key={g.name} className={`button ${g.name === group ? '' : 'button-secondary'}`}
                          onClick={() => setGroup(g.name)}>
                    {g.name || '(root)'}
                  </button>
                ))}
              </div>
            )}
          </section>

          <section className="panel-section">
            <h3 className="frame-heading">
              Frame
              <input
                ref={frameInputRef}
                className="frame-jump"
                type="number"
                min={0}
                max={Math.max(0, frames.length - 1)}
                value={frameDraft ?? frameIndex}
                onChange={e => setFrameDraft(e.target.value)}
                onFocus={e => e.target.select()}
                onKeyDown={e => {
                  if (e.key === 'Enter') (e.target as HTMLInputElement).blur()
                  if (e.key === 'Escape') {
                    frameJumpCancelled.current = true
                    ;(e.target as HTMLInputElement).blur()
                  }
                }}
                onBlur={commitFrameDraft}
              />
              / {Math.max(0, frames.length - 1)}
            </h3>
            <input type="range" min={0} max={Math.max(0, frames.length - 1)} value={frameIndex}
                   onChange={e => goTo(Number(e.target.value))} style={{ width: '100%' }} />
            <div className="muted small ellipsis" title={fid}>{fid || '—'}</div>
            <div className="muted small">
              {current ? `${live.length} objects · ` : ''}
              {frame?.reviewed ? <span className="ok-text">reviewed {frame.reviewed.replace('T', ' ')}</span>
                : store.dirtyFrames.has(fid) ? 'unsaved changes' : 'not reviewed'}
            </div>
            <div className="row" style={{ marginTop: 8 }}>
              <button className="button button-secondary" style={{ flex: 1 }} disabled={!fid}
                      onClick={() => store.accept(fid)} title="Save this frame as reviewed even if nothing changed">
                ✓ Mark reviewed (A)
              </button>
              <button className="button button-secondary" disabled={!store.dirtyFrames.has(fid)}
                      onClick={() => { store.revertFrame(fid); setSelectedId(null) }}>
                Revert frame
              </button>
            </div>
            <div className="row" style={{ marginTop: 6 }}>
              <button className="button button-secondary" style={{ flex: 1 }} disabled={!store.canUndo(fid)}
                      onClick={() => store.undo(fid)}>↶ Undo (Ctrl+Z)</button>
              <button className="button button-secondary" style={{ flex: 1 }} disabled={!store.canRedo(fid)}
                      onClick={() => store.redo(fid)}>↷ Redo (Ctrl+Y)</button>
            </div>
            {dirtyCount > 0 && (
              <div className="muted small" style={{ marginTop: 6 }}>
                unsaved: {[...store.dirtyFrames].map(id => id.split('/').slice(-2).join('/')).join(', ')}
              </div>
            )}
          </section>

          <section className="panel-section">
            <h3>Objects ({live.length})</h3>
            <div className="list">
              {objects.map(o => (
                <div
                  key={o.localId}
                  className={`list-item${o.localId === selectedId ? ' selected' : ''}${o.deleted ? ' deleted' : ''}`}
                  onClick={() => setSelectedId(o.localId)}
                >
                  <span className="swatch" style={{ background: colors[o.cls] }} />
                  <span className="grow">{names[o.cls] ?? o.cls}</span>
                  <span className="muted small">
                    {o.polygon ? 'mask' : 'box'} · {Math.round(o.box[2] - o.box[0])}×{Math.round(o.box[3] - o.box[1])}
                  </span>
                  {o.added && <span className="chip chip-new">new</span>}
                </div>
              ))}
              {!objects.length && <div className="muted small">No objects in this frame.</div>}
            </div>
            <label className="field">
              <span>new as</span>
              <ClassSelect value={addCls} used={usedClasses} other={otherClasses} onChange={setNewCls} />
            </label>
            <div className="row">
              <button className={`button ${tool === 'box' ? '' : 'button-secondary'}`} style={{ flex: 1 }}
                      onClick={() => setTool(t => (t === 'box' ? 'select' : 'box'))}>+ Box (B)</button>
              <button className={`button ${tool === 'polygon' ? '' : 'button-secondary'}`} style={{ flex: 1 }}
                      onClick={() => setTool(t => (t === 'polygon' ? 'select' : 'polygon'))}>+ Polygon (P)</button>
            </div>
            {tool === 'polygon' && (
              <div className="muted small" style={{ marginTop: 6 }}>
                click to add points · click the first point, double-click or Enter to close ·
                Backspace removes the last · Esc cancels
              </div>
            )}
          </section>

          {selected && (
            <section className="panel-section">
              <div className="row-between">
                <h3>Selected</h3>
                <button className="button button-danger" onClick={toggleDelete}>
                  {selected.deleted ? 'Restore' : 'Delete (X)'}
                </button>
              </div>
              <label className="field">
                <span>Class</span>
                <ClassSelect value={selected.cls} used={usedClasses} other={otherClasses} onChange={setClass} />
              </label>
              <NumberQuad
                values={selected.box}
                onChange={box => patch(selected.localId, { box, polygon: remap(selected.polygon, selected.box, box) })}
              />
              <div className="muted small" style={{ marginTop: 10 }}>
                {selected.polygon
                  ? <>mask: <strong>{selected.polygon.length}</strong> vertices · drag a vertex ·
                      Shift+click an edge adds one · Alt+click deletes one</>
                  : 'box only (no mask)'}
              </div>
              {selected.polygon && (
                <button className="button button-secondary wide"
                        onClick={() => patch(selected.localId, { polygon: null })}>
                  Remove mask (keep box)
                </button>
              )}
              <button className="button button-secondary wide" disabled={selected.added}
                      onClick={() => store.revert(fid, selected.localId)}>
                Revert this object
              </button>
            </section>
          )}
        </aside>

        <main className="viewport">
          <div className="canvas-container">
            {frame && current ? (
              <ImageCanvas
                src={imageUrl(fid)}
                width={frame.width}
                height={frame.height}
                objects={objects}
                selectedId={selectedId}
                colors={colors}
                names={names}
                mouseMode={mouseMode}
                tool={tool}
                showMasks={showMasks}
                opacity={opacity}
                fitSignal={fitSignal}
                onSelect={setSelectedId}
                onChange={streamPatch}
                onCheckpoint={() => store.checkpoint(fid)}
                onCreate={create}
                onToggleMode={() => setMouseMode(m => (m === 'edit' ? 'navigate' : 'edit'))}
              />
            ) : (
              <div className="placeholder">{frames.length ? 'Loading…' : 'No images in this group.'}</div>
            )}
            <div className="overlay-controls">
              <span className="mouse-mode">
                {(['edit', 'navigate'] as const).map(m => (
                  <button key={m} className={`button ${mouseMode === m ? '' : 'button-secondary'}`}
                          onClick={() => setMouseMode(m)}
                          title={m === 'edit' ? 'Drag objects, handles and vertices' : 'Any drag pans; click still selects'}>
                    {m === 'edit' ? 'Edit' : 'Navigate'}
                  </button>
                ))}
              </span>
              <label>
                <input type="checkbox" checked={showMasks} onChange={e => setShowMasks(e.target.checked)} />
                masks (H)
              </label>
              <label>
                opacity
                <input type="range" min={0} max={0.9} step={0.05} value={opacity}
                       onChange={e => setOpacity(Number(e.target.value))} />
              </label>
              <button className="button button-secondary" onClick={() => setFitSignal(n => n + 1)}>Fit (F)</button>
              <span>wheel zoom · right/middle drag pan</span>
            </div>
          </div>

          {sceneInfo && sceneInfo.groups.length > 1 && (
            <div className="cameras-strip">
              {sceneInfo.groups.map(g => {
                const ref = groupFrames[g.name]?.[Math.min(frameIndex, (groupFrames[g.name]?.length ?? 1) - 1)]
                if (!ref) return null
                return (
                  <div key={g.name} className={`camera-view${g.name === group ? ' active' : ''}`}
                       onClick={() => setGroup(g.name)}>
                    <img src={imageUrl(ref.id)} alt={g.name} loading="lazy" />
                    <span className="camera-label">{g.name} · {ref.n_objects}{ref.reviewed ? ' · ✓' : ''}</span>
                  </div>
                )
              })}
            </div>
          )}

          <div className="media-player">
            <button className="button" onClick={() => goTo(frameIndex - 1)}>‹ Prev</button>
            <button className={`button ${isPlaying ? 'button-secondary' : ''}`} onClick={() => setIsPlaying(p => !p)}>
              {isPlaying ? 'Pause' : 'Play'}
            </button>
            <button className="button" onClick={() => goTo(frameIndex + 1)}>Next ›</button>
            <label className="small">
              speed
              <select value={playbackSpeed} onChange={e => setPlaybackSpeed(Number(e.target.value))}>
                {[1, 2, 5, 10].map(v => <option key={v} value={v}>{v} FPS</option>)}
              </select>
            </label>
            <div className="grow" />
            <span className="muted small">
              ←/→ frame · 0-9 jump · Space play · Tab next object · Q edit/navigate · B box · P polygon ·
              X delete · A mark reviewed · H masks · F fit · Esc cancel · Ctrl+Z / Ctrl+Y undo / redo · Ctrl+S save
            </span>
          </div>
        </main>
      </div>
    </div>
  )
}

function ClassSelect({ value, used, other, onChange }: {
  value: number
  used: ClassInfo[]
  other: ClassInfo[]
  onChange: (cls: number) => void
}) {
  return (
    <select value={value} onChange={e => onChange(Number(e.target.value))}>
      <optgroup label="in this dataset">
        {used.map(c => <option key={c.id} value={c.id}>{c.id} · {c.name}</option>)}
      </optgroup>
      <optgroup label="other classes">
        {other.map(c => <option key={c.id} value={c.id}>{c.id} · {c.name}</option>)}
      </optgroup>
    </select>
  )
}

/** Box corners in pixels. Commits on blur / Enter, never per keystroke, and never NaN — same
 *  rules as the 3D annotator's NumberTriplet. */
function NumberQuad({ values, onChange }: { values: BoxXYXY; onChange: (v: BoxXYXY) => void }) {
  const [draft, setDraft] = useState<Record<number, string>>({})
  const cancelled = useRef(false)
  const labels = ['X0', 'Y0', 'X1', 'Y1']
  return (
    <div className="triplet">
      <strong>Box (px)</strong>
      <div className="quad">
        {values.map((value, i) => (
          <div className="prop-row" key={i}>
            <label>{labels[i]}</label>
            <input
              type="number"
              step="1"
              value={draft[i] ?? value.toFixed(1)}
              onChange={e => setDraft(d => ({ ...d, [i]: e.target.value }))}
              onKeyDown={e => {
                if (e.key === 'Enter') (e.target as HTMLInputElement).blur()
                if (e.key === 'Escape') {
                  cancelled.current = true
                  ;(e.target as HTMLInputElement).blur()
                }
              }}
              onBlur={() => {
                const text = draft[i]
                const abort = cancelled.current
                cancelled.current = false
                setDraft(d => {
                  const { [i]: _drop, ...rest } = d
                  return rest
                })
                if (abort || text === undefined) return
                const parsed = Number.parseFloat(text)
                if (!Number.isFinite(parsed) || Math.abs(parsed - value) < 1e-9) return
                const next = [...values] as BoxXYXY
                next[i] = parsed
                if (next[2] - next[0] < 1 || next[3] - next[1] < 1) return // would invert the box
                onChange(next)
              }}
            />
          </div>
        ))}
      </div>
    </div>
  )
}
