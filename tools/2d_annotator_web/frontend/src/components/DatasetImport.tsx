import { useCallback, useEffect, useState } from 'react'
import { browseDirectory, errorMessage, loadDataset, type BrowseResult } from '../api'

/** Dataset picker: browse the BACKEND's filesystem and load any YOLO dataset version directory.
 *
 * Server-side because the images live there — this picks a path, it does not upload anything. A
 * directory is offered under "Datasets here" only if it holds data.yaml, images/ and labels/.
 */
export default function DatasetImport({ startPath, onClose, onLoaded }: {
  startPath: string
  onClose: () => void
  onLoaded: () => void
}) {
  const [listing, setListing] = useState<BrowseResult | null>(null)
  const [draft, setDraft] = useState(startPath)
  const [version, setVersion] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(true)

  const show = useCallback((request: Promise<BrowseResult>) => {
    request
      .then(res => {
        setListing(res)
        setDraft(res.path)
        // A path typed straight at a database should not need a second click to select it.
        setVersion(res.versions.length === 1 ? res.versions[0] : null)
        setError(null)
      })
      .catch(err => setError(errorMessage(err)))
      .finally(() => setBusy(false))
  }, [])

  const browse = useCallback((path: string) => {
    setBusy(true)
    show(browseDirectory(path))
  }, [show])

  useEffect(() => show(browseDirectory(startPath)), [show, startPath])

  const load = () => {
    if (!listing || !version) return
    setBusy(true)
    setError(null)
    loadDataset(listing.path, version)
      .then(onLoaded)
      .catch(err => setError(errorMessage(err)))
      .finally(() => setBusy(false))
  }

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" onClick={e => e.stopPropagation()}>
        <h3>Import YOLO dataset</h3>
        <div className="muted small">
          A directory on the machine running the backend. Pick the output root, then the version
          directory inside it (e.g. <code>v1.0-yolo</code>).
        </div>

        <div className="row" style={{ margin: '10px 0' }}>
          <input
            className="grow"
            value={draft}
            spellCheck={false}
            onChange={e => setDraft(e.target.value)}
            onKeyDown={e => e.key === 'Enter' && browse(draft)}
          />
          <button className="button button-secondary" onClick={() => browse(draft)} disabled={busy}>
            Go
          </button>
          <button
            className="button button-secondary"
            onClick={() => listing?.parent && browse(listing.parent)}
            disabled={busy || !listing?.parent}
          >
            Up
          </button>
        </div>

        {error && <div className="status status-err" style={{ marginBottom: 8 }}>{error}</div>}

        <div className="muted small">Datasets here</div>
        <div className="list" style={{ maxHeight: 140 }}>
          {listing?.versions.map(v => (
            <div
              key={v}
              className={`list-item${v === version ? ' selected' : ''}`}
              onClick={() => setVersion(v)}
              onDoubleClick={load}
            >
              {v}
            </div>
          ))}
          {!listing?.versions.length && (
            <div className="muted small">None — no <code>data.yaml</code> + <code>images/</code> + <code>labels/</code> here.</div>
          )}
        </div>

        <div className="muted small" style={{ marginTop: 8 }}>Subdirectories</div>
        <div className="list" style={{ maxHeight: 160 }}>
          {listing?.dirs.map(d => (
            <div key={d} className="list-item" onClick={() => browse(`${listing.path}/${d}`)}>
              {d}/
            </div>
          ))}
          {!listing?.dirs.length && <div className="muted small">—</div>}
        </div>

        <div className="row" style={{ marginTop: 12, justifyContent: 'flex-end' }}>
          <button className="button button-secondary" onClick={onClose}>Cancel</button>
          <button className="button" onClick={load} disabled={busy || !version}>
            {busy ? 'Loading…' : `Load ${version ?? ''}`}
          </button>
        </div>
        <div className="muted small" style={{ marginTop: 8 }}>
          Edits go to <code>&lt;version&gt;-reviewed</code> next to it; the dataset itself is never written.
        </div>
      </div>
    </div>
  )
}
