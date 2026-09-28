import axios from 'axios'

// Everything on the wire is in image pixels. `box` is [x0, y0, x1, y1]; `polygon` is null for a
// box-only object.

export type Pt = [number, number]
export type BoxXYXY = [number, number, number, number]

export interface WireObject {
  cls: number
  polygon: Pt[] | null
  box: BoxXYXY
}

export interface FrameLabels {
  id: string
  width: number
  height: number
  objects: WireObject[]
  reviewed: string | null
}

export interface Health {
  ok: boolean
  error: string | null
  dataroot: string
  version: string
  source_version: string
  to_version: string
  n_scenes: number
  n_images: number
  n_reviewed: number
}

export interface ClassInfo { id: number; name: string; used: boolean }
export interface Scene { name: string; groups: { name: string; n: number }[] }
export interface FrameRef { id: string; n_objects: number; reviewed: boolean }
export interface BrowseResult { path: string; parent: string | null; dirs: string[]; versions: string[] }

const enc = (id: string) => id.split('/').map(encodeURIComponent).join('/')
export const imageUrl = (id: string) => `/api/image/${enc(id)}`

export const fetchHealth = () => axios.get<Health>('/api/health').then(r => r.data)
export const fetchClasses = () => axios.get<ClassInfo[]>('/api/classes').then(r => r.data)
export const fetchScenes = () => axios.get<Scene[]>('/api/scenes').then(r => r.data)
export const fetchFrames = (scene: string, group: string) =>
  axios.get<FrameRef[]>('/api/frames', { params: { scene, group } }).then(r => r.data)
export const fetchLabels = (id: string) =>
  axios.get<FrameLabels>(`/api/labels/${enc(id)}`).then(r => r.data)
export const saveFrames = (frames: { id: string; objects: WireObject[] }[]) =>
  axios.post<{ version: string; frames: number; objects: number }>('/api/save', { frames }).then(r => r.data)
export const browseDirectory = (path: string) =>
  axios.get<BrowseResult>('/api/browse', { params: { path } }).then(r => r.data)
export const loadDataset = (dataroot: string, version: string) =>
  axios.post<Health>('/api/dataset/load', { dataroot, version }).then(r => r.data)

export function errorMessage(err: unknown): string {
  if (axios.isAxiosError(err)) {
    const detail = (err.response?.data as { detail?: unknown })?.detail
    if (typeof detail === 'string') return detail
    if (detail) return JSON.stringify(detail)
    return err.message
  }
  return err instanceof Error ? err.message : String(err)
}

// Same palette and assignment as `make debug`: tab10 reordered so early entries never share a
// hue, handed out in order to the class ids the dataset actually uses.
const PALETTE = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#ffe600', '#e377c2',
  '#17becf', '#bcbd22', '#ff00ff', '#7f7f7f', '#8c564b']

export function classColors(classes: ClassInfo[]): Record<number, string> {
  const out: Record<number, string> = {}
  classes.filter(c => c.used).forEach((c, i) => { out[c.id] = PALETTE[i % PALETTE.length] })
  let i = Object.keys(out).length
  for (const c of classes) if (!(c.id in out)) out[c.id] = PALETTE[i++ % PALETTE.length]
  return out
}
