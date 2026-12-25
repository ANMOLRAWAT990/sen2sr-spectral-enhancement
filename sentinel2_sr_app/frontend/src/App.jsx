import React, { useEffect, useRef, useState } from 'react'
import * as maplibregl from 'maplibre-gl'

const API_BASE = (import.meta.env.VITE_API_BASE || '').replace(/\/$/, '')

const MODEL_OPTIONS = [
  { id: 'normal', label: 'Normal (10m)' },
  { id: 'pretrained', label: 'Pretrained' },
  { id: '04c', label: '04c (Spectral)' },
  { id: '04d', label: '04d (Balanced)' },
  { id: '04f', label: '04f (Sharpest)' },
  { id: 'india_urban', label: 'India Urban' },
  { id: 'unet_ldl', label: 'UNet+LDL' },
  { id: 'multitemp', label: 'Multi-Temp (K=6)' },
  { id: 'changeguided', label: 'ChangeGuided (T0+T1)' },
  { id: 'alpha', label: 'α Crossfade' },
  { id: 'highres', label: 'High-Res Ref' },
]

const VIEW_OPTIONS = [
  { id: 'rgb', label: 'True Color (RGB)' },
  { id: 'nir', label: 'False Color (NIR)' },
  { id: 'ndvi_sr', label: 'Model NDVI' },
  { id: 'ndwi', label: 'Model NDWI' },
  { id: 'change', label: 'Change Mask' },
  { id: 'ndvi', label: 'Native 10m NDVI' },
  { id: 'diff', label: 'Diff |SR − Native|' },
]

const BOX_SIZE_OPTIONS = [
  { id: '0.35', label: '350 m (Micro · ~35px)', shortLabel: '350 m', halfKm: 0.175 },
  { id: '0.5', label: '500 m (Campus · ~50px)', shortLabel: '500 m', halfKm: 0.25 },
  { id: '0.64', label: '640 m (Notebook · ~64px)', shortLabel: '640 m', halfKm: 0.305 },
  { id: '0.75', label: '750 m (District · ~75px)', shortLabel: '750 m', halfKm: 0.375 },
  { id: '1.0', label: '1 km (Balanced · ~96px)', shortLabel: '1 km', halfKm: 0.48 },
  { id: '1.2', label: '1.2 km (Max Tiled · ~120px)', shortLabel: '1.2 km', halfKm: 0.60 },
]

function centerBox(center, halfKm = 0.48) {
  const lat = center.lat
  const lon = center.lng
  const dLat = halfKm / 111.32
  const dLon = halfKm / (111.32 * Math.max(0.1, Math.cos((lat * Math.PI) / 180)))
  return [lon - dLon, lat - dLat, lon + dLon, lat + dLat]
}

function boxToGeoJson(bbox) {
  const [w, s, e, n] = bbox
  return {
    type: 'FeatureCollection',
    features: [{
      type: 'Feature',
      geometry: {
        type: 'LineString',
        coordinates: [[w, n], [e, n], [e, s], [w, s], [w, n]],
      },
    }],
  }
}

export default function App() {
  const [tab, setTab] = useState('globe') // Default to 3D Globe Explorer!
  const [modelKey, setModelKey] = useState('04f')
  const [viewMode, setViewMode] = useState('rgb')
  const [alpha, setAlpha] = useState(0.75)
  const [swipe, setSwipe] = useState(50)

  const [presets, setPresets] = useState([])
  const [activePreset, setActivePreset] = useState('graphic_era')
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [backendOnline, setBackendOnline] = useState(false)
  const [backendMambaReady, setBackendMambaReady] = useState(false)
  const [mambaLoading, setMambaLoading] = useState(false)
  const [backendStatus, setBackendStatus] = useState('checking...')
  const lastStacReqRef = useRef(null)

  // 3D Globe / STAC state
  const mapContainerRef = useRef(null)
  const mapRef = useRef(null)
  const [mapReady, setMapReady] = useState(false)
  const [baseStyle, setBaseStyle] = useState('s2cloudless') // 's2cloudless' | 'esri'
  const [showLabels, setShowLabels] = useState(true)
  const [mapOpacity, setMapOpacity] = useState(1.0)
  const [stacBounds, setStacBounds] = useState(null) // [[s,w],[n,e]]
  const [highResUrl, setHighResUrl] = useState('')
  const [boxPx, setBoxPx] = useState({ w: 220, h: 220 })
  const [mapZoom, setMapZoom] = useState(1.85)
  const [boxSizeId, setBoxSizeId] = useState('1.0')
  const activeBox = BOX_SIZE_OPTIONS.find((b) => b.id === boxSizeId) || BOX_SIZE_OPTIONS.find((b) => b.id === '1.0') || BOX_SIZE_OPTIONS[0]
  const boxHalfKmRef = useRef(activeBox.halfKm)
  boxHalfKmRef.current = activeBox.halfKm

  // Copernicus-style available pass date selector for the 1 km live box
  const [maxCloud, setMaxCloud] = useState(30)
  const [availableScenes, setAvailableScenes] = useState([])
  const [selectedSceneId, setSelectedSceneId] = useState('')
  const [scenesLoading, setScenesLoading] = useState(false)

  // Google-Maps-style autocomplete search
  const [searchQuery, setSearchQuery] = useState('')
  const [suggestions, setSuggestions] = useState([])
  const [showDropdown, setShowDropdown] = useState(false)

  // Initial load: static presets + backend health
  useEffect(() => {
    fetch('/presets/index.json')
      .then((r) => r.json())
      .then((d) => setPresets(d.presets || []))
      .catch(() => {})

    fetch(`${API_BASE}/api/health`)
      .then((r) => r.json())
      .then((d) => {
        setBackendOnline(true)
        setBackendMambaReady(Boolean(d.mamba_ready || (d.loaded_models || []).includes('06c')))
        setBackendStatus(`Online (${d.device}, ${(d.loaded_models || []).join('/')})`)
      })
      .catch(() => {
        setBackendOnline(false)
        setBackendMambaReady(false)
        setBackendStatus('Offline — start backend on port 8000 for live STAC/Upload')
      })

    loadStaticPreset('graphic_era')
  }, [])

  // Debounced Google-Maps-style place autocomplete (Nominatim)
  useEffect(() => {
    const q = searchQuery.trim()
    if (q.length < 3) {
      setSuggestions([])
      return
    }
    const timer = setTimeout(async () => {
      try {
        const r = await fetch(`https://nominatim.openstreetmap.org/search?format=json&q=${encodeURIComponent(q)}&limit=5`)
        const res = await r.json()
        setSuggestions(Array.isArray(res) ? res : [])
        setShowDropdown(true)
      } catch {}
    }, 300)
    return () => clearTimeout(timer)
  }, [searchQuery])

  async function loadStaticPreset(id) {
    setLoading(true)
    setError('')
    setActivePreset(id)
    try {
      const r = await fetch(`/presets/${id}.json`)
      if (!r.ok) throw new Error(`Preset ${id} not found`)
      const json = await r.json()
      setData(json)
      setStacBounds(null)
      const b = json.source?.bounds || presets.find((p) => p.id === id)?.bounds || null
      if (b) buildEsriBoxCrop(b)
      else setHighResUrl('')
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  async function handleZipUpload(e) {
    const file = e.target.files?.[0]
    if (!file) return
    setLoading(true)
    setError('')
    setActivePreset('')
    try {
      const fd = new FormData()
      fd.append('file', file)
      const qMamba = modelKey === '06c' ? '?include_mamba=true' : ''
      const r = await fetch(`${API_BASE}/api/enhance-zip${qMamba}`, { method: 'POST', body: fd })
      const json = await r.json()
      if (!r.ok) throw new Error(json.detail || 'Upload failed')
      setData(json)
      setStacBounds(null)
      const b = json.source?.bounds || null
      if (b) buildEsriBoxCrop(b)
      else setHighResUrl('')
      setTab('compare')
    } catch (err) {
      setError(err.message + (backendOnline ? '' : ' (Make sure FastAPI backend is running on port 8000!)'))
    } finally {
      setLoading(false)
    }
  }

  // Initialize MapLibre 3D Globe when on 'globe' tab
  useEffect(() => {
    if (tab !== 'globe' || !mapContainerRef.current) return
    const map = new maplibregl.Map({
      container: mapContainerRef.current,
      center: [78.9629, 22.5],
      zoom: 1.85,
      pitch: 0,
      style: {
        version: 8,
        projection: { type: 'globe' },
        sky: {
          'sky-color': 'rgba(0, 0, 0, 0)',
          'horizon-color': '#38bdf8',
          'fog-color': 'rgba(15, 23, 42, 0)',
          'atmosphere-blend': ['interpolate', ['linear'], ['zoom'], 0, 0.72, 5, 0.25, 7, 0],
        },
        sources: {
          esri: {
            type: 'raster',
            tiles: ['https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'],
            tileSize: 256,
            attribution: 'Esri World Imagery',
          },
          s2cloudless: {
            type: 'raster',
            tiles: ['https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2021_3857/default/g/{z}/{y}/{x}.jpg'],
            tileSize: 256,
            maxzoom: 14,
            attribution: 'Sentinel-2 Cloudless (EOX)',
          },
          gibs_ndvi: {
            type: 'raster',
            tiles: ['https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/MODIS_Terra_L3_NDVI_16Day/default/2024-06-09/GoogleMapsCompatible_Level9/{z}/{y}/{x}.png'],
            tileSize: 256,
            maxzoom: 9,
            attribution: 'NASA GIBS MODIS NDVI',
          },
          gibs_nir: {
            type: 'raster',
            tiles: ['https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/MODIS_Terra_CorrectedReflectance_Bands721/default/2024-06-09/GoogleMapsCompatible_Level9/{z}/{y}/{x}.jpg'],
            tileSize: 256,
            maxzoom: 9,
            attribution: 'NASA GIBS MODIS False-Color NIR/SWIR',
          },
          labels: {
            type: 'raster',
            tiles: ['https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}'],
            tileSize: 256,
            attribution: 'Esri Boundaries & Places',
          },
          roads: {
            type: 'raster',
            tiles: ['https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Transportation/MapServer/tile/{z}/{y}/{x}'],
            tileSize: 256,
            attribution: 'Esri Transportation',
          },
        },
        layers: [
          { id: 'layer-esri', type: 'raster', source: 'esri', layout: { visibility: 'none' } },
          { id: 'layer-s2cloudless', type: 'raster', source: 's2cloudless', layout: { visibility: 'visible' } },
          { id: 'layer-gibs-ndvi', type: 'raster', source: 'gibs_ndvi', layout: { visibility: 'none' }, paint: { 'raster-opacity': ['interpolate', ['linear'], ['zoom'], 0, 0.92, 8, 0.85, 11, 0.45, 15, 0.35] } },
          { id: 'layer-gibs-nir', type: 'raster', source: 'gibs_nir', layout: { visibility: 'none' }, paint: { 'raster-opacity': ['interpolate', ['linear'], ['zoom'], 0, 0.95, 8, 0.85, 11, 0.45, 15, 0.35] } },
          { id: 'layer-roads', type: 'raster', source: 'roads', layout: { visibility: 'visible' } },
          { id: 'layer-labels', type: 'raster', source: 'labels', layout: { visibility: 'visible' } },
        ],
      },
    })

    map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), 'top-right')
    map.addControl(new maplibregl.GlobeControl(), 'top-right')

    const activateMap = () => {
      setMapReady(true)
      const syncBox = () => {
        setMapZoom(map.getZoom())
        const bbox = centerBox(map.getCenter(), boxHalfKmRef.current)
        // Compute exact screen pixel size of the selected live box for the crisp CSS reticle
        const pNW = map.project([bbox[0], bbox[3]])
        const pSE = map.project([bbox[2], bbox[1]])
        const pw = Math.max(24, Math.min(520, Math.abs(pSE.x - pNW.x)))
        const ph = Math.max(24, Math.min(520, Math.abs(pSE.y - pNW.y)))
        setBoxPx({ w: Math.round(pw), h: Math.round(ph) })
      }
      map.on('move', syncBox)
      map.on('zoom', syncBox)
      map.on('moveend', () => {
        setSelectedSceneId('')
        setAvailableScenes([])
      })
      syncBox()
    }
    if (map.isStyleLoaded()) activateMap()
    map.once('styledata', activateMap)
    map.once('load', activateMap)
    const fallbackTimer = setTimeout(() => setMapReady(true), 300)

    mapRef.current = map
    return () => {
      clearTimeout(fallbackTimer)
      setMapReady(false)
      map.remove()
      mapRef.current = null
    }
  }, [tab])

  // Recompute reticle size cleanly whenever user changes Box Size selector
  useEffect(() => {
    const map = mapRef.current
    if (!map || !mapReady) return
    const bbox = centerBox(map.getCenter(), activeBox.halfKm)
    const pNW = map.project([bbox[0], bbox[3]])
    const pSE = map.project([bbox[2], bbox[1]])
    const pw = Math.max(24, Math.min(520, Math.abs(pSE.x - pNW.x)))
    const ph = Math.max(24, Math.min(520, Math.abs(pSE.y - pNW.y)))
    setBoxPx({ w: Math.round(pw), h: Math.round(ph) })
  }, [boxSizeId, mapReady, activeBox.halfKm])

  // Sync base satellite style & place labels
  useEffect(() => {
    const map = mapRef.current
    if (!map || !mapReady) return
    map.setLayoutProperty('layer-esri', 'visibility', baseStyle === 'esri' ? 'visible' : 'none')
    map.setLayoutProperty('layer-s2cloudless', 'visibility', (baseStyle === 's2cloudless' || baseStyle === 'ndvi' || baseStyle === 'nir') ? 'visible' : 'none')
    map.setLayoutProperty('layer-gibs-ndvi', 'visibility', baseStyle === 'ndvi' ? 'visible' : 'none')
    map.setLayoutProperty('layer-gibs-nir', 'visibility', baseStyle === 'nir' ? 'visible' : 'none')
    map.setLayoutProperty('layer-labels', 'visibility', showLabels ? 'visible' : 'none')
    map.setLayoutProperty('layer-roads', 'visibility', showLabels ? 'visible' : 'none')
  }, [baseStyle, showLabels, mapReady])

  // Sync georeferenced SR overlay on the 3D Globe whenever model/view/alpha/opacity/stacBounds changes
  useEffect(() => {
    const map = mapRef.current
    if (!map || !mapReady) return

    for (const lid of ['sr-layer-a', 'sr-layer-b']) {
      if (map.getLayer(lid)) map.removeLayer(lid)
    }
    for (const sid of ['sr-src-a', 'sr-src-b']) {
      if (map.getSource(sid)) map.removeSource(sid)
    }
    if (!stacBounds || !data) return

    const [[s, w], [n, e]] = stacBounds
    const coords = [[w, n], [e, n], [e, s], [w, s]]
    const beforeId = map.getLayer('layer-target-outline') ? 'layer-target-outline' : undefined

    if (modelKey === 'alpha') {
      const uC = getImageFor('04c')
      const uF = getImageFor('04f')
      if (uC) {
        map.addSource('sr-src-a', { type: 'image', url: uC, coordinates: coords })
        map.addLayer({ id: 'sr-layer-a', type: 'raster', source: 'sr-src-a', paint: { 'raster-opacity': mapOpacity, 'raster-fade-duration': 0 } }, beforeId)
      }
      if (uF) {
        map.addSource('sr-src-b', { type: 'image', url: uF, coordinates: coords })
        map.addLayer({ id: 'sr-layer-b', type: 'raster', source: 'sr-src-b', paint: { 'raster-opacity': mapOpacity * alpha, 'raster-fade-duration': 0 } }, beforeId)
      }
    } else {
      const url = getImageFor(modelKey)
      if (url) {
        map.addSource('sr-src-a', { type: 'image', url, coordinates: coords })
        map.addLayer({ id: 'sr-layer-a', type: 'raster', source: 'sr-src-a', paint: { 'raster-opacity': mapOpacity, 'raster-fade-duration': 0 } }, beforeId)
      }
    }
  }, [data, modelKey, viewMode, alpha, stacBounds, mapOpacity, mapReady, highResUrl])

  function flyToCoords(lat, lon, zoom = 15.5) {
    if (!mapRef.current) return
    mapRef.current.flyTo({ center: [lon, lat], zoom, duration: 1400 })
  }

  function handleSelectSuggestion(item) {
    setSearchQuery(item.display_name)
    setShowDropdown(false)
    flyToCoords(parseFloat(item.lat), parseFloat(item.lon), 15.5)
  }

  async function handleSearchSubmit(e) {
    e.preventDefault()
    setShowDropdown(false)
    if (suggestions.length > 0) {
      handleSelectSuggestion(suggestions[0])
      return
    }
    if (!searchQuery.trim()) return
    try {
      const r = await fetch(`https://nominatim.openstreetmap.org/search?format=json&q=${encodeURIComponent(searchQuery)}&limit=1`)
      const res = await r.json()
      if (res?.[0]) handleSelectSuggestion(res[0])
      else setError('Place not found.')
    } catch {
      setError('Geocoder lookup failed.')
    }
  }

  async function buildEsriBoxCrop(bounds) {
    try {
      const [[s, w], [n, e]] = bounds
      let z = 16
      while (z > 12) {
        const spanX = ((e - w) / 360) * Math.pow(2, z)
        if (spanX <= 5) break
        z -= 1
      }
      const lon2x = (lon) => ((lon + 180) / 360) * Math.pow(2, z)
      const lat2y = (lat) => {
        const rad = (lat * Math.PI) / 180
        return ((1 - Math.log(Math.tan(rad) + 1 / Math.cos(rad)) / Math.PI) / 2) * Math.pow(2, z)
      }
      const x0 = lon2x(w), x1 = lon2x(e), y0 = lat2y(n), y1 = lat2y(s)
      const tx0 = Math.floor(x0), tx1 = Math.floor(x1), ty0 = Math.floor(y0), ty1 = Math.floor(y1)
      const cw = Math.max(128, Math.round((x1 - x0) * 256))
      const ch = Math.max(128, Math.round((y1 - y0) * 256))
      const canvas = document.createElement('canvas')
      canvas.width = cw; canvas.height = ch
      const ctx = canvas.getContext('2d')
      const loads = []
      for (let ty = ty0; ty <= ty1; ty++) {
        for (let tx = tx0; tx <= tx1; tx++) {
          loads.push(new Promise((res) => {
            const img = new Image()
            img.crossOrigin = 'anonymous'
            img.onload = () => {
              ctx.drawImage(img, (tx - x0) * 256, (ty - y0) * 256, 256, 256)
              res()
            }
            img.onerror = () => res()
            img.src = `https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/${z}/${ty}/${tx}`
          }))
        }
      }
      await Promise.all(loads)
      setHighResUrl(canvas.toDataURL('image/png'))
    } catch {
      setHighResUrl('')
    }
  }

  async function handleListScenes(silent = false) {
    if (!mapRef.current) return
    setScenesLoading(true)
    if (!silent) setError('')
    const bbox = centerBox(mapRef.current.getCenter(), boxHalfKmRef.current)
    try {
      const r = await fetch(`${API_BASE}/api/stac/scenes`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ bbox, max_cloud: maxCloud }),
      })
      const json = await r.json()
      if (!r.ok) throw new Error(json.detail || 'Scene search failed')
      const list = json.scenes || []
      setAvailableScenes(list)
      if (!list.some((s) => s.scene_id === selectedSceneId)) {
        setSelectedSceneId('')
      }
    } catch (err) {
      if (!silent) {
        setError(err.message + (backendOnline ? '' : ' — Start FastAPI backend (`uvicorn main:app --port 8000`) first!'))
      }
    } finally {
      setScenesLoading(false)
    }
  }

  // Auto-load available 5-day Sentinel-2 pass dates when globe + backend are ready or maxCloud changes
  useEffect(() => {
    if (tab !== 'globe' || !mapReady || !backendOnline || !mapRef.current) return
    const map = mapRef.current
    let timer = null
    const scheduleRefresh = () => {
      clearTimeout(timer)
      timer = setTimeout(() => handleListScenes(true), 500)
    }
    handleListScenes(true)
    map.on('moveend', scheduleRefresh)
    return () => {
      clearTimeout(timer)
      map.off('moveend', scheduleRefresh)
    }
  }, [tab, mapReady, backendOnline, maxCloud])

  async function handleEnhanceLiveView(overrideSceneId) {
    if (!mapRef.current) return
    setLoading(true)
    setError('')
    setActivePreset('')
    const bbox = centerBox(mapRef.current.getCenter(), boxHalfKmRef.current)
    const targetScene = typeof overrideSceneId === 'string' ? overrideSceneId : selectedSceneId
    const wantMamba = modelKey === '06c' && backendMambaReady
    const reqPayload = {
      bbox,
      max_cloud: maxCloud,
      scene_id: targetScene || null,
      include_mamba: wantMamba,
    }
    try {
      const r = await fetch(`${API_BASE}/api/stac/enhance`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(reqPayload),
      })
      const json = await r.json()
      if (!r.ok) throw new Error(json.detail || 'Live STAC fetch failed')
      lastStacReqRef.current = {
        bbox,
        max_cloud: maxCloud,
        scene_id: json.source?.scene_id || targetScene || null,
      }
      setData(json)
      const b = json.source?.bounds || null
      setStacBounds(b)
      if (b) buildEsriBoxCrop(b)
    } catch (err) {
      setError(err.message + (backendOnline ? '' : ' — Start FastAPI backend (`uvicorn main:app --port 8000`) first!'))
    } finally {
      setLoading(false)
    }
  }

  async function handleRunMambaOnCurrentStac() {
    if (!lastStacReqRef.current || !backendMambaReady) return
    setMambaLoading(true)
    setError('')
    try {
      const r = await fetch(`${API_BASE}/api/stac/enhance-mamba`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(lastStacReqRef.current),
      })
      const json = await r.json()
      if (!r.ok) throw new Error(json.detail || '06c MambaSR inference failed')
      setData((prev) => (prev ? { ...prev, models: { ...prev.models, [json.key]: json.model } } : prev))
    } catch (err) {
      setError(err.message)
    } finally {
      setMambaLoading(false)
    }
  }

  function getImageFor(mKey) {
    if (mKey === 'highres') return highResUrl || normalImgFallback()
    if (!data) return ''
    if (viewMode === 'ndvi') return data.native_ndvi
    const m = data.models?.[mKey === 'alpha' ? '04f' : mKey]
    if (!m) return normalImgFallback()
    if (viewMode === 'diff') return m.images?.diff || m.images?.rgb
    if (viewMode === 'change') return m.images?.change || m.images?.diff || m.images?.rgb
    if (viewMode === 'ndvi_sr') return m.images?.ndvi_sr || data.native_ndvi
    return m.images?.[viewMode] || m.images?.rgb
  }

  function normalImgFallback() {
    return data?.models?.normal?.images?.rgb || ''
  }

  function handleDownloadPng() {
    const url = getImageFor(modelKey)
    if (!url) return
    const a = document.createElement('a')
    a.href = url
    a.download = `sentinel2_2.5m_${modelKey}_${viewMode}.png`
    a.click()
  }

  const normalImg = data ? (viewMode === 'ndvi' ? data.native_ndvi : (data.models?.normal?.images?.[viewMode === 'diff' ? 'rgb' : viewMode] || (viewMode === 'ndvi_sr' ? data.native_ndvi : data.models?.normal?.images?.rgb))) : ''
  const activeMetrics = data?.models?.[modelKey === 'alpha' ? '04f' : modelKey]?.metrics
  const activeLatency = data?.models?.[modelKey === 'alpha' ? '04f' : modelKey]?.latency_ms

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <h1>Sentinel-2 4× Earth Explorer (10 m → 2.5 m)</h1>
          <span>ResidualSR (04c / 04d / 04f) &amp; MambaSR (06c) · Backend: {backendStatus}</span>
        </div>

        <div className="controls">
          <div className="pill-group">
            <button type="button" className={`pill ${tab === 'globe' ? 'active-blue' : ''}`} onClick={() => setTab('globe')}>
              3D Earth Globe (Live STAC)
            </button>
            <button type="button" className={`pill ${tab === 'compare' ? 'active-blue' : ''}`} onClick={() => setTab('compare')}>
              Swipe & Presets
            </button>
          </div>

          <div className="pill-group">
            {MODEL_OPTIONS.map((m) => (
              <button
                key={m.id}
                type="button"
                className={`pill ${modelKey === m.id ? 'active' : ''}`}
                onClick={() => setModelKey(m.id)}
              >
                {m.label}
              </button>
            ))}
          </div>

          <div className="pill-group">
            {VIEW_OPTIONS.map((v) => (
              <button key={v.id} type="button" className={`pill ${viewMode === v.id ? 'active-blue' : ''}`} onClick={() => setViewMode(v.id)}>
                {v.label}
              </button>
            ))}
          </div>
        </div>
      </header>

      <div className="main-grid">
        <aside className="sidebar">
          <div className="card">
            <h3>Indian Presets (Syncs Map & Viewer)</h3>
            {presets.map((p) => (
              <button
                key={p.id}
                type="button"
                className={`preset-btn ${activePreset === p.id ? 'active' : ''}`}
                onClick={() => {
                  loadStaticPreset(p.id)
                  if (tab === 'globe' && p.center) flyToCoords(p.center[0], p.center[1], 15.5)
                }}
              >
                {p.name}
              </button>
            ))}
          </div>

          <div className="card">
            <h3>Upload Copernicus .zip</h3>
            <input type="file" accept=".zip" onChange={handleZipUpload} style={{ width: '100%', fontSize: 12 }} />
            <p style={{ fontSize: 11, color: '#93a4c3', margin: '8px 0 0' }}>
              Accepts Copernicus Browser Sentinel-2 L2A .zip (B04, B03, B02, B08, ≤ 50 MB).
            </p>
          </div>

          {modelKey === 'alpha' && (
            <div className="card">
              <h3>Client-Side α Crossfade (04c ↔ 04f)</h3>
              <input type="range" min="0" max="1" step="0.05" value={alpha} onChange={(e) => setAlpha(parseFloat(e.target.value))} style={{ width: '100%' }} />
              <div className="metric-row">
                <span>04c Spectral ({((1 - alpha) * 100).toFixed(0)}%)</span>
                <span>04f Sharp ({(alpha * 100).toFixed(0)}%)</span>
              </div>
            </div>
          )}

          <div className="card">
            <h3>Input-Consistency Checks</h3>
            <p style={{ fontSize: 11, color: '#93a4c3', margin: '0 0 8px' }}>
              Measures consistency with the 10 m input (not ground-truth accuracy).
            </p>
            {activeMetrics && (
              <>
                <div className="metric-row"><span>LR-Consistency L1</span><strong>{activeMetrics.lr_cons_l1}</strong></div>
                <div className="metric-row"><span>Downsampled SAM</span><strong>{activeMetrics.down_sam_deg}°</strong></div>
                <div className="metric-row"><span>HF Energy Ratio</span><strong>{activeMetrics.hf_energy_ratio}×</strong></div>
                <div className="metric-row"><span>Model Latency</span><strong>{activeLatency} ms</strong></div>
                <div className="metric-row"><span>Grid (10m → 2.5m)</span><strong>{data.shape_lr?.join('×')} → {data.shape_sr?.join('×')}</strong></div>
              </>
            )}
            {modelKey === '06c' && data && !data.models?.['06c'] && (
              <div style={{ marginTop: 8, fontSize: 11, color: '#fbbf24' }}>
                {backendMambaReady && data.source?.type === 'stac' && lastStacReqRef.current ? (
                  <button
                    type="button"
                    className="btn-primary"
                    disabled={mambaLoading}
                    onClick={handleRunMambaOnCurrentStac}
                  >
                    {mambaLoading ? 'Running 06c MambaSR (~30-90s CPU)...' : 'Run 06c MambaSR on Current Scene'}
                  </button>
                ) : (
                  <span>
                    06c MambaSR is precomputed on all 4 Indian presets. For live scenes, select <strong>06c (MambaSR)</strong> with the local PyTorch backend running.
                  </span>
                )}
              </div>
            )}
            {data && (
              <button type="button" className="btn-primary" style={{ marginTop: 10 }} onClick={handleDownloadPng}>
                Download Active 2.5m PNG
              </button>
            )}
          </div>
        </aside>

        <main className="viewer">
          <div className="banner">
            <strong>Notice:</strong> AI-enhanced synthetic detail (10 m → 2.5 m); not a physical radiometric measurement. NDVI is computed from native 10 m bands. Clouds, snow, water, and steep mountains are outside the US-centric training distribution.
          </div>

          {error && <div className="banner" style={{ borderColor: '#ef4444', color: '#fca5a5', background: 'rgba(239,68,68,0.12)' }}>{error}</div>}
          {loading && <div className="banner" style={{ borderColor: '#38bdf8', color: '#bae6fd' }}>Fetching & enhancing Sentinel-2 4× view...</div>}

          {tab === 'globe' && (
            <>
              <form onSubmit={handleSearchSubmit} style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
                <div className="search-wrap">
                  <input
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    onFocus={() => suggestions.length > 0 && setShowDropdown(true)}
                    placeholder="Search any city, campus, or landmark (like Google Maps)..."
                    style={{ width: '100%', padding: '8px 10px', borderRadius: 7, border: '1px solid #24314d', background: '#0e1525', color: '#e6edf7' }}
                  />
                  {showDropdown && suggestions.length > 0 && (
                    <div className="search-dropdown">
                      {suggestions.map((s) => (
                        <button key={s.place_id} type="button" className="search-item" onClick={() => handleSelectSuggestion(s)}>
                          {s.display_name}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
                <button type="submit" className="pill active-blue">Search</button>

                <div className="pill-group">
                  <button type="button" className={`pill ${baseStyle === 'esri' ? 'active-blue' : ''}`} onClick={() => setBaseStyle('esri')}>
                    High-Res Satellite
                  </button>
                  <button type="button" className={`pill ${baseStyle === 's2cloudless' ? 'active-blue' : ''}`} onClick={() => setBaseStyle('s2cloudless')}>
                    Sentinel-2 10m Globe
                  </button>
                  <button type="button" className={`pill ${baseStyle === 'ndvi' ? 'active-blue' : ''}`} onClick={() => setBaseStyle('ndvi')}>
                    NDVI Globe
                  </button>
                  <button type="button" className={`pill ${baseStyle === 'nir' ? 'active-blue' : ''}`} onClick={() => setBaseStyle('nir')}>
                    NIR Globe
                  </button>
                  <button type="button" className={`pill ${showLabels ? 'active-blue' : ''}`} onClick={() => setShowLabels((v) => !v)}>
                    Labels {showLabels ? 'On' : 'Off'}
                  </button>
                </div>

                <div className="pill-group" title="Select Capture Box Size">
                  <span style={{ fontSize: 11, color: '#f59e0b', fontWeight: 700, padding: '0 6px', alignSelf: 'center' }}>Box:</span>
                  {BOX_SIZE_OPTIONS.map((b) => (
                    <button
                      key={b.id}
                      type="button"
                      className={`pill ${boxSizeId === b.id ? 'active' : ''}`}
                      onClick={() => setBoxSizeId(b.id)}
                      title={b.label}
                    >
                      {b.shortLabel}
                    </button>
                  ))}
                </div>

                <button type="button" className="btn-primary" style={{ width: 'auto' }} disabled={loading} onClick={() => handleEnhanceLiveView()}>
                  {loading ? `Enhancing ${activeBox.shortLabel} Box...` : `Fetch & Enhance ${activeBox.shortLabel} Box`}
                </button>
              </form>

              <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap', fontSize: 12, color: '#93a4c3' }}>
                <span>Available Sentinel-2 Date ({activeBox.shortLabel} Box):</span>
                <select
                  value={selectedSceneId}
                  onChange={(e) => {
                    const sid = e.target.value
                    setSelectedSceneId(sid)
                    if (sid) handleEnhanceLiveView(sid)
                  }}
                  style={{
                    padding: '5px 10px',
                    borderRadius: 6,
                    border: availableScenes.length > 0 ? '1px solid #38bdf8' : '1px solid #24314d',
                    background: '#0e1525',
                    color: '#e6edf7',
                    fontSize: 12,
                    minWidth: 230,
                  }}
                >
                  {availableScenes.length === 0 ? (
                    <option value="">Auto (Newest Cloud-Free Pass)</option>
                  ) : (
                    <>
                      <option value="">
                        ★ {availableScenes[0].datetime?.slice(0, 10)} — Latest ({availableScenes[0].cloud_cover != null ? `${Math.round(availableScenes[0].cloud_cover)}% cloud` : 'n/a'})
                      </option>
                      {availableScenes.slice(1).map((sc) => {
                        const d = sc.datetime?.slice(0, 10) || 'Unknown'
                        const cld = sc.cloud_cover != null ? `${Math.round(sc.cloud_cover)}% cloud` : 'n/a'
                        return (
                          <option key={sc.scene_id} value={sc.scene_id}>
                            {d} ({cld})
                          </option>
                        )
                      })}
                    </>
                  )}
                </select>
                <select
                  value={maxCloud}
                  onChange={(e) => setMaxCloud(Number(e.target.value))}
                  title="Max Cloud Cover"
                  style={{ padding: '5px 8px', borderRadius: 6, border: '1px solid #24314d', background: '#0e1525', color: '#e6edf7', fontSize: 12 }}
                >
                  <option value={15}>Cloud ≤ 15%</option>
                  <option value={30}>Cloud ≤ 30%</option>
                  <option value={50}>Cloud ≤ 50%</option>
                  <option value={80}>Cloud ≤ 80%</option>
                </select>
                <button type="button" className="pill" disabled={scenesLoading} onClick={() => handleListScenes(false)}>
                  {scenesLoading ? 'Loading Dates...' : 'Refresh Dates'}
                </button>
              </div>

              {stacBounds && (
                <div style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap', fontSize: 12, color: '#93a4c3' }}>
                  <span>Overlay Opacity (vs Satellite Base):</span>
                  <input type="range" min="0" max="1" step="0.05" value={mapOpacity} onChange={(e) => setMapOpacity(parseFloat(e.target.value))} style={{ width: 150 }} />
                  <strong>{Math.round(mapOpacity * 100)}%</strong>
                  {data?.source?.scene_id && <span>Live Scene: <code>{data.source.scene_id}</code> ({data.source.datetime?.slice(0, 10)}, {Math.round(data.source.cloud_cover ?? 0)}% cloud)</span>}
                </div>
              )}

              <div style={{ position: 'relative', overflow: 'hidden', borderRadius: 10 }}>
                <div className="space-backdrop" />
                <div ref={mapContainerRef} className="map-box" />
                {mapZoom >= 11.5 ? (
                  <div
                    style={{
                      position: 'absolute',
                      left: '50%',
                      top: '50%',
                      width: boxPx.w,
                      height: boxPx.h,
                      transform: 'translate(-50%, -50%)',
                      border: '2.5px solid #f59e0b',
                      background: 'rgba(245, 158, 11, 0.08)',
                      pointerEvents: 'none',
                      zIndex: 10,
                      boxShadow: '0 0 0 1px rgba(0,0,0,0.45)',
                    }}
                  >
                    <span style={{ position: 'absolute', top: -20, left: 0, background: '#0b101b', color: '#f59e0b', fontSize: 10, fontWeight: 700, padding: '2px 6px', borderRadius: 4, border: '1px solid #f59e0b', whiteSpace: 'nowrap' }}>
                      {activeBox.shortLabel} × {activeBox.shortLabel} SR Target
                    </span>
                  </div>
                ) : (
                  <div
                    style={{
                      position: 'absolute',
                      bottom: 14,
                      left: '50%',
                      transform: 'translateX(-50%)',
                      background: 'rgba(11, 16, 27, 0.86)',
                      color: '#f59e0b',
                      fontSize: 11,
                      fontWeight: 600,
                      padding: '5px 12px',
                      borderRadius: 999,
                      border: '1px solid rgba(245, 158, 11, 0.45)',
                      pointerEvents: 'none',
                      zIndex: 10,
                      whiteSpace: 'nowrap',
                    }}
                  >
                    Search a city, pick a preset, or zoom in to lock {activeBox.shortLabel} × {activeBox.shortLabel} target
                  </div>
                )}
              </div>

              {stacBounds && data && (
                <div style={{ marginTop: 8 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 12, maxWidth: 780, width: '100%', margin: '0 auto 8px' }}>
                    <span style={{ fontSize: 12, color: '#93a4c3' }}>Live STAC Swipe (Normal 10m vs {modelKey}):</span>
                    <input type="range" min="0" max="100" value={swipe} onChange={(e) => setSwipe(Number(e.target.value))} style={{ flex: 1 }} />
                    <strong style={{ fontSize: 12 }}>{swipe}%</strong>
                  </div>
                  <div className="compare-stage">
                    <span className="compare-label left">Live Normal 10m</span>
                    <span className="compare-label right">{modelKey === 'alpha' ? `Blend (α=${alpha.toFixed(2)})` : (modelKey === 'highres' ? 'High-Res Reference (Esri)' : data.models?.[modelKey]?.label)}</span>
                    <img src={normalImg} alt="Live Normal 10m" />
                    {modelKey === 'alpha' ? (
                      <>
                        <img src={getImageFor('04c')} alt="04c" style={{ clipPath: `inset(0 0 0 ${swipe}%)` }} />
                        <img src={getImageFor('04f')} alt="04f" style={{ opacity: alpha, clipPath: `inset(0 0 0 ${swipe}%)` }} />
                      </>
                    ) : (
                      <img src={getImageFor(modelKey)} alt="Live Enhanced 2.5m" style={{ clipPath: `inset(0 0 0 ${swipe}%)` }} />
                    )}
                  </div>
                </div>
              )}
            </>
          )}

          {tab === 'compare' && data && (
            <>
              <div style={{ display: 'flex', alignItems: 'center', gap: 12, maxWidth: 780, width: '100%', margin: '0 auto' }}>
                <span style={{ fontSize: 12, color: '#93a4c3' }}>Before / After Swipe:</span>
                <input type="range" min="0" max="100" value={swipe} onChange={(e) => setSwipe(Number(e.target.value))} style={{ flex: 1 }} />
                <strong style={{ fontSize: 12 }}>{swipe}%</strong>
              </div>

              <div className="compare-stage">
                <span className="compare-label left">Native 10m (Bicubic 4×)</span>
                <span className="compare-label right">
                  {modelKey === 'alpha' ? `Blend 04c/04f (α=${alpha.toFixed(2)})` : (modelKey === 'highres' ? 'High-Res Reference (Esri)' : data.models?.[modelKey]?.label)}
                </span>

                <img src={normalImg} alt="Normal 10m" />

                {modelKey === 'alpha' ? (
                  <>
                    <img src={getImageFor('04c')} alt="04c base" style={{ clipPath: `inset(0 0 0 ${swipe}%)` }} />
                    <img src={getImageFor('04f')} alt="04f blend" style={{ opacity: alpha, clipPath: `inset(0 0 0 ${swipe}%)` }} />
                  </>
                ) : (
                  <img src={getImageFor(modelKey)} alt="Enhanced 2.5m" style={{ clipPath: `inset(0 0 0 ${swipe}%)` }} />
                )}
              </div>
            </>
          )}

          <div className="footer-note">
            Contains modified Copernicus Sentinel data · ResidualSR (04c / 04d / 04f) &amp; MambaSR (06c Phase 1) · Sentinel-2 4× Live Earth Explorer
          </div>
        </main>
      </div>
    </div>
  )
}
