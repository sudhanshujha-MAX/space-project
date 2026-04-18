/**
 * SatelliteAI — app.js  (complete rewrite)
 * Fixes: grid coordinates, disaster types, layer toggling, zone IDs
 */
'use strict';

const API_BASE = 'http://localhost:8000/api';

// ── Presets (lat/lon + map center/zoom) ────────────────────────────────────────
const PRESETS = {
  kerala:     { minLat:8.17,  maxLat:12.79, minLon:74.85,  maxLon:77.37,  center:[10.5,76.2],   zoom:8 },
  turkey:     { minLat:36.0,  maxLat:42.1,  minLon:25.8,   maxLon:44.8,   center:[39.0,35.0],   zoom:6 },
  myanmar:    { minLat:15.7,  maxLat:28.5,  minLon:92.2,   maxLon:101.2,  center:[20.0,96.0],   zoom:6 },
  california: { minLat:32.5,  maxLat:42.0,  minLon:-124.4, maxLon:-114.1, center:[37.5,-119.5], zoom:6 },
  custom:     null,
};

// ── State ──────────────────────────────────────────────────────────────────────
let map, baseSat, baseStreet;
let imgOverlay  = null;
let gjLayer     = null;
let nasaLayer   = null;
let currentGJ   = null;
let currentMask = null;
let currentRpt  = null;
let baseMode    = 'sat';
let hiddenCls   = new Set();
let selectedDisaster = 'flood';
let lastFile    = null;
let stepTimer   = null;

const STEPS = ['ps1','ps2','ps3','ps4','ps5'];

// ── Init ───────────────────────────────────────────────────────────────────────
function initMap() {
  map = L.map('map', { center:[10.5,76.2], zoom:8, zoomControl:true });

  baseSat = L.tileLayer(
    'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
    { attribution:'Tiles &copy; Esri', maxZoom:19 }
  ).addTo(map);

  baseStreet = L.tileLayer(
    'https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png',
    { attribution:'&copy; CartoDB', maxZoom:19 }
  );
}

// ── Disaster type selection ────────────────────────────────────────────────────
function selectDisaster(type) {
  selectedDisaster = type;
  document.querySelectorAll('.dtab').forEach(b => b.classList.toggle('active', b.dataset.type === type));

  // Auto-switch preset to match disaster type
  const presetMap = { flood:'kerala', earthquake:'turkey', cyclone:'myanmar', wildfire:'california' };
  const pkey = presetMap[type];
  if (pkey) {
    document.getElementById('regionPreset').value = pkey;
    applyPreset(pkey);
  }
  toast('info', `Disaster type: <strong>${type}</strong>`);
}

// ── Region preset ──────────────────────────────────────────────────────────────
function applyPreset(key) {
  const p = PRESETS[key];
  if (!p) return;
  document.getElementById('minLat').value = p.minLat;
  document.getElementById('maxLat').value = p.maxLat;
  document.getElementById('minLon').value = p.minLon;
  document.getElementById('maxLon').value = p.maxLon;
  map.setView(p.center, p.zoom);
}

// ── File handling ──────────────────────────────────────────────────────────────
function triggerUpload() { document.getElementById('fileInput').click(); }

function handleFileSelect(e) {
  const f = e.target.files[0];
  if (f) { lastFile = f; runAnalysis(f); }
}

function handleFileDrop(e) {
  e.preventDefault();
  document.getElementById('uploadZone').classList.remove('drag-over');
  const f = e.dataTransfer.files[0];
  if (f) { lastFile = f; runAnalysis(f); }
}

function runWithCurrentFile() {
  if (lastFile) runAnalysis(lastFile);
  else runSampleDemo();
}

// ── Processing UI ──────────────────────────────────────────────────────────────
function showProc(title) {
  document.getElementById('procOverlay').classList.remove('hidden');
  document.getElementById('mapEmpty').classList.add('hidden');
  document.getElementById('procTitle').textContent = title || 'Analyzing…';
  STEPS.forEach(id => {
    const el = document.getElementById(id);
    el.classList.remove('active','done');
  });
  document.getElementById('ps1').classList.add('active');
  let idx = 0;
  stepTimer = setInterval(() => {
    if (idx < STEPS.length - 1) {
      document.getElementById(STEPS[idx]).classList.replace('active','done');
      idx++;
      document.getElementById(STEPS[idx]).classList.add('active');
    }
  }, 700);
  setStatus('processing', 'Analyzing…');
}

function hideProc() {
  clearInterval(stepTimer);
  STEPS.forEach(id => {
    document.getElementById(id).classList.remove('active');
    document.getElementById(id).classList.add('done');
  });
  setTimeout(() => document.getElementById('procOverlay').classList.add('hidden'), 350);
}

function setStatus(type, text) {
  document.getElementById('statusDot').className = `status-dot ${type}`;
  document.getElementById('statusText').textContent = text;
}

// ── Main pipeline ──────────────────────────────────────────────────────────────
async function runAnalysis(file) {
  showProc(`Analyzing ${file.name}`);

  const fd = new FormData();
  fd.append('file', file);
  fd.append('min_lat',       document.getElementById('minLat').value);
  fd.append('max_lat',       document.getElementById('maxLat').value);
  fd.append('min_lon',       document.getElementById('minLon').value);
  fd.append('max_lon',       document.getElementById('maxLon').value);
  fd.append('grid_size',     document.getElementById('gridSize').value);
  fd.append('disaster_type', selectedDisaster);

  try {
    const res = await fetch(`${API_BASE}/predict`, { method:'POST', body:fd });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || 'Prediction failed');
    }
    const data = await res.json();
    hideProc();
    renderAll(data);
    setStatus('success', `Done — ${data.elapsed_seconds}s`);
    toast('success', `Analysis complete in ${data.elapsed_seconds}s`);
  } catch (err) {
    hideProc();
    setStatus('error', 'Analysis failed');
    toast('error', `Error: ${err.message}`);
    console.error(err);
  }
}

async function runSampleDemo() {
  const regionMap = { flood:'kerala', earthquake:'turkey', cyclone:'myanmar', wildfire:'california', generic:'kerala' };
  const region = regionMap[selectedDisaster] || 'kerala';

  showProc(`Running ${selectedDisaster} demo…`);
  try {
    const res = await fetch(`${API_BASE}/sample?disaster_type=${selectedDisaster}&region=${region}`);
    if (!res.ok) throw new Error(`Server error ${res.status}: ${res.statusText}`);
    const data = await res.json();

    // Move map to demo region
    if (data.map_center) map.setView(data.map_center, 8);

    hideProc();
    renderAll(data);
    setStatus('success', `Demo done — ${data.elapsed_seconds}s`);
    toast('info', `Demo: ${selectedDisaster} scenario loaded`);
  } catch (err) {
    hideProc();
    setStatus('error', 'Demo failed — backend running?');
    toast('error', `Cannot reach backend: ${err.message}`);
    console.error(err);
  }
}

async function runLiveNASA() {
  showProc('Fetching Live Global Data (NASA + USGS + GDACS)…');
  try {
    const [nasaRes, usgsRes, gdacsRes] = await Promise.all([
      fetch('https://eonet.gsfc.nasa.gov/api/v3/events?status=open&days=30'),
      fetch('https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/4.5_month.geojson'),
      fetch('https://www.gdacs.org/gdacsapi/api/events/geteventlist/MAP?eventtypes=FL')
    ]);
    
    if (!nasaRes.ok) throw new Error(`NASA API error ${nasaRes.status}`);
    if (!usgsRes.ok) throw new Error(`USGS API error ${usgsRes.status}`);
    if (!gdacsRes.ok) console.warn(`GDACS API error ${gdacsRes.status}`);
    
    const nasaData = await nasaRes.json();
    const usgsData = await usgsRes.json();
    let gdacsData = { features: [] };
    if (gdacsRes.ok) {
      gdacsData = await gdacsRes.json();
    }
    
    // Clear existing map layers
    if (imgOverlay) { map.removeLayer(imgOverlay); imgOverlay = null; }
    if (gjLayer)    { map.removeLayer(gjLayer);    gjLayer = null; }
    if (nasaLayer)  { map.removeLayer(nasaLayer);  nasaLayer = null; }
    
    // Switch to dark street mode for global view
    setBase('street');
    document.getElementById('mapEmpty').classList.add('hidden');
    
    let markers = [];
    let priorityList = [];
    
    // Process NASA Events
    nasaData.events.forEach((evt, idx) => {
      if (!evt.geometry || evt.geometry.length === 0) return;
      
      const geom = evt.geometry[evt.geometry.length - 1]; // latest geometry
      if (geom.type !== 'Point') return;
      
      const [lon, lat] = geom.coordinates;
      const cat = evt.categories[0]?.id || 'unknown';
      const catLabel = evt.categories[0]?.title || 'Unknown Event';
      
      let color = '#a8a29e'; // Default gray
      let severity = 'LOW';
      let icon = 'fa-circle-info';
      
      if (cat.includes('wildfire') || cat.includes('volcano')) {
        color = '#dc2626'; // Red (Wildfire)
        severity = 'HIGH';
        icon = cat.includes('wildfire') ? 'fa-fire' : 'fa-mountain';
      } else if (cat.includes('storm') || cat.includes('cyclone') || cat.includes('flood')) {
        color = '#1e90ff'; // Blue (Flood / Storm)
        severity = 'MEDIUM';
        icon = cat.includes('flood') ? 'fa-water' : 'fa-wind';
      } else if (cat.includes('iceberg') || cat.includes('seaIce')) {
        color = '#ffffff'; // White (Iceberg)
        severity = 'LOW';
        icon = 'fa-icicles';
      }
      
      const iconHtml = `<div class="pulse-icon severity-${severity}" style="background-color: ${color}; --pulse-color: ${color}; width: 16px; height: 16px;"></div>`;
      const marker = L.marker([lat, lon], {
        icon: L.divIcon({ html: iconHtml, className: '', iconSize: [16, 16], iconAnchor: [8, 8] })
      }).bindPopup(`
        <div style="padding:4px">
          <strong style="color:${color};font-size:14px"><i class="fa-solid ${icon}"></i> ${catLabel}</strong>
          <div style="font-size:11px;color:#dde7f8;margin-top:6px">${evt.title}</div>
          <div style="font-size:9px;color:#7a96c4;margin-top:4px">NASA EONET &bull; ${new Date(geom.date).toLocaleDateString()}</div>
        </div>
      `);
      
      markers.push(marker);
      priorityList.push({
        zone_id: evt.id,
        dominant_class: catLabel,
        severity_level: severity,
        severity_score: severity === 'HIGH' ? 95 : severity === 'MEDIUM' ? 65 : 25,
        coordinates: `${lat.toFixed(2)}N, ${lon.toFixed(2)}E`,
        disaster_type: catLabel,
        title: evt.title,
        lat: lat, lon: lon,
        date: geom.date,
        color: color, icon: icon
      });
    });
    
    // Process USGS Earthquakes
    usgsData.features.forEach(feat => {
      const props = feat.properties;
      const geom = feat.geometry;
      if (!geom || geom.type !== 'Point') return;
      
      const [lon, lat, depth] = geom.coordinates;
      const mag = props.mag;
      
      let color = '#f97316'; // Orange for earthquake
      let severity = 'LOW';
      
      if (mag >= 6.5) {
        severity = 'HIGH';
      } else if (mag >= 5.0) {
        severity = 'MEDIUM';
      }
      
      const icon = 'fa-house-crack';
      
      const size = mag * 3;
      const iconHtml = `<div class="pulse-icon severity-${severity}" style="background-color: ${color}; --pulse-color: ${color}; width: ${size}px; height: ${size}px;"></div>`;
      const marker = L.marker([lat, lon], {
        icon: L.divIcon({ html: iconHtml, className: '', iconSize: [size, size], iconAnchor: [size/2, size/2] })
      }).bindPopup(`
        <div style="padding:4px">
          <strong style="color:${color};font-size:14px"><i class="fa-solid ${icon}"></i> Earthquake (M${mag.toFixed(1)})</strong>
          <div style="font-size:11px;color:#dde7f8;margin-top:6px">${props.title}</div>
          <div style="font-size:9px;color:#7a96c4;margin-top:4px">USGS &bull; ${new Date(props.time).toLocaleDateString()}</div>
        </div>
      `);
      
      markers.push(marker);
      priorityList.push({
        zone_id: feat.id,
        dominant_class: 'Earthquake',
        severity_level: severity,
        severity_score: Math.min(Math.round(mag * 12), 100), // convert mag to a 0-100 score roughly
        coordinates: `${lat.toFixed(2)}N, ${lon.toFixed(2)}E`,
        disaster_type: 'Earthquake',
        title: props.title,
        lat: lat, lon: lon,
        date: new Date(props.time).toISOString(),
        color: color, icon: icon
      });
    });
    
    // Process GDACS Floods
    gdacsData.features.forEach(feat => {
      const props = feat.properties;
      const geom = feat.geometry;
      if (!geom || geom.type !== 'Point') return;
      
      const [lon, lat] = geom.coordinates;
      const severityClass = props.alertlevel || 'Green';
      
      let color = '#1e90ff'; // Blue for flood
      let severity = 'LOW';
      let score = 30;
      
      if (severityClass === 'Red') {
        severity = 'HIGH';
        score = 90;
      } else if (severityClass === 'Orange') {
        severity = 'MEDIUM';
        score = 60;
      }
      
      const icon = 'fa-water';
      const title = props.name || props.description || 'Flood Event';
      
      const radius = severityClass === 'Red' ? 12 : severityClass === 'Orange' ? 10 : 8;
      const size = radius * 2;
      const iconHtml = `<div class="pulse-icon severity-${severity}" style="background-color: ${color}; --pulse-color: ${color}; width: ${size}px; height: ${size}px;"></div>`;
      const marker = L.marker([lat, lon], {
        icon: L.divIcon({ html: iconHtml, className: '', iconSize: [size, size], iconAnchor: [size/2, size/2] })
      }).bindPopup(`
        <div style="padding:4px">
          <strong style="color:${color};font-size:14px"><i class="fa-solid ${icon}"></i> Flood (${severityClass} Alert)</strong>
          <div style="font-size:11px;color:#dde7f8;margin-top:6px">${title}</div>
          <div style="font-size:9px;color:#7a96c4;margin-top:4px">GDACS &bull; ${props.country || 'Unknown Location'}</div>
        </div>
      `);
      
      markers.push(marker);
      priorityList.push({
        zone_id: `gdacs_${props.eventid}`,
        dominant_class: 'Flood',
        severity_level: severity,
        severity_score: score,
        coordinates: `${lat.toFixed(2)}N, ${lon.toFixed(2)}E`,
        disaster_type: 'Flood',
        title: title,
        lat: lat, lon: lon,
        date: props.fromdate || new Date().toISOString(),
        color: color, icon: icon
      });
    });
    
    nasaLayer = L.featureGroup(markers).addTo(map);
    map.fitBounds(nasaLayer.getBounds(), { padding: [50, 50] });
    
    // Sort priority list by severity
    priorityList.sort((a, b) => b.severity_score - a.severity_score);
    // Reassign ranks
    priorityList.forEach((p, i) => p.rank = i + 1);
    
    // Render custom priority list for NASA data
    renderNASAPriorityList(priorityList);
    
    // Update Stats Card
    document.getElementById('severityCard').classList.add('hidden');
    
    hideProc();
    setStatus('success', `Live Feed: ${markers.length} events loaded`);
    toast('success', `NASA & USGS data loaded successfully`);
    
  } catch(err) {
    hideProc();
    setStatus('error', 'Live API failed');
    toast('error', `Cannot fetch live data: ${err.message}`);
    console.error(err);
  }
}

function renderNASAPriorityList(list) {
  const badge = document.getElementById('zoneBadge');
  badge.textContent = `${list.length} global events`;

  const container = document.getElementById('priorityList');
  container.innerHTML = list.map(z => `
    <div class="pri-item" onclick="map.flyTo([${z.lat}, ${z.lon}], 8)">
      <div class="pri-rank" style="background:${z.color}20; color:${z.color}; border:1px solid ${z.color}50">#${z.rank}</div>
      <div class="pri-info">
        <div class="pri-zone" style="font-size:12px">${z.title}</div>
        <div class="pri-sub" style="margin-top:3px"><i class="fa-solid ${z.icon}" style="color:${z.color}"></i> ${z.dominant_class} &middot; ${z.coordinates}</div>
      </div>
      <span class="pri-badge" style="background:${z.color}20; color:${z.color}">${z.severity_level}</span>
    </div>
  `).join('');
}

// ── Render everything ──────────────────────────────────────────────────────────
function renderAll(data) {
  currentGJ   = data.geojson;
  currentMask = data.mask_image;
  currentRpt  = data.rescue_report;

  renderSeverity(data.severity);
  renderLegend(data.legend);
  renderStats(data.spectral_analysis, data.elapsed_seconds, data.severity);
  renderPriority(data.rescue_report);
  renderMapLayers(data);

  document.getElementById('exportCard').classList.remove('hidden');
  document.getElementById('mapEmpty').classList.add('hidden');
}

// ── Severity card ──────────────────────────────────────────────────────────────
function renderSeverity(sev) {
  const card = document.getElementById('severityCard');
  card.classList.remove('hidden');

  const badge = document.getElementById('sevBadge');
  badge.textContent  = sev.severity_level;
  badge.className    = `sev-badge ${sev.severity_level}`;

  document.getElementById('sevScore').textContent = `${sev.severity_score}%`;

  const dtLabel = sev.disaster_type
    ? sev.disaster_type.charAt(0).toUpperCase() + sev.disaster_type.slice(1)
    : 'Multi-Hazard';
  const dtIcons = { flood:'fa-water', earthquake:'fa-house-crack', wildfire:'fa-fire', cyclone:'fa-wind', generic:'fa-triangle-exclamation' };
  const icon = dtIcons[sev.disaster_type] || 'fa-triangle-exclamation';
  document.getElementById('sevDisaster').innerHTML = `<i class="fa-solid ${icon}"></i> ${dtLabel} Assessment`;

  const pct = sev.class_percentages || {};
  const bars = [
    { label:'Flood / Water',     key:'Flood / Water',     color:'#1e90ff' },
    { label:'Structural Damage', key:'Structural Damage',  color:'#dc2626' },
    { label:'Road Blockage',     key:'Road Blockage',      color:'#f97316' },
    { label:'Wildfire / Burn',   key:'Wildfire / Burn',    color:'#ef501e' },
  ];
  document.getElementById('severityBars').innerHTML = bars.map(b => {
    const v = pct[b.key] || 0;
    return `
      <div class="sev-bar-row">
        <span class="sev-bar-label">${b.label}</span>
        <div class="sev-bar-track">
          <div class="sev-bar-fill" style="width:${Math.min(v,100)}%;background:${b.color}"></div>
        </div>
        <span class="sev-bar-val">${v.toFixed(1)}%</span>
      </div>`;
  }).join('');
}

// ── Legend percentages ─────────────────────────────────────────────────────────
function renderLegend(legend) {
  if (!legend) return;
  legend.forEach(item => {
    const el = document.getElementById(`lpct${item.class_id}`);
    if (el) el.textContent = `${item.percentage}%`;
  });
}

// ── Stats bar ──────────────────────────────────────────────────────────────────
function renderStats(spec, elapsed, sev) {
  document.getElementById('statsBar').classList.remove('hidden');
  document.getElementById('stWater').textContent  = `${spec.water_pct_proxy}%`;
  document.getElementById('stDamage').textContent = `${spec.damage_proxy_pct}%`;
  document.getElementById('stFire').textContent   = `${(sev.class_percentages?.['Wildfire / Burn'] || 0).toFixed(1)}%`;
  document.getElementById('stVeg').textContent    = `${spec.vegetation_pct_proxy}%`;
  document.getElementById('stTime').textContent   = `${elapsed}s`;
  const sz = sev.image_size;
  document.getElementById('stDims').textContent   = sz ? `${sz.width}x${sz.height}` : '—';
}

// ── Priority list ──────────────────────────────────────────────────────────────
function renderPriority(report) {
  const badge = document.getElementById('zoneBadge');
  badge.textContent = `${report.total_zones} zones`;

  const container = document.getElementById('priorityList');
  container.innerHTML = report.full_ranking.map(z => `
    <div class="pri-item" onclick='showZoneDetail(${JSON.stringify(z).replace(/'/g,"&#39;")})'>
      <div class="pri-rank ${z.severity_level}">#${z.rank}</div>
      <div class="pri-info">
        <div class="pri-zone">${z.zone_id}</div>
        <div class="pri-sub">${z.dominant_class} &middot; ${z.coordinates}</div>
      </div>
      <span class="pri-badge ${z.severity_level}">${z.severity_level}</span>
    </div>
  `).join('');
}

// ── Zone detail panel ──────────────────────────────────────────────────────────
function showZoneDetail(z) {
  document.getElementById('zoneDetailCard').classList.remove('hidden');
  const lvl = z.severity_level;

  const dtIcons = { flood:'fa-water', earthquake:'fa-house-crack', wildfire:'fa-fire', cyclone:'fa-wind', generic:'fa-triangle-exclamation' };
  const dtIcon = dtIcons[z.disaster_type] || 'fa-circle-info';

  document.getElementById('zoneDetailBody').innerHTML = `
    <div class="detail-row"><i class="fa-solid fa-tag"></i><span class="detail-lbl">Zone ID</span><span class="detail-val">${z.zone_id}</span></div>
    <div class="detail-row"><i class="fa-solid fa-triangle-exclamation"></i><span class="detail-lbl">Severity</span><span class="detail-val ${lvl}">${lvl} (${z.severity_score}%)</span></div>
    <div class="detail-row"><i class="fa-solid fa-ranking-star"></i><span class="detail-lbl">Priority Rank</span><span class="detail-val">#${z.rank}</span></div>
    <div class="detail-row"><i class="fa-solid fa-crosshairs"></i><span class="detail-lbl">Coordinates</span><span class="detail-val">${z.coordinates}</span></div>
    <div class="detail-row"><i class="fa-solid ${dtIcon}" style="color:var(--blue)"></i><span class="detail-lbl">Disaster Type</span><span class="detail-val">${z.disaster_type || '—'}</span></div>
    <div class="detail-row"><i class="fa-solid fa-droplet" style="color:#1e90ff"></i><span class="detail-lbl">Flood Coverage</span><span class="detail-val">${z.flood_pct}%</span></div>
    <div class="detail-row"><i class="fa-solid fa-house-crack" style="color:#dc2626"></i><span class="detail-lbl">Structural Damage</span><span class="detail-val">${z.damage_pct}%</span></div>
    <div class="detail-row"><i class="fa-solid fa-road-barrier" style="color:#f97316"></i><span class="detail-lbl">Road Blockage</span><span class="detail-val">${z.road_pct}%</span></div>
    <div class="detail-row"><i class="fa-solid fa-fire" style="color:#ef501e"></i><span class="detail-lbl">Wildfire / Burn</span><span class="detail-val">${z.wildfire_pct || 0}%</span></div>
    <div class="detail-row"><i class="fa-solid fa-circle-info"></i><span class="detail-lbl">Dominant Class</span><span class="detail-val">${z.dominant_class}</span></div>
    
    <div style="margin-top:12px; padding:10px; background:rgba(239, 68, 68, 0.08); border:1px solid rgba(239, 68, 68, 0.2); border-radius:6px;">
      <div style="font-size:9px; color:var(--red); font-weight:800; text-transform:uppercase; letter-spacing:0.5px; margin-bottom:4px;">
        <i class="fa-solid fa-truck-medical"></i> Actionable Rescue Directive
      </div>
      <div style="font-size:11px; color:#dde7f8; line-height:1.4;">
        ${z.rescue_directive || 'No specific directives generated.'}
      </div>
    </div>
  `;
}

function closeZoneDetail() {
  document.getElementById('zoneDetailCard').classList.add('hidden');
}

// ── Map layers ─────────────────────────────────────────────────────────────────
function renderMapLayers(data) {
  if (imgOverlay) { map.removeLayer(imgOverlay); imgOverlay = null; }
  if (gjLayer)    { map.removeLayer(gjLayer);    gjLayer    = null; }

  // Prefer bounds from the backend (if running demo), fallback to inputs
  let minLat, maxLat, minLon, maxLon;
  
  if (data.geojson && data.geojson.metadata && data.geojson.metadata.bbox) {
    const bb = data.geojson.metadata.bbox;
    minLat = bb.min_lat; maxLat = bb.max_lat;
    minLon = bb.min_lon; maxLon = bb.max_lon;
    
    // Sync UI inputs so the user sees the real bounds
    document.getElementById('minLat').value = minLat;
    document.getElementById('maxLat').value = maxLat;
    document.getElementById('minLon').value = minLon;
    document.getElementById('maxLon').value = maxLon;
  } else {
    minLat = parseFloat(document.getElementById('minLat').value);
    maxLat = parseFloat(document.getElementById('maxLat').value);
    minLon = parseFloat(document.getElementById('minLon').value);
    maxLon = parseFloat(document.getElementById('maxLon').value);
  }

  const bounds = [[minLat, minLon], [maxLat, maxLon]];

  // Image overlay
  imgOverlay = L.imageOverlay(data.overlay_image, bounds, {
    opacity: 0.55,
    interactive: false,
  }).addTo(map);

  // GeoJSON zones
  buildGeoJSONLayer(data.geojson);

  // Fit map
  map.fitBounds(bounds, { padding: [30, 30] });

  // Switch to overlay mode
  setBase('overlay');
}

function buildGeoJSONLayer(gj) {
  if (gjLayer) { map.removeLayer(gjLayer); gjLayer = null; }
  if (!gj) return;

  gjLayer = L.geoJSON(gj, {
    style: feat => zoneStyle(feat),
    onEachFeature: (feat, layer) => {
      layer.on({
        mouseover: e => e.target.setStyle({ weight:3, fillOpacity:0.55 }),
        mouseout:  e => gjLayer && gjLayer.resetStyle(e.target),
        click:     e => onZoneClick(feat, e),
      });
    },
  }).addTo(map);
}

function zoneStyle(feat) {
  const p   = feat.properties;
  const clsNum = { 'Flood / Water':1, 'Structural Damage':2, 'Road Blockage':3, 'Wildfire / Burn':4 };
  const cid = clsNum[p.dominant_class];
  const isHidden = cid && hiddenCls.has(cid);

  return {
    color:       p.fill_color,
    weight:      p.severity_level === 'HIGH' ? 2.5 : 1.5,
    opacity:     isHidden ? 0 : 0.9,
    fillColor:   p.fill_color,
    fillOpacity: isHidden ? 0 : (p.severity_level === 'HIGH' ? 0.35 : 0.20),
    dashArray:   p.severity_level === 'LOW' ? '6,4' : null,
  };
}

function refreshGJ() {
  if (currentGJ) buildGeoJSONLayer(currentGJ);
}

// ── Basemap toggle ─────────────────────────────────────────────────────────────
function setBase(mode) {
  baseMode = mode;
  document.querySelectorAll('.tgl').forEach(b => b.classList.remove('active'));
  document.getElementById('opacityCtrl').classList.add('hidden');

  if (mode === 'sat') {
    document.getElementById('tglSat').classList.add('active');
    if (!map.hasLayer(baseSat))    map.addLayer(baseSat);
    if (map.hasLayer(baseStreet))  map.removeLayer(baseStreet);
    if (imgOverlay) imgOverlay.setOpacity(0);

  } else if (mode === 'street') {
    document.getElementById('tglStreet').classList.add('active');
    if (map.hasLayer(baseSat))      map.removeLayer(baseSat);
    if (!map.hasLayer(baseStreet))  map.addLayer(baseStreet);
    if (imgOverlay) imgOverlay.setOpacity(0);

  } else if (mode === 'overlay') {
    document.getElementById('tglOverlay').classList.add('active');
    if (!map.hasLayer(baseSat)) map.addLayer(baseSat);
    if (map.hasLayer(baseStreet)) map.removeLayer(baseStreet);
    if (imgOverlay) {
      const val = parseInt(document.getElementById('overlayOpacity').value, 10);
      imgOverlay.setOpacity(val / 100);
    }
    document.getElementById('opacityCtrl').classList.remove('hidden');
  }
}

function setOverlayOpacity(val) {
  document.getElementById('opacityVal').textContent = `${val}%`;
  if (imgOverlay && baseMode === 'overlay') imgOverlay.setOpacity(val / 100);
}

// ── Layer (class) toggle ───────────────────────────────────────────────────────
function toggleClass(cid) {
  const eye = document.getElementById(`leye${cid}`);
  const row = document.querySelector(`.leg-row[data-cls="${cid}"]`);
  if (hiddenCls.has(cid)) {
    hiddenCls.delete(cid);
    eye.className = 'fa-solid fa-eye leg-eye';
    row.classList.remove('dim');
  } else {
    hiddenCls.add(cid);
    eye.className = 'fa-solid fa-eye-slash leg-eye';
    row.classList.add('dim');
  }
  refreshGJ();
}

// ── Zone popup (on map click) ─────────────────────────────────────────────────
function onZoneClick(feat, e) {
  const p   = feat.properties;
  const clr = p.fill_color;

  L.popup({ maxWidth:290 })
    .setLatLng(e.latlng)
    .setContent(`
      <div style="padding:6px">
        <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:10px">
          <strong style="font-size:15px;color:#dde7f8">${p.zone_id}</strong>
          <span style="font-size:10px;padding:2px 8px;border-radius:4px;background:${clr}25;color:${clr};border:1px solid ${clr}">${p.severity_level}</span>
        </div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:10px">
          <div>
            <div style="font-size:9px;color:#7a96c4;margin-bottom:2px">SEVERITY</div>
            <div style="font-size:22px;font-weight:800;color:${clr}">${p.severity_score}%</div>
          </div>
          <div>
            <div style="font-size:9px;color:#7a96c4;margin-bottom:2px">PRIORITY</div>
            <div style="font-size:22px;font-weight:800;color:#dde7f8">#${p.rescue_priority}</div>
          </div>
        </div>
        <div style="border-top:1px solid rgba(80,120,200,0.2);padding-top:8px;font-size:11px">
          <div style="color:#7a96c4;margin-bottom:5px;font-size:9px;text-transform:uppercase;letter-spacing:.5px">Damage Breakdown</div>
          ${row('#1e90ff','Flood',p.flood_pct)}
          ${row('#dc2626','Damage',p.damage_pct)}
          ${row('#f97316','Road',p.road_pct)}
          ${row('#ef501e','Wildfire',p.wildfire_pct||0)}
        </div>
        <div style="margin-top:8px; padding:6px; background:rgba(59, 130, 246, 0.1); border-radius:4px; border: 1px solid rgba(59, 130, 246, 0.3);">
          <div style="font-size:8px; color:#60a5fa; font-weight:700; text-transform:uppercase; margin-bottom:2px;">Rescue Directive</div>
          <div style="font-size:10px; color:#dde7f8; line-height:1.3;">${p.rescue_directive || 'N/A'}</div>
        </div>
        <div style="margin-top:8px;font-size:9px;color:#3d5475">${p.coordinates} &bull; ${p.disaster_label||''}</div>
      </div>`)
    .openOn(map);

  // Sync zone detail panel
  showZoneDetail({
    zone_id:      p.zone_id,
    severity_level: p.severity_level,
    severity_score: p.severity_score,
    rank:         p.rescue_priority,
    coordinates:  p.coordinates,
    disaster_type: p.disaster_type,
    dominant_class: p.dominant_class,
    flood_pct:    p.flood_pct,
    damage_pct:   p.damage_pct,
    road_pct:     p.road_pct,
    wildfire_pct: p.wildfire_pct || 0,
    rescue_directive: p.rescue_directive,
  });
}

function row(color, label, val) {
  return `<div style="display:flex;justify-content:space-between;margin-bottom:3px">
    <span style="color:${color}">&#9679; ${label}</span><span>${val}%</span></div>`;
}

// ── Downloads ──────────────────────────────────────────────────────────────────
function dlGeoJSON() {
  if (!currentGJ) return;
  download(new Blob([JSON.stringify(currentGJ, null, 2)], { type:'application/json' }), 'disaster_zones.geojson');
  toast('success', 'GeoJSON downloaded');
}
function dlMask() {
  if (!currentMask) return;
  const a = document.createElement('a');
  a.href = currentMask; a.download = 'segmentation_mask.png'; a.click();
  toast('success', 'Mask image downloaded');
}
function dlReport() {
  if (!currentRpt) return;
  const lines = [
    '='.repeat(55),
    '  SATELLITE DISASTER DAMAGE ASSESSMENT REPORT',
    '='.repeat(55),
    `  Generated : ${new Date().toISOString()}`,
    `  Disaster  : ${currentRpt.disaster_label || currentRpt.disaster_type || 'N/A'}`,
    `  Total Zones: ${currentRpt.total_zones}`,
    `  HIGH       : ${currentRpt.high_priority_count}`,
    `  MEDIUM     : ${currentRpt.medium_priority_count}`,
    `  LOW        : ${currentRpt.low_priority_count}`,
    '',
    '-- RESCUE PRIORITY RANKING '.padEnd(55,'-'),
    '',
    ...currentRpt.full_ranking.map(z =>
      `  #${String(z.rank).padStart(2)} | ${z.zone_id.padEnd(10)} | ${z.severity_level.padEnd(6)} | ${String(z.severity_score).padStart(5)}% | ${z.coordinates}`
    ),
    '',
    '='.repeat(55),
  ];
  download(new Blob([lines.join('\n')], { type:'text/plain' }), 'rescue_report.txt');
  toast('success', 'Report downloaded');
}
function download(blob, name) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = name; a.click();
  URL.revokeObjectURL(url);
}

// ── Toasts ─────────────────────────────────────────────────────────────────────
function toast(type, msg) {
  const w = document.getElementById('toastWrap');
  const t = document.createElement('div');
  t.className = `toast ${type}`;
  t.innerHTML = msg;
  w.appendChild(t);
  setTimeout(() => {
    t.style.cssText = 'opacity:0;transform:translateY(8px);transition:.25s ease';
    setTimeout(() => t.remove(), 260);
  }, 3600);
}

// ── Bootstrap ──────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  initMap();

  // Keyboard shortcuts
  document.addEventListener('keydown', e => {
    if (e.target.matches('input,select,textarea')) return;
    if (e.key === 'd') runSampleDemo();
    if (e.key === 'u') triggerUpload();
    if (e.key === '1') selectDisaster('flood');
    if (e.key === '2') selectDisaster('earthquake');
    if (e.key === '3') selectDisaster('wildfire');
    if (e.key === '4') selectDisaster('cyclone');
  });

  toast('info', 'Ready &mdash; pick a disaster type then press <strong>D</strong> for demo');
});
