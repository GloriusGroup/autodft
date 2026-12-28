// ── Molecules page: SP energies and density viewer ──────────────

// Fetched only once a tickbox is ticked; reset per project load. The
// promises are kept so a tick mid-fetch never fetches twice.
var molsSp = { project: null, energies: null, densities: null, energiesP: null, densitiesP: null };

function spExtraSlot(c, type) {
    var tid = c.tasks && c.tasks[type];
    if (c[type] !== 'successful' || !tid) return '';
    return '<div class="sp-extra" data-tid="' + escHtml(tid) + '" data-type="' + type + '"></div>';
}

function spExtraHtml(tid, type, showE, showD, showF) {
    var parts = [];
    var e = showE && molsSp.energies && molsSp.energies[tid];
    if (e) {
        parts.push('<div class="sp-energy" title="electronic energy">E ' + fmtFixed(e.energy, 6) + ' Eh</div>');
        if (type === 'singlepoint' && e.gibbs !== null && e.gibbs !== undefined) {
            parts.push('<div class="sp-energy" title="E(SP) + G-E(el) of the optimisation (raw ORCA, no quasi-RRHO)">G '
                + fmtFixed(e.gibbs, 6) + ' Eh</div>');
        }
    }
    var d = showD && molsSp.densities && molsSp.densities[tid];
    if (d) {
        var btns = [];
        if (d.eldens) btns.push('<button type="button" class="btn-mini sp-dens-btn" data-tid="' + escHtml(tid) + '" data-kind="eldens">ElDens</button>');
        if (d.spindens) btns.push('<button type="button" class="btn-mini sp-dens-btn" data-tid="' + escHtml(tid) + '" data-kind="spindens">SpinDens</button>');
        parts.push('<div class="sp-dens">' + btns.join('') + '</div>');
    }
    if (showF) {
        var files = type === 'optimization' ? ['xyz', 'out'] : ['out'];
        parts.push('<div class="sp-dens">' + files.map(function (kind) {
            return '<button type="button" class="btn-mini sp-file-btn" data-tid="' + escHtml(tid)
                + '" data-kind="' + kind + '">.' + kind + '</button>';
        }).join('') + '</div>');
    }
    return parts.join('');
}

async function fetchSpTasks(project, what) {
    return (await apiJSON(what === 'sp-energies' ? 'Loading energies…' : 'Looking for density files…',
                          '/api/projects/' + projectPath(project) + '/' + what)).tasks || {};
}

function spTasksPromise(sp, what) {
    var key = what === 'sp-energies' ? 'energiesP' : 'densitiesP';
    if (!sp[key]) {
        // A failed fetch is forgotten, so ticking again retries.
        sp[key] = fetchSpTasks(sp.project, what).catch(function (e) { sp[key] = null; throw e; });
    }
    return sp[key];
}

async function applySpExtras() {
    var sp = molsSp;
    var showE = document.getElementById('showEnergies').checked;
    var showD = document.getElementById('showDensities').checked;
    var status = document.getElementById('spExtrasStatus');
    if (!sp.project) return;
    try {
        if ((showE && !sp.energies) || (showD && !sp.densities)) {
            await withLoading('Loading singlepoint data…', async function () {
                if (showE && !sp.energies) {
                    status.textContent = 'Loading energies…';
                    sp.energies = await spTasksPromise(sp, 'sp-energies');
                }
                if (showD && !sp.densities) {
                    status.textContent = 'Looking for density files…';
                    sp.densities = await spTasksPromise(sp, 'sp-densities');
                }
            });
        }
        if (sp === molsSp) status.textContent = '';
    } catch (e) {
        if (sp === molsSp) status.innerHTML = errHtml('Failed: ', e);
    }
    if (sp !== molsSp) return;
    showE = document.getElementById('showEnergies').checked;
    showD = document.getElementById('showDensities').checked;
    var showF = document.getElementById('showDownloads').checked;
    document.querySelectorAll('#moleculesTableBody .sp-extra').forEach(function (div) {
        div.innerHTML = spExtraHtml(div.dataset.tid, div.dataset.type, showE, showD, showF);
    });
}

// One byte probed under the overlay, so a missing file says so; then the browser streams it to disk.
async function downloadProbed(label, url, status) {
    try {
        var resp = await loadingFetch(label, url, { headers: { Range: 'bytes=0-0' } });
        // 416: an empty file.
        if (!resp.ok && resp.status !== 416) throw await apiError(resp);
        var a = document.createElement('a');
        a.href = url;
        a.download = '';  // the server's filename
        document.body.appendChild(a);
        a.click();
        a.remove();
        if (status) status.textContent = '';
    } catch (e) {
        if (status) status.innerHTML = errHtml('Download failed: ', e);
    }
}

function downloadTaskFile(tid, kind) {
    var url = '/api/projects/' + projectPath(molsSp.project) + '/tasks/' + encodeURIComponent(tid) + '/files/' + kind;
    return downloadProbed('Downloading .' + kind + '…', url, document.getElementById('spExtrasStatus'));
}

// Pinned with SRI; loaded on the first viewer opened.
var THREEDMOL_URL = 'https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.4.2/3Dmol-min.js';
var THREEDMOL_SRI = 'sha384-zxWwO8usW1MzUHquSL3foT+Cw2ndelPQ5bNzHVYdKGiJ0vqvqQ8Y9XeKLmotffmQ';
var _3dmolPromise = null;
function load3Dmol() {
    if (window.$3Dmol) return Promise.resolve(window.$3Dmol);
    if (!_3dmolPromise) {
        _3dmolPromise = new Promise(function (resolve, reject) {
            var s = document.createElement('script');
            s.src = THREEDMOL_URL;
            s.integrity = THREEDMOL_SRI;
            s.crossOrigin = 'anonymous';
            s.onload = function () {
                if (window.$3Dmol) resolve(window.$3Dmol);
                else reject(new Error('3Dmol.js did not initialise'));
            };
            s.onerror = function () { _3dmolPromise = null; reject(new Error('could not load 3Dmol.js')); };
            document.head.appendChild(s);
        });
    }
    return _3dmolPromise;
}

var DENSITY_ISO = { eldens: 0.02, spindens: 0.004 };
// 3Dmol parses a cube twice; above this the viewer asks first.
var DENSITY_ASK_BYTES = 100 * 1024 * 1024;
var densityView = { token: 0, viewer: null, volume: null, kind: null, ctl: null };

function closeDensityModal() {
    densityView.token++;
    if (densityView.ctl) densityView.ctl.abort();
    densityView.ctl = null;
    if (densityView.viewer) { try { densityView.viewer.clear(); } catch (_) {} }
    densityView.viewer = null;
    densityView.volume = null;
    document.getElementById('densityViewer').innerHTML = '';
    document.getElementById('densityModal').style.display = 'none';
}

// Cached: whether this browser can make a WebGL context.
function webglAvailable() {
    if (webglAvailable.ok === undefined) {
        try {
            var c = document.createElement('canvas');
            webglAvailable.ok = !!(c.getContext('webgl2') || c.getContext('webgl'));
        } catch (_) { webglAvailable.ok = false; }
    }
    return webglAvailable.ok;
}

// Not under the loading overlay: the modal shows its own state and Close aborts the request.
async function openDensityModal(tid, kind) {
    if (densityView.ctl) densityView.ctl.abort();
    var token = ++densityView.token;
    var ctl = densityView.ctl = new AbortController();
    var project = molsSp.project;
    var avail = (molsSp.densities && molsSp.densities[tid]) || {};
    var building = !!(avail.build && avail.build[kind]);
    var status = document.getElementById('densityStatus');
    document.getElementById('densityModalTitle').textContent =
        (kind === 'spindens' ? 'Spin density' : 'Electron density') + ' · task ' + tid;
    document.getElementById('densityControls').style.display = 'none';
    document.getElementById('densityViewer').innerHTML = '';
    status.className = 'pp-waiting';
    status.textContent = building
        ? 'Building cube with orca_plot… this can take a few minutes.'
        : 'Loading cube…';
    document.getElementById('densityModal').style.display = 'flex';
    if (!webglAvailable()) {
        densityView.ctl = null;
        status.className = 'pp-waiting pp-warn';
        status.textContent = 'This browser cannot show 3D views (WebGL is unavailable).';
        return;
    }
    var url = '/api/projects/' + projectPath(project) + '/densities/' + encodeURIComponent(tid) + '/' + kind;
    async function post() {
        var resp = await uiFetch(null, url, { method: 'POST', signal: ctl.signal });
        if (!resp.ok) {
            var err = await apiError(resp);
            err.busy = resp.status === 503;
            throw err;
        }
        return resp;
    }
    try {
        var lib = load3Dmol();
        var resp = await post();
        if (avail.build) avail.build[kind] = false;
        var size = parseInt(resp.headers.get('Content-Length'), 10) || 0;
        if (size > DENSITY_ASK_BYTES) {
            // Asked with the reply dropped (unread, it holds the project's read); Yes posts again for the built cube.
            ctl.abort();
            if (!confirm('This cube is ' + Math.round(size / (1024 * 1024))
                    + ' MB. Loading it into the viewer takes a lot of memory. Load it?')) {
                closeDensityModal();
                return;
            }
            ctl = densityView.ctl = new AbortController();
            resp = await post();
        }
        var cube = await resp.text();
        var $3D = await lib;
        if (token !== densityView.token) return;
        densityView.ctl = null;
        status.textContent = '';
        renderDensity($3D, cube, kind);
    } catch (e) {
        if (token !== densityView.token) return;
        densityView.ctl = null;
        status.className = 'pp-waiting pp-warn';
        status.textContent = (e && e.busy ? '' : 'Failed: ') + (e && e.message ? e.message : String(e));
    }
}

function renderDensity($3D, cube, kind) {
    var el = document.getElementById('densityViewer');
    el.innerHTML = '';
    var viewer = $3D.createViewer(el, { backgroundColor: 'white' });
    viewer.addModel(cube, 'cube');
    viewer.setStyle({}, { stick: { radius: 0.12 }, sphere: { scale: 0.22 } });
    densityView.viewer = viewer;
    densityView.volume = new $3D.VolumeData(cube, 'cube');
    densityView.kind = kind;
    document.getElementById('densityIso').value = Math.log10(DENSITY_ISO[kind]).toFixed(2);
    document.getElementById('densityControls').style.display = 'flex';
    drawIsosurfaces();
    viewer.zoomTo();
    viewer.render();
}

function drawIsosurfaces() {
    var viewer = densityView.viewer;
    if (!viewer) return;
    var iso = Math.pow(10, parseFloat(document.getElementById('densityIso').value));
    var spin = densityView.kind === 'spindens';
    document.getElementById('densityIsoValue').textContent = (spin ? '± ' : '') + iso.toPrecision(2);
    viewer.removeAllShapes();
    viewer.addIsosurface(densityView.volume, { isoval: iso, color: '#2563eb', opacity: spin ? 0.85 : 0.7 });
    if (spin) viewer.addIsosurface(densityView.volume, { isoval: -iso, color: '#dc2626', opacity: 0.85 });
    viewer.render();
}

(function () {
    document.getElementById('showEnergies').addEventListener('change', applySpExtras);
    document.getElementById('showDensities').addEventListener('change', applySpExtras);
    document.getElementById('showDownloads').addEventListener('change', applySpExtras);
    document.getElementById('moleculesTableBody').addEventListener('click', function (e) {
        var btn = e.target.closest('.sp-dens-btn');
        if (btn) openDensityModal(btn.dataset.tid, btn.dataset.kind);
        var file = e.target.closest('.sp-file-btn');
        if (file) downloadTaskFile(file.dataset.tid, file.dataset.kind);
    });
    document.getElementById('densityIso').addEventListener('input', drawIsosurfaces);
    document.getElementById('densityCloseBtn').addEventListener('click', closeDensityModal);
    document.getElementById('densityModal').addEventListener('click', function (e) {
        if (e.target === this) closeDensityModal();
    });
    document.addEventListener('keydown', function (e) {
        if (e.key === 'Escape' && document.getElementById('densityModal').style.display !== 'none') {
            closeDensityModal();
        }
    });
})();
