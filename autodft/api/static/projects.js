// ── Project Overview ────────────────────────────────────────────

var projectCache = [];
var currentProject = null;
// What navigation reuses for up to PROJECTS_MAX_AGE_MS: the list, and the project the Summary shows.
var PROJECTS_MAX_AGE_MS = 30000;
var projectsCached = { gen: 0, listAt: null, summary: null, summaryAt: null };
// The project whose Summary is on screen; a cancelled refresh of it leaves it there.
var projectShown = null;

// After an action that changes projects, and on an explicit reload.
function invalidateProjects() {
    projectsCached = { gen: projectsCached.gen + 1, listAt: null, summary: null, summaryAt: null };
}

function projectsFresh(at) {
    return at != null && Date.now() - at <= PROJECTS_MAX_AGE_MS;
}

// Navigation: fetches only what is not cached; subpages need just the list.
function ensureProjects(ui, summary) {
    if (!projectsFresh(projectsCached.listAt)) return fetchProjects(ui);
    var name = document.getElementById('projectSelect').value;
    if (summary && name && (projectsCached.summary !== name || !projectsFresh(projectsCached.summaryAt))) {
        return loadProjectDetail(name, ui);
    }
    return Promise.resolve();
}

var EMPTY_STATES = ['projectEmptyState', 'moleculesEmptyState', 'saEmptyState', 'ppEmptyState', 'mtEmptyState',
                    'tsEmptyState'];
var emptyTexts = {}, projectsLoaded = false;

// No project to show: the selects read label, the empty states show.
function showNoProjects(label) {
    var sel     = document.getElementById('projectSelect');
    var selMols = document.getElementById('projectSelectMols');
    var selSA   = document.getElementById('projectSelectSA');
    var selPP   = document.getElementById('projectSelectPP');
    var selMT   = document.getElementById('projectSelectMethods');
    var selTS   = document.getElementById('projectSelectTS');
    currentProject = projectShown = null;
    var empty = '<option value="">' + escHtml(label) + '</option>';
    sel.innerHTML = empty;
    if (selMols) selMols.innerHTML = empty;
    if (selSA)   selSA.innerHTML   = empty;
    if (selPP)   selPP.innerHTML   = empty;
    if (selMT)   selMT.innerHTML   = empty;
    if (selTS)   selTS.innerHTML   = empty;
    ['projectCards', 'projectExportSection', 'projectMoleculesSection', 'projectStatusBanner',
     'projectExtendSection'].forEach(function (id) {
        document.getElementById(id).style.display = 'none';
    });
    document.getElementById('projectEmptyState').style.display = 'block';
    if (document.getElementById('moleculesEmptyState')) {
        document.getElementById('moleculesEmptyState').style.display = 'block';
        document.getElementById('moleculesTableWrapper').style.display = 'none';
    }
    if (document.getElementById('saEmptyState')) {
        document.getElementById('saEmptyState').style.display = 'block';
        document.getElementById('saCards').style.display = 'none';
    }
    if (document.getElementById('ppEmptyState')) {
        document.getElementById('ppEmptyState').style.display = 'block';
        document.getElementById('ppCards').style.display = 'none';
    }
    if (document.getElementById('mtEmptyState')) {
        document.getElementById('mtEmptyState').style.display = 'block';
        document.getElementById('mtCards').style.display = 'none';
    }
    if (document.getElementById('tsEmptyState')) {
        document.getElementById('tsEmptyState').style.display = 'block';
        document.getElementById('tsBody').style.display = 'none';
    }
}

// ui: under the loading overlay (navigation, not timers).
async function fetchProjects(ui) {
    var gen = projectsCached.gen;
    try {
        projectCache = await apiJSON(ui ? 'Loading projects…' : null, '/api/projects');
        if (gen === projectsCached.gen) projectsCached.listAt = Date.now();
        var sel       = document.getElementById('projectSelect');
        var selMols   = document.getElementById('projectSelectMols');
        var selSA     = document.getElementById('projectSelectSA');
        var selPP     = document.getElementById('projectSelectPP');
        var selMT     = document.getElementById('projectSelectMethods');
        var selTS     = document.getElementById('projectSelectTS');
        var prev      = sel.value || (selMols && selMols.value)
                        || (selSA && selSA.value) || (selPP && selPP.value)
                        || (selMT && selMT.value) || (selTS && selTS.value) || '';

        var note = document.getElementById('projectSwitchNote');
        note.style.display = 'none';
        note.textContent = '';
        projectsLoaded = true;
        EMPTY_STATES.forEach(function (id) {
            var el = document.getElementById(id);
            if (el && id in emptyTexts) { el.innerHTML = emptyTexts[id]; delete emptyTexts[id]; }
        });
        if (!projectCache || projectCache.length === 0) {
            showNoProjects('(no projects yet)');
            return;
        }
        document.getElementById('projectEmptyState').style.display = 'none';

        var html = projectCache.map(function (p) {
            var tag = p.archived ? ' [archived]' : '';
            return '<option value="' + escHtml(p.name) + '">' +
                    escHtml(p.name) + tag + '  (' + p.molecules + ' mol, ' +
                    p.tasks_successful + '/' + p.tasks_total + ' tasks)' +
                   '</option>';
        }).join('');
        sel.innerHTML = html;
        if (selMols) selMols.innerHTML = html;
        if (selSA)   selSA.innerHTML   = html;
        if (selPP)   selPP.innerHTML   = html;
        if (selMT)   selMT.innerHTML   = html;
        if (selTS)   selTS.innerHTML   = html;

        if (prev && projectCache.some(function (p) { return p.name === prev; })) {
            sel.value = prev;
            if (selMols) selMols.value = prev;
            if (selSA)   selSA.value   = prev;
            if (selPP)   selPP.value   = prev;
            if (selMT)   selMT.value   = prev;
            if (selTS)   selTS.value   = prev;
        } else if (prev) {
            // Wiped (or moved) meanwhile: the select fell back to the first project.
            note.textContent = prev + ' no longer exists; showing ' + sel.value + '.';
            note.style.display = 'block';
        }
        loadProjectDetail(sel.value, ui);
    } catch (err) {
        if (isAbort(err)) return;
        console.warn('Failed to fetch projects:', err);
        if (projectsLoaded) return;
        showNoProjects('Could not load projects');
        EMPTY_STATES.forEach(function (id) {
            var el = document.getElementById(id);
            if (!el) return;
            if (!(id in emptyTexts)) emptyTexts[id] = el.innerHTML;
            el.textContent = 'Could not load projects: ' + err.message;
        });
    }
}

// The running banner; transition_states is there only for a project with reactions.
function runningText(data) {
    var tasks = ' (' + escHtml(data.in_flight_tasks) + ' active task' + (data.in_flight_tasks === 1 ? '' : 's') + ')';
    var ts = data.transition_states;
    if (!ts || !ts.in_flight) {
        return '<strong>' + escHtml(data.in_flight_molecules) + '</strong> molecule(s) still running' + tasks;
    }
    var reactions = '<strong>' + escHtml(ts.in_flight) + '</strong> transition-state reaction' +
                    (ts.in_flight === 1 ? '' : 's');
    if (!data.in_flight_molecules) return reactions + ' still running' + tasks;
    return '<strong>' + escHtml(data.in_flight_molecules) + '</strong> molecule(s) and ' + reactions +
           ' still running' + tasks;
}

async function loadProjectDetail(name, ui) {
    if (!name) return;
    currentProject = name;
    var gen = projectsCached.gen;
    try {
        var data = await apiJSON(ui ? 'Loading project…' : null, '/api/projects/' + projectPath(name));
        // Another project was picked meanwhile.
        if (currentProject !== name) return;

        document.getElementById('projectCards').style.display = 'grid';
        document.getElementById('projectExportSection').style.display = 'block';
        document.getElementById('projectExtendSection').style.display = 'block';
        document.getElementById('projectMoleculesSection').style.display = 'block';

        // ── Status banner: running / complete / complete_with_failures ──
        var banner  = document.getElementById('projectStatusBanner');
        var dot     = document.getElementById('psbDot');     // styled via parent class
        var text    = document.getElementById('psbText');
        var detail  = document.getElementById('psbDetail');
        banner.style.display = 'flex';
        banner.className = 'project-status-banner ' + (data.status || 'empty');
        var totalMols = data.total_molecules || 0;
        var doneMols  = data.completed_molecules || 0;
        if (data.status === 'running') {
            text.innerHTML = runningText(data);
            detail.textContent = doneMols + ' of ' + totalMols + ' complete';
        } else if (data.status === 'complete') {
            text.innerHTML = '<strong>All ' + escHtml(totalMols) + ' molecule(s) complete</strong> — every task ended successfully';
            detail.textContent = '';
        } else if (data.status === 'complete_with_failures') {
            text.innerHTML = '<strong>All ' + escHtml(totalMols) + ' molecule(s) complete</strong> — some tasks failed (see table below)';
            detail.textContent = '';
        } else {
            text.textContent = 'No molecules yet for this project';
            detail.textContent = '';
        }

        // Gate the project buttons. Archived projects have no source
        // files to export; protected projects are never deleted.
        // Tooltips explain why a button is off.
        var isArchived  = !!data.archived;
        var isProtected = !!data.protected;
        var exportBtn = document.getElementById('exportProjectBtn');
        var exportDeleteBtn = document.getElementById('exportDeleteBtn');
        var deleteBtn = document.getElementById('deleteProjectBtn');
        exportBtn.disabled = isArchived;
        exportDeleteBtn.disabled = isArchived || isProtected;
        deleteBtn.disabled = isProtected;
        var extendBtn = document.getElementById('extendBtn');
        extendArchived = isArchived;
        extendBtn.disabled = isArchived || !identityKnown;
        extendBtn.title = isArchived ? 'Project is archived — its calculation files are gone.' : '';
        exportBtn.title = isArchived ? 'Project is archived — source files are gone.' : '';
        exportDeleteBtn.title = isArchived  ? 'Project is already archived.'
                              : isProtected ? 'This project is protected and cannot be deleted.'
                                            : '';
        deleteBtn.title = isProtected ? 'This project is protected and cannot be deleted.' : '';
        if (isArchived) {
            // Override the running/complete banner with a single archived state.
            var banner = document.getElementById('projectStatusBanner');
            var text   = document.getElementById('psbText');
            banner.className = 'project-status-banner complete';
            text.innerHTML = '<strong>Archived</strong> — source files have been exported and removed from comp_data.';
            document.getElementById('psbDetail').textContent = '';
        }

        document.getElementById('pcMolecules').textContent = data.molecules.length;
        var sp = data.submission_progress || { started: 0, total: 0 };
        document.getElementById('pcSubmitted').textContent = sp.started + '/' + sp.total;
        var sr = data.success_rate || { successful_molecules: 0, total_molecules: 0 };
        document.getElementById('pcSuccess').textContent = sr.successful_molecules + '/' + sr.total_molecules;

        var meta = projectCache.find(function (p) { return p.name === name; }) || {};
        document.getElementById('pcTaskSucc').textContent = meta.tasks_successful != null ? meta.tasks_successful : '--';
        document.getElementById('pcTaskFail').textContent = meta.tasks_failed != null ? meta.tasks_failed : '--';

        var tbody = document.getElementById('projectMoleculesBody');
        if (!data.molecules || data.molecules.length === 0) {
            tbody.innerHTML = '<tr><td colspan="7" class="empty-state">No molecules yet for this project.</td></tr>';
        } else {
            tbody.innerHTML = data.molecules.map(function (m) {
                return '<tr>' +
                    '<td>' + escHtml(m.id) + '</td>' +
                    '<td class="smiles-cell" title="' + escHtml(m.smiles) + '">' + escHtml(m.smiles) + '</td>' +
                    '<td>' + escHtml(m.states) + '</td>' +
                    '<td>' + escHtml(m.tasks) + '</td>' +
                    '<td><span class="badge badge-successful">' + escHtml(m.successful) + '</span></td>' +
                    '<td>' + (m.failed > 0 ? '<span class="badge badge-failed">' + escHtml(m.failed) + '</span>' : '<span style="color:var(--text-muted);">' + escHtml(m.failed) + '</span>') + '</td>' +
                    '<td>' + fmtTime(m.created_at) + '</td>' +
                    '</tr>';
            }).join('');
        }
        projectShown = name;
        if (gen === projectsCached.gen) {
            projectsCached.summary = name;
            projectsCached.summaryAt = Date.now();
        }
    } catch (err) {
        if (currentProject !== name || (isAbort(err) && projectShown === name)) return;
        showProjectError(errHtml('Could not load ' + name + ': ', err));
    }
}

// A failed load: nothing of the last project stays, and its actions wait for a good load.
function showProjectError(html) {
    projectShown = null;
    ['projectCards', 'projectExtendSection', 'projectMoleculesSection'].forEach(function (id) {
        document.getElementById(id).style.display = 'none';
    });
    ['pcMolecules', 'pcSubmitted', 'pcSuccess', 'pcTaskSucc', 'pcTaskFail'].forEach(function (id) {
        document.getElementById(id).textContent = '--';
    });
    document.getElementById('projectMoleculesBody').innerHTML = '';
    document.getElementById('projectExportSection').style.display = 'block';
    ['exportProjectBtn', 'exportDeleteBtn', 'deleteProjectBtn'].forEach(function (id) {
        var btn = document.getElementById(id);
        btn.disabled = true;
        btn.title = 'The project did not load.';
    });
    var banner = document.getElementById('projectStatusBanner');
    banner.style.display = 'flex';
    banner.className = 'project-status-banner failed';
    document.getElementById('psbText').innerHTML = html;
    document.getElementById('psbDetail').textContent = '';
}

// Archive and export now run as durable background jobs: the POST
// returns 202 with a job, the work continues server-side even if this
// page is closed, and we poll /jobs for the outcome.

// POSTs *body* (none when undefined): {ok:true, project, job}, or {ok:false, status?, detail}.
async function startProjectJob(url, body, label) {
    var out;
    try { out = await sendJSON('POST', url, body, label || 'Starting the export…'); }
    catch (err) { return { ok: false, detail: 'Network error: ' + err.message }; }
    if (!out.status) return { ok: false, detail: out.data.detail };
    if (out.status !== 202 || !out.data.job) {
        return { ok: false, status: out.status, detail: detailText(out.data.detail) || ('HTTP ' + out.status) };
    }
    return { ok: true, project: out.data.project, job: out.data.job };
}

async function pollProjectJob(name, jobId, cbs) {
    // Polls until the job leaves `running`, then calls onSuccess/onError.
    while (true) {
        await new Promise(function (r) { setTimeout(r, 1500); });
        var data;
        try { data = await apiJSON(null, '/api/projects/' + projectPath(name) + '/jobs'); }
        catch (err) { cbs.onError('Error polling job: ' + err.message); return; }
        var job = (data.jobs || []).filter(function (j) { return j.id === jobId; })[0];
        if (!job) { cbs.onError('Job #' + jobId + ' disappeared.'); return; }
        if (job.status === 'running') { if (cbs.onRunning) cbs.onRunning(job); continue; }
        if (job.status === 'successful') { cbs.onSuccess(job); return; }
        cbs.onError(job.error || 'The job failed.');
        return;
    }
}

// ── Export dialog: "Export Project" and "Export and Delete" ─────

var exportDeletes = false;

function openExportModal(deletes) {
    if (!currentProject) return;
    exportDeletes = deletes;
    var stem = currentProject.split('/').pop();
    document.getElementById('exportModalTitle').textContent = deletes ? 'Export and delete project' : 'Export project';
    document.getElementById('exportProjectName').textContent = currentProject;
    document.getElementById('exportRootPath').textContent = '<export_data>/' + currentProject + '/';
    document.getElementById('exportStem').textContent = stem;
    document.getElementById('exportCompPath').textContent = '<comp_data>/mol_<id>/';
    document.getElementById('exportDeleteWarning').style.display = deletes ? 'block' : 'none';
    var btn = document.getElementById('exportConfirmBtn');
    btn.textContent = deletes ? 'Export and delete' : 'Export';
    btn.className = deletes ? 'btn btn-danger' : 'btn';
    btn.disabled = false;
    document.getElementById('exportConfirmHint').textContent = currentProject;
    document.getElementById('exportConfirmName').value = '';
    var fb = document.getElementById('exportModalFeedback');
    fb.textContent = '';
    fb.className = 'submit-feedback';
    document.getElementById('exportModal').style.display = 'flex';
}

function closeExportModal() {
    document.getElementById('exportModal').style.display = 'none';
}

async function runExport() {
    if (!currentProject) return;
    var deletes = exportDeletes;
    var allConf = document.getElementById('exportAll').checked;
    var keepGbw = document.getElementById('exportKeepGbw').checked;
    var fb = document.getElementById('exportModalFeedback');
    var btn = document.getElementById('exportConfirmBtn');
    var typed = document.getElementById('exportConfirmName').value;
    if (deletes && typed !== currentProject) {
        fb.textContent = 'Type the project name exactly to confirm.';
        fb.className = 'submit-feedback error';
        return;
    }
    fb.textContent = 'Starting…';
    fb.className = 'submit-feedback';
    btn.disabled = true;
    var base = '/api/projects/' + projectPath(currentProject);
    var started = deletes
        ? await startProjectJob(base + '/archive', { confirm: typed, all_conformers: allConf, keep_gbw: keepGbw })
        : await startProjectJob(base + '/export?format=files&all_conformers=' + allConf + '&keep_gbw=' + keepGbw);
    if (!started.ok) {
        fb.textContent = 'Error' + (started.status ? ' (HTTP ' + started.status + ')' : '') +
                         ': ' + started.detail;
        fb.className = 'submit-feedback error';
        btn.disabled = false;
        return;
    }
    // The button stays disabled until the background job finishes.
    await pollProjectJob(started.project, started.job.id, {
        onRunning: function () {
            fb.textContent = (deletes
                ? 'Exporting, then deleting… (waits for running jobs to finish first). '
                : 'Exporting… ') + '(job #' + started.job.id + ' running — safe to close this page)';
            fb.className = 'submit-feedback';
        },
        onSuccess: function (job) {
            invalidateProjects();
            var r = job.result || {};
            // A resumed archive exports only the rest; r.archived counts them all.
            var count = r.archived == null ? escHtml(r.molecules) + ' molecules'
                : escHtml(r.archived) + ' molecules archived' +
                  (r.archived !== r.molecules ? ' (' + escHtml(r.molecules) + ' this run)' : '');
            fb.innerHTML = (deletes ? 'Exported and deleted ' : 'Exported ') +
                '<strong>' + escHtml(started.project) + '</strong>: ' +
                count + ', ' + escHtml(r.files_copied) +
                ' files → <code>' + escHtml(r.root) + '</code>.';
            fb.className = 'submit-feedback success';
            btn.disabled = false;
            if (deletes) {
                // The project stays visible (marked archived) so its molecules can be browsed.
                setTimeout(function () { closeExportModal(); fetchProjects(); }, 1800);
            }
        },
        onError: function (e) {
            invalidateProjects();
            fb.textContent = 'Failed: ' + e;
            fb.className = 'submit-feedback error';
            btn.disabled = false;
        },
    });
}

(function () {
    function syncSelects(value) {
        ['projectSelect', 'projectSelectMols', 'projectSelectSA', 'projectSelectPP',
         'projectSelectMethods', 'projectSelectTS'].forEach(function (id) {
            var el = document.getElementById(id);
            if (el && el.value !== value) el.value = value;
        });
    }
    document.getElementById('projectSelect').addEventListener('change', function () {
        document.getElementById('projectSwitchNote').style.display = 'none';
        loadProjectDetail(this.value, true);
        syncSelects(this.value);
    });
    var alt = document.getElementById('projectSelectMols');
    if (alt) {
        alt.addEventListener('change', function () {
            currentProject = this.value;
            syncSelects(this.value);
            loadMoleculesPage();
        });
    }
    var altSA = document.getElementById('projectSelectSA');
    if (altSA) {
        altSA.addEventListener('change', function () {
            currentProject = this.value;
            syncSelects(this.value);
            loadStateAnalysisPage();
        });
    }
    var altPP = document.getElementById('projectSelectPP');
    if (altPP) {
        altPP.addEventListener('change', function () {
            currentProject = this.value;
            syncSelects(this.value);
            loadPhotophysicsPage();
        });
    }
    var altMT = document.getElementById('projectSelectMethods');
    if (altMT) {
        altMT.addEventListener('change', function () {
            currentProject = this.value;
            syncSelects(this.value);
            loadMethodsPage();
        });
    }
    var altTS = document.getElementById('projectSelectTS');
    if (altTS) {
        altTS.addEventListener('change', function () {
            currentProject = this.value;
            syncSelects(this.value);
            loadTransitionStatesPage();
        });
    }
    document.getElementById('exportProjectBtn').addEventListener('click', function () { openExportModal(false); });
    document.getElementById('exportDeleteBtn').addEventListener('click', function () { openExportModal(true); });
    document.getElementById('deleteProjectBtn').addEventListener('click', function () {
        if (!currentProject) return;
        // The Admin page's wipe: preview, typed-name confirmation, protected refusal.
        adminPrepareProjectWipe(currentProject, document.getElementById('projectExportRow'), fetchProjects);
    });
    document.getElementById('exportCancelBtn').addEventListener('click', closeExportModal);
    document.getElementById('exportConfirmBtn').addEventListener('click', runExport);
    // Click outside the modal to cancel.
    document.getElementById('exportModal').addEventListener('click', function (e) {
        if (e.target === this) closeExportModal();
    });
})();

// ── Project Overview > Molecules subpage ────────────────────────

// RDKit-JS (WASM, ~7 MB): pinned with SRI, loaded on the first structure drawn.
var RDKIT_BASE = 'https://unpkg.com/@rdkit/rdkit@2026.9.1/dist/';
var RDKIT_SRI = 'sha384-gBdna7fxxnpz64Sewln4eBm8+sAiS6ur6q7X0xEum//b7MzSjJGK3ENuAmuRL5Y3';
var _rdkit = null;
var _rdkitPromise = null;
// Cache SVGs per SMILES — the user often switches projects /
// pages and we'd otherwise re-render every structure each time.
var _svgCache = {};

function loadRDKit() {
    if (_rdkit) return Promise.resolve(_rdkit);
    if (!_rdkitPromise) {
        _rdkitPromise = new Promise(function (resolve, reject) {
            var s = document.createElement('script');
            s.src = RDKIT_BASE + 'RDKit_minimal.js';
            s.integrity = RDKIT_SRI;
            s.crossOrigin = 'anonymous';
            s.onload = function () {
                if (!window.initRDKitModule) { reject(new Error('RDKit.js did not initialise')); return; }
                window.initRDKitModule({ locateFile: function (f) { return RDKIT_BASE + f; } })
                    .then(function (mod) { _rdkit = mod; resolve(mod); }, reject);
            };
            s.onerror = function () { _rdkitPromise = null; reject(new Error('could not load RDKit.js')); };
            document.head.appendChild(s);
        });
    }
    return _rdkitPromise;
}

function _structFallback(container, msg, isError) {
    container.innerHTML =
        '<div style="color: ' + (isError ? '#ef4444' : '#6b7080') +
        '; font-size: 11px; line-height: 130px; text-align: center;">' +
        msg + '</div>';
}

function drawStructureInto(container, smiles) {
    if (!smiles) { _structFallback(container, '(no smiles)', true); return; }
    if (_svgCache[smiles]) { container.innerHTML = _svgCache[smiles]; return; }
    _structFallback(container, '(loading…)', false);
    loadRDKit().then(function (RDKit) {
        var mol = null;
        try {
            mol = RDKit.get_mol(smiles);
            if (!mol || !mol.is_valid()) {
                _structFallback(container, '(invalid)', true);
                return;
            }
            var svg = mol.get_svg_with_highlights(JSON.stringify({
                width: 180,
                height: 130,
                bondLineWidth: 1.0,
                // Keep a white background card so atom colours read
                // clearly against the dark dashboard.
                backgroundColour: [1.0, 1.0, 1.0, 1.0],
            }));
            _svgCache[smiles] = svg;
            container.innerHTML = svg;
        } catch (e) {
            console.warn('RDKit-JS render failed for', smiles, e);
            _structFallback(container, '(error)', true);
        } finally {
            if (mol) {
                try { mol.delete(); } catch (_) {}
            }
        }
    }).catch(function (err) {
        console.warn('RDKit-JS failed to initialize:', err);
        container.innerHTML = '<div title="RDKit.js did not load" style="color: #6b7080; font-size: 11px;'
            + ' padding: 6px; word-break: break-all;">' + escHtml(smiles) + '</div>';
    });
}

function statusCell(value) {
    // value: "successful" | "failed" | "pending" | "created" | null
    if (value === null || value === undefined) return '<span class="skipped" title="not requested">—</span>';
    if (value === 'successful') return '<span class="tick"     title="successful">✓</span>';
    if (value === 'failed')     return '<span class="cross"    title="failed">✗</span>';
    if (value === 'pending' || value === 'created')
        return '<span class="inflight" title="' + value + '">◷</span>';
    return '<span class="skipped" title="' + escHtml(value) + '">' + escHtml(value) + '</span>';
}

async function loadMoleculesPage() {
    var sel = document.getElementById('projectSelectMols');
    var name = sel ? sel.value : currentProject;
    var empty = document.getElementById('moleculesEmptyState');
    var wrap  = document.getElementById('moleculesTableWrapper');
    var tbody = document.getElementById('moleculesTableBody');
    if (!name) {
        empty.style.display = 'block';
        wrap.style.display = 'none';
        return;
    }
    empty.style.display = 'none';
    wrap.style.display = 'block';
    tbody.innerHTML = '<tr><td colspan="13" class="empty-state">Loading...</td></tr>';

    // Off for every project load; ticking fetches.
    document.getElementById('showEnergies').checked = false;
    document.getElementById('showDensities').checked = false;
    document.getElementById('showDownloads').checked = false;
    document.getElementById('spExtrasStatus').textContent = '';
    var token = ++molsRender.token;
    if (molsRender.observer) molsRender.observer.disconnect();
    molsRender.observer = null;
    molsSp = { project: name, energies: null, densities: null, energiesP: null, densitiesP: null };
    try {
        var data = await apiJSON('Loading molecules…', '/api/projects/' + projectPath(name) + '/molecules-detail');
    } catch (err) {
        if (token === molsRender.token) {
            tbody.innerHTML = '<tr><td colspan="13" class="empty-state">' + errHtml('Failed: ', err) + '</td></tr>';
        }
        return;
    }
    if (token !== molsRender.token) return;
    if (!data.molecules || data.molecules.length === 0) {
        tbody.innerHTML = '<tr><td colspan="13" class="empty-state">No molecules yet for this project.</td></tr>';
        return;
    }

    // Build the rowspan-merged HTML in one pass, one group of rows per molecule.
    var rows = [];
    var groups = [];
    data.molecules.forEach(function (m) {
        var groupStart = rows.length;
        // total conformer rows for this molecule (sum across states, at least 1 per state for a placeholder)
        var molRows = 0;
        m.states.forEach(function (s) { molRows += Math.max(1, s.conformers.length); });
        var molRendered = false;
        m.states.forEach(function (st) {
            var rowsForState = Math.max(1, st.conformers.length);
            if (st.conformers.length === 0) {
                // No optimisation tasks yet — render a single "no conformers" row with the confsearch status.
                var cells = [];
                if (!molRendered) {
                    cells.push('<td rowspan="' + molRows + '" class="mol-id">#' + escHtml(m.id) + '</td>');
                    cells.push('<td rowspan="' + molRows + '" class="mol-struct"><div class="struct" data-smiles="' + escHtml(m.smiles) + '"></div></td>');
                    cells.push('<td rowspan="' + molRows + '" class="mol-smiles" title="' + escHtml(m.smiles) + '">' + escHtml(m.smiles) + '</td>');
                    molRendered = true;
                }
                cells.push('<td rowspan="1" class="mol-state">' + escHtml(st.description) + '</td>');
                cells.push('<td class="mol-conf"><em style="color:var(--text-muted);">—</em></td>');
                // Show the confsearch status in the Opt column so the user sees something even before any opt task exists.
                cells.push('<td colspan="8" style="color:var(--text-muted); font-style:italic;">confsearch ' + (st.confsearch || 'not yet') + '</td>');
                rows.push('<tr class="' + (rows.length === 0 || cells.length > 5 ? 'mol-first' : '') + '">' + cells.join('') + '</tr>');
                return;
            }
            st.conformers.forEach(function (c, ci) {
                var cells = [];
                if (!molRendered) {
                    cells.push('<td rowspan="' + molRows + '" class="mol-id">#' + escHtml(m.id) + '</td>');
                    cells.push('<td rowspan="' + molRows + '" class="mol-struct"><div class="struct" data-smiles="' + escHtml(m.smiles) + '"></div></td>');
                    cells.push('<td rowspan="' + molRows + '" class="mol-smiles" title="' + escHtml(m.smiles) + '">' + escHtml(m.smiles) + '</td>');
                    molRendered = true;
                }
                if (ci === 0) {
                    cells.push('<td rowspan="' + rowsForState + '" class="mol-state" title="charge ' + st.charge + ' / mult ' + st.multiplicity + '">' + escHtml(st.description) + '</td>');
                }
                // Only successful optimisations carry a conformer number.
                var confNo = c.index == null ? '<em style="color:var(--text-muted);" title="only successful optimisations are numbered">—</em>' : escHtml(c.index);
                cells.push('<td class="mol-conf">' + confNo + brokenBadge(c.connectivity) + '</td>');
                cells.push('<td>' + statusCell(c.optimization) + spExtraSlot(c, 'optimization') + '</td>');
                cells.push('<td>' + statusCell(c.singlepoint) + spExtraSlot(c, 'singlepoint') + '</td>');
                cells.push('<td>' + statusCell(c.singlepoint_vert_ox) + spExtraSlot(c, 'singlepoint_vert_ox') + '</td>');
                cells.push('<td>' + statusCell(c.singlepoint_vert_red) + spExtraSlot(c, 'singlepoint_vert_red') + '</td>');
                cells.push('<td>' + statusCell(c.singlepoint_vert_spin_change) + spExtraSlot(c, 'singlepoint_vert_spin_change') + '</td>');
                cells.push('<td>' + statusCell(c.singlepoint_uvvis) + spExtraSlot(c, 'singlepoint_uvvis') + '</td>');
                cells.push('<td>' + statusCell(c.singlepoint_nmr) + spExtraSlot(c, 'singlepoint_nmr') + '</td>');
                cells.push('<td>' + statusCell(c.esd) + '</td>');
                var firstRowClass = (!molRendered ? '' : '') + (cells.some(function (c) { return c.indexOf('rowspan') !== -1 && c.indexOf('mol-id') !== -1; }) ? ' mol-first' : '');
                rows.push('<tr class="' + (firstRowClass.trim()) + '">' + cells.join('') + '</tr>');
            });
        });
        groups.push(rows.slice(groupStart).join(''));
    });
    tbody.innerHTML = '';
    // Structures are drawn when they scroll into view.
    if (window.IntersectionObserver) {
        molsRender.observer = new IntersectionObserver(function (entries, obs) {
            entries.forEach(function (e) {
                if (!e.isIntersecting) return;
                obs.unobserve(e.target);
                drawStructureInto(e.target, e.target.dataset.smiles);
            });
        }, { rootMargin: '300px' });
    }
    // The first chunk goes in now, the rest after this returns.
    appendMolChunks(tbody, groups, token, 0);
    applySpExtras();
}

// Rows go in MOLS_CHUNK molecules at a time, yielding to the event loop between chunks.
var MOLS_CHUNK = 50;
var molsRender = { token: 0, observer: null };

function appendMolChunks(tbody, groups, token, start) {
    if (token !== molsRender.token) return;
    var end = Math.min(start + MOLS_CHUNK, groups.length);
    var tmp = document.createElement('tbody');
    tmp.innerHTML = groups.slice(start, end).join('');
    var showE = document.getElementById('showEnergies').checked;
    var showD = document.getElementById('showDensities').checked;
    var showF = document.getElementById('showDownloads').checked;
    tmp.querySelectorAll('.sp-extra').forEach(function (div) {
        div.innerHTML = spExtraHtml(div.dataset.tid, div.dataset.type, showE, showD, showF);
    });
    var structs = tmp.querySelectorAll('div.struct');
    while (tmp.firstChild) tbody.appendChild(tmp.firstChild);
    structs.forEach(function (div) {
        if (molsRender.observer) molsRender.observer.observe(div);
        else drawStructureInto(div, div.dataset.smiles);
    });
    if (end < groups.length) setTimeout(function () { appendMolChunks(tbody, groups, token, end); }, 0);
}
