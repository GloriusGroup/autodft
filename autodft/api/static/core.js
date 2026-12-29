const POLL_INTERVAL = 5000;

// ── Helpers ──────────────────────────────────────────────────────

// Warning for an optimised geometry that lost bonds of its molecule (new jobs only).
function brokenBadge(check) {
    if (!check || check.ok) return '';
    return ' <span class="badge badge-failed" title="' + escHtml(check.detail) + '">⚠ bonds</span>';
}

function badge(value) {
    if (!value) return '<span class="badge badge-created">unknown</span>';
    return '<span class="badge badge-' + escHtml(value) + '">' + escHtml(value) + '</span>';
}

// A project is stored as "owner/project" but addressed in a URL as
// "owner:project": a percent-encoded slash is normalised back to a
// separator before routing, so encodeURIComponent alone is not
// enough to make the qualified name reach the handler.
function projectPath(name) {
    return encodeURIComponent(String(name).replace('/', ':'));
}

function escHtml(str) {
    if (str == null) return '';
    return String(str).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

// Escaped text whose Greek symbols (with what is glued to them: ΔG_r, ν‡) stay out of uppercase headers.
function symHtml(str) {
    return escHtml(str).replace(/[\u0370-\u03ff][\w\u0370-\u03ff‡⁻¹²³]*/g, '<span class="sym">$&</span>');
}

function fmtTime(iso) {
    if (!iso) return '-';
    try {
        var d = new Date(iso);
        return d.toLocaleString(undefined, {
            month: 'short', day: 'numeric',
            hour: '2-digit', minute: '2-digit', second: '2-digit'
        });
    } catch (_) { return iso; }
}

function setConnected(connected, reason) {
    var dot = document.getElementById('statusDot');
    var text = document.getElementById('statusText');
    text.title = reason || '';
    if (connected) {
        dot.className = 'status-dot';
        text.textContent = 'Connected';
    } else {
        dot.className = 'status-dot disconnected';
        text.textContent = 'Disconnected';
    }
}

// ── Loading overlay ──────────────────────────────────────────────
// Blocks the page during user-initiated loads only; polling and
// other timers call plain fetch and never show it.

var LOADING_DELAY_MS = 250;
var LOADING_HANG_MS = 60000;
// A body is parsed after a timer tick in Chrome: the next step of a chain needs a real margin.
var LOADING_GRACE_MS = 100;
var LOADING_ANIMALS = ['rabbit', 'hedgehog', 'orca'];
var STOPPED_WAITING = 'Stopped waiting. The server may still finish this; check before trying again.';
var loading = { active: false, gen: 0, entries: [], reqs: [], focus: null,
                showTimer: null, hangTimer: null, idleTimer: null };

function isAbort(err) {
    return !!err && err.name === 'AbortError';
}

function errText(prefix, err) {
    return isAbort(err) ? 'Cancelled.' : prefix + err.message;
}

var CANCELLED_HTML = '<a href="#" class="retry-link" data-retry="1">Cancelled — click to retry.</a>';

function errHtml(prefix, err) {
    return isAbort(err) ? CANCELLED_HTML : escHtml(prefix + err.message);
}

function ignoreAbort(err) {
    if (!isAbort(err)) throw err;
}

// After Cancel: what still says "Loading..." on the page offers a retry instead.
var LOADING_TEXT = /^(Loading\.\.\.|Computing analysis…|Reading spectra…|Reading methods…|Reading reactions…)$/;

function restoreLoadingSlots() {
    var option = false;
    document.querySelectorAll('.page.active .empty-state, .page.active .admin-summary, .page.active option')
        .forEach(function (el) {
            if (!LOADING_TEXT.test(el.textContent.trim())) return;
            if (el.tagName === 'OPTION') { el.textContent = 'Cancelled'; option = true; }
            else el.innerHTML = CANCELLED_HTML;
        });
    // A project select with nothing to pick: say so under the page header.
    var header = document.querySelector('.page.active .page-header');
    if (option && header && !document.querySelector('.page.active .cancelled-note')) {
        header.insertAdjacentHTML('afterend', '<div class="empty-state cancelled-note">' + CANCELLED_HTML + '</div>');
    }
}

function setPageInert(on) {
    ['.app', '.top-fabs'].forEach(function (sel) {
        var el = document.querySelector(sel);
        if (el) el.inert = on;
    });
}

function loadingRender() {
    if (!loading.active) return;
    var last = loading.entries[loading.entries.length - 1];
    if (last) document.getElementById('loadingLabel').textContent = last.label;
    // Determinate only while every open request has a known size.
    var open = loading.reqs.filter(function (r) { return !r.done; });
    var sized = loading.reqs.filter(function (r) { return r.total > 0; });
    var determinate = open.length > 0 && open.every(function (r) { return r.total > 0; });
    var done = 0, total = 0;
    sized.forEach(function (r) { done += Math.min(r.loaded, r.total); total += r.total; });
    var bar = document.getElementById('loadingBar');
    bar.classList.toggle('indeterminate', !determinate);
    document.getElementById('loadingFill').style.width = determinate ? (100 * done / total).toFixed(1) + '%' : '';
    if (determinate) bar.setAttribute('aria-valuenow', Math.round(100 * done / total));
    else bar.removeAttribute('aria-valuenow');
    document.getElementById('loadingHangText').textContent = open.some(function (r) { return r.mutating; })
        ? 'Still waiting… Cancel stops waiting; the server may still finish.'
        : 'Still loading…';
}

function loadingBegin(label) {
    var entry = { label: label };
    clearTimeout(loading.idleTimer);
    if (!loading.active) {
        loading.active = true;
        loading.focus = document.activeElement;
        document.getElementById('loadingCard').setAttribute('data-animal',
            LOADING_ANIMALS[Math.floor(Math.random() * LOADING_ANIMALS.length)]);
        document.getElementById('loadingOverlay').style.display = 'flex';
        setPageInert(true);
        loading.showTimer = setTimeout(function () {
            document.getElementById('loadingOverlay').classList.add('visible');
        }, LOADING_DELAY_MS);
        loading.hangTimer = setTimeout(function () {
            document.getElementById('loadingHang').style.display = 'flex';
            loadingRender();
        }, LOADING_HANG_MS);
    }
    loading.entries.push(entry);
    loadingRender();
    return function () {
        var i = loading.entries.indexOf(entry);
        if (i === -1) return;  // cleared by Cancel
        loading.entries.splice(i, 1);
        loadingRender();
        // Grace, so back-to-back requests keep one overlay.
        if (!loading.entries.length) loading.idleTimer = setTimeout(loadingReset, LOADING_GRACE_MS);
    };
}

function loadingReset() {
    clearTimeout(loading.showTimer);
    clearTimeout(loading.hangTimer);
    clearTimeout(loading.idleTimer);
    loading.active = false;
    loading.entries = [];
    loading.reqs = [];
    var overlay = document.getElementById('loadingOverlay');
    overlay.classList.remove('visible');
    overlay.style.display = 'none';
    document.getElementById('loadingHang').style.display = 'none';
    setPageInert(false);
    var focus = loading.focus;
    loading.focus = null;
    if (focus && focus.isConnected && focus !== document.body && focus.focus) focus.focus({ preventScroll: true });
}

// Navigation (also Back/Forward) retires the previous page's reads; actions run on.
function loadingRetireReads() {
    loading.gen++;
    loading.reqs.forEach(function (r) { if (!r.done && !r.mutating) r.ctl.abort(); });
}

function loadingCancel() {
    var reqs = loading.reqs;
    loading.gen++;
    loadingReset();
    reqs.forEach(function (r) { r.ctl.abort(); });
    // After the callers' catch blocks have run.
    setTimeout(restoreLoadingSlots, 0);
}

// The one fetch to the server; X-Requested-With is the server's CSRF check.
function apiFetch(url, opts) {
    opts = Object.assign({}, opts);
    var headers = new Headers(opts.headers || {});
    headers.set('X-Requested-With', 'autodft');
    opts.headers = headers;
    return fetch(url, opts);
}

// fetch under the overlay: abortable by Cancel, body streamed for the progress bar.
async function loadingFetch(label, url, opts) {
    var ctl = new AbortController();
    var req = { ctl: ctl, loaded: 0, total: 0, done: false,
                mutating: !!(opts && opts.method && opts.method !== 'GET') };
    loading.reqs.push(req);
    var end = loadingBegin(label);
    try {
        var resp = checkSession(await apiFetch(url, Object.assign({}, opts, { signal: ctl.signal })), true);
        if (!resp.body) return resp;
        // A compressed body streams more bytes than Content-Length says.
        if (!resp.headers.get('Content-Encoding')) req.total = parseInt(resp.headers.get('Content-Length'), 10) || 0;
        loadingRender();
        var reader = resp.body.getReader();
        var chunks = [];
        for (;;) {
            var step = await reader.read();
            if (step.done) break;
            chunks.push(step.value);
            req.loaded += step.value.length;
            loadingRender();
        }
        return new Response(new Blob(chunks), { status: resp.status, statusText: resp.statusText, headers: resp.headers });
    } catch (err) {
        if (!ctl.signal.aborted) throw err;
        var cancelled = new Error('Cancelled.');
        cancelled.name = 'AbortError';
        throw cancelled;
    } finally {
        req.done = true;
        end();
    }
}

// Plain fetch without a label: what polling and timers use.
function uiFetch(label, url, opts) {
    return label ? loadingFetch(label, url, opts) : apiFetch(url, opts).then(function (r) { return checkSession(r, false); });
}

// A lost session: a load the user started goes to the login page (the form saved first);
// polls and timers only offer the link, so nothing unsent is lost behind the user's back.
var signingIn = false, sessionExpired = false;
function checkSession(resp, userStarted) {
    if (resp.status !== 401) {
        // Signed in again (e.g. in another tab): reconnect and poll again.
        if (sessionExpired) {
            sessionExpired = false;
            setConnected(true);
            refreshAll();
        }
        return resp;
    }
    if (userStarted) toLogin();
    else if (!sessionExpired) {
        sessionExpired = true;
        setSessionExpired();
    }
    return resp;
}

function loginUrl() {
    return '/login?next=' + encodeURIComponent(location.pathname + location.hash);
}

function toLogin() {
    if (signingIn) return;
    signingIn = true;
    saveSubmitForm();
    location.assign(loginUrl());
}

function setSessionExpired() {
    setConnected(false, 'Your session has expired.');
    document.getElementById('statusText').innerHTML = 'Disconnected · <a href="' + escHtml(loginUrl())
        + '" data-signin="1">Session expired — sign in</a>';
}

// A reply's detail as text: FastAPI's 422 detail is a list of {msg}.
function detailText(detail) {
    if (Array.isArray(detail)) return detail.map(function (d) { return d.msg || JSON.stringify(d); }).join('; ');
    return detail != null && typeof detail !== 'string' ? JSON.stringify(detail) : detail;
}

function httpLabel(resp) {
    return 'HTTP ' + resp.status + (resp.statusText ? ' ' + resp.statusText : '');
}

// The detail of a non-JSON error body; a proxy's HTML page reads as its status line.
function plainDetail(resp, text) {
    var type = resp.headers && resp.headers.get && resp.headers.get('Content-Type') || '';
    return /text\/html/i.test(type) || /^\s*</.test(text) ? httpLabel(resp) : text.slice(0, 300);
}

// A failed reply as an Error carrying the server's detail.
async function apiError(resp) {
    var detail = null;
    try { detail = JSON.parse(await resp.text()).detail; } catch (_) {}
    var err = new Error(detailText(detail) || httpLabel(resp));
    err.status = resp.status;
    return err;
}

// Every API read: a non-OK or non-JSON reply throws with the server's detail.
async function apiJSON(label, url, opts) {
    return (await apiReply(label, url, opts)).data;
}

// apiJSON, keeping the reply's headers: {data, headers}.
async function apiReply(label, url, opts) {
    var resp = await uiFetch(label, url, opts);
    if (!resp.ok) throw await apiError(resp);
    var text = await resp.text();
    try { return { data: JSON.parse(text), headers: resp.headers }; }
    catch (_) {
        var err = new Error('The server sent no JSON (HTTP ' + resp.status + ').');
        err.status = resp.status;
        throw err;
    }
}

// A call whose failure is shown, not thrown: {ok, status, data}; a non-JSON body's text is data.detail.
// With a label it runs under the loading overlay. A cancelled read throws; a cancelled
// action comes back as not ok with status 0 and STOPPED_WAITING.
async function sendJSON(method, url, body, label) {
    var opts = { method: method, headers: { 'Accept': 'application/json' } };
    if (body !== undefined) {
        opts.headers['Content-Type'] = 'application/json';
        opts.body = JSON.stringify(body);
    }
    var resp;
    try { resp = await uiFetch(label, url, opts); }
    catch (err) {
        if (method === 'GET' || !isAbort(err)) throw err;
        return { ok: false, status: 0, data: { detail: STOPPED_WAITING } };
    }
    var text = await resp.text();
    var data; try { data = JSON.parse(text); } catch (_) { data = { detail: plainDetail(resp, text) }; }
    return { ok: resp.ok, status: resp.status, data: data };
}

// Keeps one overlay across a multi-step load; live() turns false after Cancel.
async function withLoading(label, fn) {
    var gen = loading.gen;
    var end = loadingBegin(label);
    try {
        return await fn(function () { return gen === loading.gen; });
    } finally {
        end();
    }
}

document.getElementById('loadingCancel').addEventListener('click', loadingCancel);
document.addEventListener('click', function (e) {
    if (!e.target.closest || !e.target.closest('[data-signin]')) return;
    e.preventDefault();
    toLogin();
});
document.addEventListener('click', function (e) {
    if (!e.target.closest || !e.target.closest('[data-retry]')) return;
    e.preventDefault();
    navigate();
});

// ── Sidebar hash routing ────────────────────────────────────────
// Routes:
//   #/submit
//   #/status
//   #/projects                  (alias for #/projects/summary)
//   #/projects/summary
//   #/projects/molecules
//   #/projects/state-analysis
//   #/projects/photophysics
//   #/projects/transition-states
//   #/projects/methods
//   #/headers
// Each route maps to a <section data-page="..."> and (optionally)
// a nav-item with matching data-route.

var ROUTES = [
    'submit', 'status',
    'projects.summary', 'projects.molecules', 'projects.state-analysis',
    'projects.photophysics', 'projects.transition-states', 'projects.methods',
    'headers', 'admin',
];

function normaliseRoute(raw) {
    // "" -> submit, "projects" -> projects.summary, "projects/molecules" -> projects.molecules
    raw = (raw || '').replace(/^\/+/, '').replace(/\/+$/, '');
    if (!raw) return 'submit';
    if (raw === 'projects') return 'projects.summary';
    var dotted = raw.replace(/\//g, '.');
    return ROUTES.indexOf(dotted) !== -1 ? dotted : 'submit';
}

function currentRoute() {
    var h = (location.hash || '').replace(/^#/, '');
    return normaliseRoute(h);
}

function activateRoute(route) {
    if (ROUTES.indexOf(route) === -1) route = 'submit';
    loadingRetireReads();
    // A hidden page keeps no 3D viewer animating.
    if (route !== 'projects.transition-states' && typeof tsStopViewers === 'function') tsStopViewers();
    document.querySelectorAll('.cancelled-note').forEach(function (el) { el.remove(); });
    document.querySelectorAll('.page').forEach(function (el) {
        el.classList.toggle('active', el.dataset.page === route);
    });
    // Highlight the matching nav item; the parent "projects" item is also active when on a subpage.
    document.querySelectorAll('.nav-item').forEach(function (el) {
        var r = el.dataset.route;
        var match = (r === route) || (r === 'projects' && route.indexOf('projects.') === 0);
        el.classList.toggle('active', match);
    });
    if (route === 'projects.summary')        withLoading('Loading projects…', function () { return ensureProjects(true, true); });
    if (route === 'projects.molecules')      loadProjectPage('Loading molecules…', loadMoleculesPage);
    if (route === 'projects.state-analysis') loadProjectPage('Computing state analysis…', loadStateAnalysisPage);
    if (route === 'projects.photophysics')   loadProjectPage('Reading spectra…', loadPhotophysicsPage);
    if (route === 'projects.transition-states') loadProjectPage('Reading reactions…', loadTransitionStatesPage);
    if (route === 'projects.methods')        loadProjectPage('Reading methods…', loadMethodsPage);
    if (route === 'status')                  fetchFailed(true).catch(function () {});  // the next poll reports it
    if (route === 'admin')                   reloadAdminPage();
}

function loadProjectPage(label, loader) {
    return withLoading(label, function (live) {
        return ensureProjects(true, false).then(function () { if (live()) return loader(); });
    }).catch(ignoreAbort);
}

window.addEventListener('hashchange', function () { navigate(); });
