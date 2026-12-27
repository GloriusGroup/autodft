// ── Refresh orchestration ────────────────────────────────────────

// One poll at a time: a slow reply delays the next tick instead of racing it.
var polling = null;

async function pollOnce() {
    if (signingIn || sessionExpired) return;
    var failed = (await Promise.allSettled([fetchOverview(), fetchQueue(), fetchJobs(), fetchFailed()]))
        .filter(function (r) { return r.status === 'rejected'; });
    if (sessionExpired) return;  // the sign-in link stays
    setConnected(!failed.length, failed.length ? failed[0].reason.message : '');
    if (!failed.length) document.getElementById('lastUpdated').textContent = new Date().toLocaleTimeString();
}

// Explicit refreshes queue behind a running poll; the timer skips its tick.
function refreshAll() {
    var run = (polling || Promise.resolve()).then(pollOnce, pollOnce);
    polling = run;
    run.finally(function () { if (polling === run) polling = null; }).catch(function () {});
    return run;
}

// A reply that hangs for POLL_MISSED_MAX ticks reads as Disconnected; one slow reply does not.
var POLL_MISSED_MAX = 3;
var pollMissed = 0;
function pollTick() {
    if (!polling) {
        pollMissed = 0;
        refreshAll();
    } else if (++pollMissed === POLL_MISSED_MAX && !sessionExpired) {
        setConnected(false, 'No reply for ' + POLL_MISSED_MAX * POLL_INTERVAL / 1000 + ' s.');
    }
}

// Manual refresh: covers global polling data AND whatever the
// currently active route renders (project detail, molecules grid,
// headers). Spinner stays on for the duration of the fetches.
async function refreshNow() {
    var fab = document.getElementById('refreshFab');
    if (fab.classList.contains('spinning')) return;  // already in flight
    fab.classList.add('spinning');
    try {
        invalidateProjects();
        await Promise.all([
            refreshAll(),
            fetchHeaders(),
            Promise.resolve(navigate()),
        ]);
    } finally {
        fab.classList.remove('spinning');
    }
}
document.getElementById('refreshFab').addEventListener('click', refreshNow);

// Theme toggle — flips data-theme on <html> and persists the choice.
// The inline script in <body> applies the saved theme before paint;
// this block keeps the button icon + tooltip in sync.
(function () {
    var btn = document.getElementById('themeFab');
    if (!btn) return;
    function syncIcon(theme) {
        btn.innerHTML = theme === 'light' ? '&#x263C;' : '&#x263D;';  // sun in light mode, moon in dark
        btn.title = 'Switch to ' + (theme === 'light' ? 'dark' : 'light') + ' theme';
    }
    btn.addEventListener('click', function () {
        var cur = document.documentElement.getAttribute('data-theme') || 'dark';
        var next = cur === 'light' ? 'dark' : 'light';
        document.documentElement.setAttribute('data-theme', next);
        try { localStorage.setItem('autodft_theme', next); } catch (_) {}
        syncIcon(next);
    });
    syncIcon(document.documentElement.getAttribute('data-theme') || 'dark');
})();

// Who is signed in. Everything user-facing keys off this: the
// admin section is not rendered at all for a normal user, and the
// author field is the signed-in username and never editable, admin
// included -- a provenance label anyone may set is not provenance.
// The server enforces both regardless; this only stops the UI
// offering what it would refuse.
var ME = { username: '', is_admin: false, projects: [] };

// Until whoami answers: admin-only sections hidden, Submit and Extend off.
var IDENTITY_GATED = ['adminUsersSection', 'adminResetSection', 'adminBreakerSection', 'adminHoldSection',
                      'newHeaderBtn', 'headerEditor', 'priorityGroup'];
var IDENTITY_RETRY_MS = 5000;
var identityKnown = false, identityFailed = false, identityRetry = null;
var submitInvalid = false, extendArchived = false;

function setIdentityKnown(known) {
    identityKnown = known;
    IDENTITY_GATED.forEach(function (id) {
        var el = document.getElementById(id);
        if (el) { el.style.display = known ? '' : 'none'; }
    });
    document.getElementById('submitBtn').disabled = submitInvalid || !known;
    document.getElementById('extendBtn').disabled = extendArchived || !known;
}
setIdentityKnown(false);

// quiet: a retry, with no overlay.
async function loadIdentity(quiet) {
    var out;
    try { out = await adminJSON('GET', '/api/whoami', undefined, quiet ? undefined : 'Connecting…'); }
    catch (err) {
        if (isAbort(err)) { throw err; }
        out = { ok: false, status: 0, data: { detail: err.message } };
    }
    if (out.status === 401) { return; }
    var signed = document.getElementById('identitySigned');
    var failure = document.getElementById('identityError');
    if (!out.ok) {
        var why = detailText(out.data && out.data.detail);
        failure.textContent = 'Could not check your account' + (out.status ? ' (' + out.status + ')' : '')
            + (why ? ': ' + why : '');
        failure.style.display = '';
        signed.style.display = 'none';
        identityFailed = true;
        clearTimeout(identityRetry);
        identityRetry = setTimeout(function () { loadIdentity(true).catch(function () {}); }, IDENTITY_RETRY_MS);
        return;
    }
    failure.style.display = 'none';
    signed.style.display = '';
    ME = out.data;
    var name = document.getElementById('identityName');
    if (name) { name.textContent = ME.username + (ME.is_admin ? ' (admin)' : ''); }

    var author = document.getElementById('author');
    if (author) {
        author.value = ME.username;
        author.readOnly = true;
        author.style.opacity = '0.6';
        author.title = 'Submissions are recorded under your username.';
    }
    // The Admin page stays reachable: a user may wipe their own
    // projects and calculations there. Only the sections that act
    // on everyone's data are removed -- the server refuses them
    // regardless, this stops the page offering them.
    if (!ME.is_admin) {
        IDENTITY_GATED.forEach(function (id) {
            var el = document.getElementById(id);
            if (el) { el.remove(); }
        });
        var heading = document.getElementById('adminPageSubtitle');
        if (heading) {
            heading.textContent = 'Permanently remove your own calculations '
                + 'and their files. Every action shows what it will delete '
                + 'first and requires the exact name typed back. None of it '
                + 'can be undone.';
        }
    }
    setIdentityKnown(true);
    // Headers may have rendered before whoami answered.
    renderHeadersList();
    if (identityFailed) {
        identityFailed = false;
        activateRoute(currentRoute());
    }
}

// Initial load
// Routed once, after whoami (the Admin page depends on it); the overlay covers the wait.
// 'pending' while whoami runs, 'cancelled' after Cancel, then 'done'.
var identityState = 'pending';
// Resolves once whoami has answered; its routing would abort a restore's reads.
var identityReady, identityDone = new Promise(function (resolve) { identityReady = resolve; });

// Navigation and retry: waits for a running whoami (it routes to the hash when it ends), asks again after a Cancel.
function navigate() {
    if (identityState === 'pending') return;
    if (identityState === 'cancelled') return startUp();
    activateRoute(currentRoute());
}

// Cancel aborts whoami and leaves a retry link instead of a blank page.
function startUp() {
    identityState = 'pending';
    document.querySelectorAll('.cancelled-note').forEach(function (el) { el.remove(); });
    withLoading('Connecting…', function () { return loadIdentity(); }).then(function () {
        identityState = 'done';
    }, function (err) {
        identityState = isAbort(err) ? 'cancelled' : 'done';
    }).then(function () {
        if (identityState === 'done') {
            activateRoute(currentRoute());
            identityReady();
            return;
        }
        document.querySelector('.container').insertAdjacentHTML('afterbegin',
            '<div class="empty-state cancelled-note">' + CANCELLED_HTML + '</div>');
    });
}
startUp();
Promise.all([identityDone, fetchHeaders(), fetchAdvancedDefaults()]).then(restoreSubmitForm).catch(function () {});
refreshAll();

// Poll every 5 seconds
setInterval(pollTick, POLL_INTERVAL);
