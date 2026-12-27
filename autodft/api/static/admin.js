// ── Admin page ───────────────────────────────────────────────────
// Every destructive action is two steps: fetch a preview of exactly
// what would be deleted, then require the user to type the project
// name / SMILES back before the wipe call is made. The preview is a
// GET and deletes nothing, so it is safe to render on page load.

function adminEscape(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) {
        return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
}

// With a label the call runs under the loading overlay. A cancelled
// read throws; a cancelled action comes back as not ok.
async function adminJSON(method, url, body, label) {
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

function adminRowsLine(rows) {
    return Object.keys(rows).map(function (k) {
        return rows[k] + ' ' + k.replace(/_/g, ' ');
    }).join(', ');
}

// A wipe preview measures files under a time budget, because on the
// network mount an unbounded walk is minutes long and this dialog
// has to open now. When the budget ran out the figure is a floor,
// and saying so beats under-reporting what is about to be deleted.
function atLeast(files) {
    return files.measured_completely === false ? 'at least ' : '';
}

// A project wipe and a database reset return once the rows are gone
// and the directories are renamed aside; the unlinking runs on the
// controller in the background and takes minutes on the network
// mount. Report that, then follow it to completion -- until it
// finishes, another wipe is refused with 409.
function removalLine(data) {
    var r = data.file_removal;
    return r ? r.message : 'Freed ' + data.freed_human + '.';
}

var removalTimer = null;

async function refreshRemovalBanner() {
    var section = document.getElementById('adminRemovalSection');
    var box = document.getElementById('adminRemovalStatus');
    var out = await adminJSON('GET', '/api/wipe-status');
    var running = out.ok && out.data.running;
    section.style.display = running ? '' : 'none';
    if (removalTimer) { clearTimeout(removalTimer); removalTimer = null; }
    if (!running) { return; }
    var r = out.data.file_removal;
    box.textContent = out.data.operation
        + (r ? ' — ' + r.dirs_removed + ' of ' + r.dirs_total
               + ' tree(s) deleted, ' + r.freed_human + ' freed' : '');
    removalTimer = setTimeout(refreshRemovalBanner, 5000);
}

// A key exists in exactly one place after this returns: the
// screen. Make that impossible to miss rather than logging it to a
// toast that disappears in two seconds.
function showNewKey(box, data) {
    box.innerHTML = '<div class="admin-summary" style="margin-top:10px;">'
        + '<strong>API key for ' + escHtml(data.username) + '</strong><br>'
        + '<code style="user-select:all; font-size:0.95rem;">'
        + escHtml(data.api_key) + '</code><br>'
        + '<span style="color:var(--text-muted);">Copy it now. It is stored '
        + 'only as a hash and cannot be shown again &mdash; if it is lost, '
        + 'rotate it.</span></div>';
}

async function loadUsers(ui) {
    var list = document.getElementById('adminUserList');
    if (!list) { return; }
    var out;
    try { out = await adminJSON('GET', '/api/admin/users', undefined, ui ? 'Loading users…' : null); }
    catch (err) { ignoreAbort(err); return; }
    if (!out.ok) {
        list.innerHTML = '<div class="empty-state">Could not load users.</div>';
        return;
    }
    if (!out.data.length) {
        list.innerHTML = '<div class="empty-state">No users yet.</div>';
        return;
    }
    list.innerHTML = out.data.map(function (u) {
        return '<div class="admin-row" data-user="' + escHtml(u.username) + '">'
            + '<div><strong>' + escHtml(u.username) + '</strong>'
            + (u.role === 'admin' ? ' <span style="color:var(--accent);">admin</span>' : '')
            + (u.active ? '' : ' <span style="color:var(--red);">inactive</span>')
            + '<br><span style="color:var(--text-muted);">'
            + escHtml(u.api_key_prefix) + '&hellip; &middot; '
            + u.projects.length + ' project(s) &middot; '
            + u.molecules + ' molecule(s)</span></div>'
            + '<div><button type="button" class="btn adm-rotate">Rotate key</button> '
            + '<button type="button" class="btn adm-toggle">'
            + (u.active ? 'Deactivate' : 'Reactivate') + '</button></div>'
            + '<div class="adm-userkey"></div></div>';
    }).join('');

    list.querySelectorAll('.adm-rotate').forEach(function (btn) {
        btn.addEventListener('click', async function () {
            var row = btn.closest('.admin-row');
            var name = row.getAttribute('data-user');
            if (!confirm('Rotate the key for ' + name + '? Their current key '
                         + 'stops working immediately and they are signed out.')) { return; }
            var out = await adminJSON('POST', '/api/admin/users/'
                + encodeURIComponent(name) + '/rotate-key', undefined, 'Rotating key…');
            if (out.ok) { showNewKey(row.querySelector('.adm-userkey'), out.data); }
            else { row.querySelector('.adm-userkey').textContent = out.data.detail || ('HTTP ' + out.status); }
        });
    });
    list.querySelectorAll('.adm-toggle').forEach(function (btn) {
        btn.addEventListener('click', async function () {
            var row = btn.closest('.admin-row');
            var name = row.getAttribute('data-user');
            var activate = btn.textContent.trim() === 'Reactivate';
            if (!activate && !confirm('Deactivate ' + name + '? Their key stops working '
                                      + 'and they are signed out at once.')) { return; }
            var out = await adminJSON('POST', '/api/admin/users/'
                + encodeURIComponent(name), { active: activate },
                activate ? 'Reactivating user…' : 'Deactivating user…');
            if (!out.ok) { row.querySelector('.adm-userkey').textContent = out.data.detail || ('HTTP ' + out.status); return; }
            loadUsers(true);
        });
    });
}

(function () {
    var btn = document.getElementById('adminCreateUser');
    if (!btn) { return; }
    btn.addEventListener('click', async function () {
        var feedback = document.getElementById('adminUserFeedback');
        var name = document.getElementById('newUserName').value.trim();
        if (!name) {
            feedback.textContent = 'Enter a username.';
            feedback.className = 'submit-feedback error';
            return;
        }
        var out = await adminJSON('POST', '/api/admin/users', {
            username: name,
            display_name: document.getElementById('newUserDisplay').value.trim(),
            role: document.getElementById('newUserRole').value,
        }, 'Creating user…');
        if (!out.ok) {
            feedback.textContent = out.data.detail || ('HTTP ' + out.status);
            feedback.className = 'submit-feedback error';
            return;
        }
        feedback.className = 'submit-feedback success';
        feedback.textContent = 'Created ' + out.data.username + '.';
        showNewKey(feedback, out.data);
        document.getElementById('newUserName').value = '';
        document.getElementById('newUserDisplay').value = '';
        loadUsers(true);
    });
})();

// ui: under the loading overlay (navigation and button actions, not timers).
async function loadAdminPage(ui) {
    var label = ui ? 'Loading admin page…' : null;
    refreshRemovalBanner();

    // --- project list -------------------------------------------
    var list = document.getElementById('adminProjectList');
    list.innerHTML = '<div class="empty-state">Loading...</div>';
    var res = await adminJSON('GET', '/api/projects', undefined, label);
    if (!res.ok) {
        list.innerHTML = '<div class="empty-state">Could not load projects.</div>';
    } else if (!res.data.length) {
        list.innerHTML = '<div class="empty-state">No projects yet.</div>';
    } else {
        list.innerHTML = '';
        res.data.forEach(function (p) {
            var row = document.createElement('div');
            row.className = 'admin-row';
            var protectedNote = p.protected
                ? '<span class="admin-meta">protected &mdash; cannot be wiped</span>'
                : '<span class="admin-meta">' + p.molecules + ' molecules, '
                  + p.tasks_total + ' tasks</span>';
            row.innerHTML =
                '<span class="admin-name">' + adminEscape(p.name) + '</span>' + protectedNote;
            if (!p.protected) {
                var btn = document.createElement('button');
                btn.type = 'button';
                btn.className = 'btn btn-danger';
                btn.textContent = 'Wipe';
                btn.addEventListener('click', function () { adminPrepareProjectWipe(p.name, row); });
                row.appendChild(btn);
            }
            list.appendChild(row);
        });
    }

    // The other admin-only panels are removed from the DOM for a user, so
    // do not fetch what they cannot see: the server answers 403 and
    // the console fills with errors that look like a broken page.
    if (!ME.is_admin) { return; }

    loadUsers(ui);

    // --- circuit breaker ----------------------------------------
    var breakerBox = document.getElementById('adminBreakerStatus');
    var breakerOwners = document.getElementById('adminBreakerOwners');
    var b = await adminJSON('GET', '/api/admin/circuit-breaker', undefined, label);
    if (!b.ok) {
        breakerBox.textContent = 'Could not read breaker status.';
    } else {
        var d = b.data;
        var halted = d.owners.filter(function (o) { return o.tripped; }).length;
        breakerBox.textContent =
            (d.tripped ? 'TRIPPED for ' + halted + ' owner(s) — their submissions halted\n'
                       : 'OK — submissions running\n')
            + 'threshold: ' + (d.threshold * 100).toFixed(0) + '% of an owner\'s last ' + d.window
            + (d.owners.length ? '' : '\nno owner has recent failures');
        breakerOwners.innerHTML = breakerRows(d);
        breakerOwners.querySelectorAll('.adm-breaker-reset').forEach(function (btn) {
            btn.addEventListener('click', function () {
                resetBreaker(btn.closest('.admin-row').getAttribute('data-owner'), btn);
            });
        });
        document.getElementById('adminBreakerSection').style.borderLeft =
            d.tripped ? '3px solid var(--red)' : '';
    }

    // --- submission hold ----------------------------------------
    var holdBox = document.getElementById('adminHoldStatus');
    var holdBtn = document.getElementById('adminHoldToggle');
    var h = await adminJSON('GET', '/api/admin/submission-hold', undefined, label);
    if (!h.ok) {
        holdBox.textContent = 'Could not read hold status.';
    } else {
        var s = h.data.state || {};
        holdBox.textContent = h.data.held
            ? 'HELD — no new jobs are submitted\n'
              + 'since  : ' + (s.held_at || '?') + '\n'
              + 'by     : ' + (s.held_by || '?')
              + (s.reason ? '\nreason : ' + s.reason : '')
            : 'OK — submissions running';
        holdBtn.dataset.held = h.data.held ? '1' : '';
        holdBtn.textContent = h.data.held ? 'Release hold and resume submissions' : 'Hold submissions';
        holdBtn.className = h.data.held ? 'btn' : 'btn btn-danger';
        document.getElementById('adminHoldReason').style.display = h.data.held ? 'none' : '';
        document.getElementById('adminHoldSection').style.borderLeft =
            h.data.held ? '3px solid var(--red)' : '';
    }

    // --- reset summary ------------------------------------------
    // Rows and project names only: this is a handful of COUNTs and
    // returns in milliseconds. Disk usage is the button below.
    var summary = document.getElementById('adminResetSummary');
    var r = await adminJSON('GET', '/api/admin/reset-preview', undefined, label);
    if (!r.ok) {
        summary.textContent = 'Could not load database summary.';
    } else {
        var d = r.data;
        summary.textContent =
            'projects : ' + (d.projects.join(', ') || '(none)') + '\n'
            + 'rows     : ' + adminRowsLine(d.rows);
    }

    // Show a measurement taken earlier in this session, but never
    // start one: arriving on this page must stay cheap.
    var cached = await adminJSON('GET', '/api/admin/disk-usage', undefined, label);
    if (cached.ok && cached.data.usage) { adminRenderUsage(cached.data.usage); }
}

function reloadAdminPage() {
    return withLoading('Loading admin page…', function () { return loadAdminPage(true); }).catch(ignoreAbort);
}

// --- disk usage, on demand ---------------------------------------
// The walk runs on a thread in the controller; this polls it. A
// click while one is already running just re-attaches to it.
var adminUsageTimer = null;

function adminRenderUsage(u) {
    var out = document.getElementById('adminUsageOut');
    var btn = document.getElementById('adminUsageBtn');
    if (!u) { out.textContent = 'not measured'; return; }

    if (u.state === 'running') {
        var progress = u.dirs_total
            ? ' — ' + u.dirs_done + ' / ' + u.dirs_total + ' directories'
            : '';
        out.textContent = 'measuring' + progress
            + ' (' + u.elapsed_seconds + 's, ' + u.total_human + ' so far)';
        btn.disabled = true;
        if (!adminUsageTimer) { adminUsageTimer = setInterval(adminPollUsage, 2000); }
        return;
    }

    btn.disabled = false;
    if (adminUsageTimer) { clearInterval(adminUsageTimer); adminUsageTimer = null; }

    if (u.state === 'failed') {
        out.textContent = 'measurement failed: ' + (u.error || 'unknown error');
        return;
    }
    out.textContent =
        'raw data ' + u.comp_data_human + ' + exports ' + u.export_human
        + ' = ' + u.total_human + '  (' + u.files + ' files, '
        + u.elapsed_seconds + 's'
        + (u.measured_at ? ', at ' + new Date(u.measured_at).toLocaleTimeString() : '')
        + ')';
}

async function adminPollUsage() {
    var res = await adminJSON('GET', '/api/admin/disk-usage');
    if (res.ok) { adminRenderUsage(res.data.usage); }
}

async function adminStartUsage() {
    document.getElementById('adminUsageOut').textContent = 'starting...';
    var res = await adminJSON('POST', '/api/admin/disk-usage', undefined, 'Starting disk usage…');
    if (!res.ok) {
        document.getElementById('adminUsageOut').textContent =
            'Could not start: ' + (res.data.detail || res.status);
        return;
    }
    adminRenderUsage(res.data.usage);
}

// Exports are listed only when "Also delete exported data" is ticked.
function projectWipeSummary(name, p, withExports) {
    return 'This permanently deletes from <strong>' + adminEscape(name) + '</strong>:\n'
        + '  ' + adminRowsLine(p.rows) + '\n'
        + '  raw data   ' + atLeast(p.files) + p.files.comp_data_human
        + ' in ' + p.files.comp_data_dirs + ' directories\n'
        + (withExports ? '  exports    ' + p.files.export_human + '\n' : '')
        + '  total      ' + atLeast(p.files)
        + (withExports ? p.files.total_human : p.files.comp_data_human);
}

async function adminPrepareProjectWipe(name, row, onDone) {
    var existing = row.parentNode.querySelector('.admin-confirm');
    if (existing) existing.remove();

    var res;
    try { res = await adminJSON('GET', '/api/projects/' + projectPath(name) + '/wipe-preview', undefined, 'Measuring what a wipe deletes…'); }
    catch (err) { ignoreAbort(err); return; }
    if (!res.ok) { alert('Could not load preview: ' + (res.data.detail || res.status)); return; }
    var p = res.data;

    var box = document.createElement('div');
    box.className = 'admin-confirm';
    box.innerHTML =
        '<div class="admin-summary">' + projectWipeSummary(name, p, false) + '</div>'
        + '<label class="admin-check"><input type="checkbox" class="adm-exports"> '
        + 'Also delete exported data</label>'
        + '<div class="form-row" style="margin-top:10px;">'
        + '<input type="text" class="adm-confirm" placeholder="Type the project name: ' + adminEscape(name) + '" style="max-width:280px;">'
        + '<button type="button" class="btn btn-danger adm-go">Wipe permanently</button>'
        + '<button type="button" class="btn adm-cancel">Cancel</button>'
        + '</div>'
        + '<div class="submit-feedback adm-feedback"></div>';
    row.parentNode.insertBefore(box, row.nextSibling);

    box.querySelector('.adm-exports').addEventListener('change', function () {
        box.querySelector('.admin-summary').innerHTML = projectWipeSummary(name, p, this.checked);
    });
    box.querySelector('.adm-cancel').addEventListener('click', function () { box.remove(); });
    box.querySelector('.adm-go').addEventListener('click', async function () {
        var feedback = box.querySelector('.adm-feedback');
        var typed = box.querySelector('.adm-confirm').value;
        if (typed !== name) {
            feedback.textContent = 'Type the project name exactly to confirm.';
            feedback.className = 'submit-feedback error adm-feedback';
            return;
        }
        this.disabled = true;
        feedback.textContent = 'Wiping...';
        feedback.className = 'submit-feedback adm-feedback';
        var out = await adminJSON('POST', '/api/projects/' + projectPath(name) + '/wipe', {
            confirm: typed,
            delete_exports: box.querySelector('.adm-exports').checked,
        }, 'Wiping ' + name + '…');
        invalidateProjects();
        if (!out.ok) {
            feedback.textContent = out.data.detail || ('HTTP ' + out.status);
            feedback.className = 'submit-feedback error adm-feedback';
            this.disabled = false;
            return;
        }
        feedback.textContent = 'Wiped ' + adminRowsLine(out.data.rows)
            + '. ' + removalLine(out.data);
        feedback.className = 'submit-feedback success adm-feedback';
        setTimeout(function () {
            box.remove();
            if (onDone) { onDone(); } else { loadAdminPage(); fetchProjects(); }
        }, 1800);
    });
}

document.getElementById('adminUsageBtn').addEventListener('click', adminStartUsage);

// One row per owner with recent failures; a tripped one gets a reset button.
function breakerRows(d) {
    return d.owners.map(function (o) {
        return '<div class="admin-row" data-owner="' + adminEscape(o.owner) + '">'
            + '<div class="admin-name">' + adminEscape(o.owner)
            + (o.tripped ? ' <span style="color:var(--red);">tripped</span>' : '') + '</div>'
            + '<div class="admin-meta">' + o.recent_failed + ' of ' + o.recent_judged
            + ' judged tasks failed (' + (o.recent_failure_ratio * 100).toFixed(0) + '%)'
            + (o.tripped && o.state && o.state.tripped_at
               ? ' &middot; tripped ' + adminEscape(o.state.tripped_at) : '')
            + '</div>'
            + (o.tripped ? '<div><button type="button" class="btn btn-danger adm-breaker-reset">'
               + 'Reset and resume their submissions</button></div>' : '')
            + '</div>';
    }).join('');
}

async function resetBreaker(owner, btn) {
    var feedback = document.getElementById('adminBreakerFeedback');
    btn.disabled = true;
    var out = await adminJSON('POST', '/api/admin/circuit-breaker/reset', { owner: owner },
                              'Resetting the breaker…');
    btn.disabled = false;
    if (!out.ok) {
        feedback.textContent = out.data.detail || ('HTTP ' + out.status);
        feedback.className = 'submit-feedback error';
        return;
    }
    feedback.textContent = 'Breaker reset for ' + owner + '. Their submissions resume on the next tick.';
    feedback.className = 'submit-feedback success';
    reloadAdminPage();
}

document.getElementById('adminHoldToggle').addEventListener('click', async function () {
    var feedback = document.getElementById('adminHoldFeedback');
    var held = !!this.dataset.held;
    this.disabled = true;
    var out = held
        ? await adminJSON('POST', '/api/admin/submission-hold/release', undefined, 'Releasing the hold…')
        : await adminJSON('POST', '/api/admin/submission-hold',
                          { reason: document.getElementById('adminHoldReason').value }, 'Holding submissions…');
    this.disabled = false;
    if (!out.ok) {
        feedback.textContent = out.data.detail || ('HTTP ' + out.status);
        feedback.className = 'submit-feedback error';
        return;
    }
    feedback.textContent = held
        ? 'Hold released. Submissions resume on the next tick.'
        : 'Submissions held from the next tick on.';
    feedback.className = 'submit-feedback success';
    reloadAdminPage();
});

document.getElementById('adminMoleculeLookup').addEventListener('click', async function () {
    var target = document.getElementById('adminMoleculeResult');
    var id = parseInt(document.getElementById('adminMoleculeId').value, 10);
    if (!Number.isFinite(id)) {
        target.innerHTML = '<div class="submit-feedback error">Enter a molecule ID.</div>';
        return;
    }
    var res;
    try { res = await adminJSON('GET', '/api/molecules/' + id + '/wipe-preview', undefined, 'Measuring what a wipe deletes…'); }
    catch (err) { ignoreAbort(err); return; }
    if (!res.ok) {
        target.innerHTML = '<div class="submit-feedback error">'
            + adminEscape(res.data.detail || ('HTTP ' + res.status)) + '</div>';
        return;
    }
    var p = res.data;
    target.innerHTML =
        '<div class="admin-confirm">'
        + '<div class="admin-summary">'
        + 'molecule #' + p.molecule_id + '  ' + adminEscape(p.smiles) + '\n'
        + 'project  : ' + adminEscape(p.project) + '\n'
        + 'rows     : ' + adminRowsLine(p.rows) + '\n'
        + 'raw data : ' + atLeast(p.files) + p.files.human
        + '</div>'
        + '<div class="form-row" style="margin-top:10px;">'
        + '<input type="text" id="adminMolConfirm" placeholder="Type the SMILES to confirm" style="max-width:320px;">'
        + '<button type="button" class="btn btn-danger" id="adminMolGo">Wipe permanently</button>'
        + '</div>'
        + '<div class="submit-feedback" id="adminMolFeedback"></div>'
        + '</div>';

    document.getElementById('adminMolGo').addEventListener('click', async function () {
        var feedback = document.getElementById('adminMolFeedback');
        var typed = document.getElementById('adminMolConfirm').value;
        if (typed !== p.smiles) {
            feedback.textContent = 'Type the SMILES exactly to confirm.';
            feedback.className = 'submit-feedback error';
            return;
        }
        this.disabled = true;
        var out = await adminJSON('POST', '/api/molecules/' + p.molecule_id + '/wipe',
                                  { confirm: typed }, 'Wiping molecule #' + p.molecule_id + '…');
        invalidateProjects();
        if (!out.ok) {
            feedback.textContent = out.data.detail || ('HTTP ' + out.status);
            feedback.className = 'submit-feedback error';
            this.disabled = false;
            return;
        }
        feedback.textContent = 'Wiped molecule #' + out.data.molecule_id
            + ', freed ' + out.data.freed_human + '.';
        feedback.className = 'submit-feedback success';
        reloadAdminPage();
    });
});

document.getElementById('adminResetBtn').addEventListener('click', async function () {
    var feedback = document.getElementById('adminResetFeedback');
    var typed = document.getElementById('adminResetConfirm').value;
    if (typed !== 'RESET THE DATABASE') {
        feedback.textContent = 'Type RESET THE DATABASE exactly to confirm.';
        feedback.className = 'submit-feedback error';
        return;
    }
    this.disabled = true;
    feedback.textContent = 'Resetting...';
    feedback.className = 'submit-feedback';
    var out = await adminJSON('POST', '/api/admin/reset-database', {
        confirm: typed,
        delete_files: document.getElementById('adminResetFiles').checked,
        keep_headers: document.getElementById('adminKeepHeaders').checked,
    }, 'Resetting the database…');
    invalidateProjects();
    this.disabled = false;
    if (!out.ok) {
        feedback.textContent = out.data.detail || ('HTTP ' + out.status);
        feedback.className = 'submit-feedback error';
        return;
    }
    document.getElementById('adminResetConfirm').value = '';
    feedback.textContent = 'Database reset. Removed ' + adminRowsLine(out.data.rows)
        + '. ' + removalLine(out.data);
    feedback.className = 'submit-feedback success';
    reloadAdminPage();
});
