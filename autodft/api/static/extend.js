// ── Extend: add calculations to a project's existing molecules ──
// The form is filled from /extend-info: what every molecule already has
// is ticked and greyed out, options of present categories are fixed, and
// only the rest can be ticked. The server adds what each molecule lacks.
var extendMode = null;          // { project, info } while extending
var extendSnapshot = null;      // the form as it was before
var EXTEND_BOXES = {
    request_spec_uvvis: 'requestUvvis', request_spec_ir: 'requestIr', request_spec_nmr: 'requestNmr',
    request_esd: 'requestEsd', request_densities: 'requestDensities', request_singlepoint_nbo: 'requestNbo', request_sp_reactivity: 'requestReactivity'
};
var EXTEND_STATES = { T1: ['requestT1', 'maxConfT1'], ox: ['requestOx', 'maxConfOx'], red: ['requestRed', 'maxConfRed'] };
var EXTEND_HEADERS = { confsearch: 'headerConfsearch', optimization: 'headerOptimization', singlepoint: 'headerSinglepoint' };
var extendHeaderOptions = [];   // added for project headers the dropdowns lack
var extendVersionOption = null; // added when the select lacks the molecules' version(s)

// Each dropdown shows the project's header, added when it lacks it (legacy, deleted or another user's).
function selectExtendHeaders(headers) {
    dropExtendHeaderOptions();
    Object.keys(EXTEND_HEADERS).forEach(function (kind) {
        var sel = document.getElementById(EXTEND_HEADERS[kind]);
        var h = headers[kind];
        var opt = h ? [].filter.call(sel.options, function (o) { return o.value === 'id:' + h.id; })[0] : null;
        if (!opt) {
            opt = document.createElement('option');
            opt.value = h ? 'id:' + h.id : '';
            opt.textContent = h ? 'Header #' + h.id + ' (this project)' : 'None';
            sel.appendChild(opt);
            extendHeaderOptions.push(opt);
        }
        sel.selectedIndex = [].indexOf.call(sel.options, opt);
    });
}

function dropExtendHeaderOptions() {
    extendHeaderOptions.forEach(function (o) { if (o.parentNode) o.parentNode.removeChild(o); });
    extendHeaderOptions = [];
}

// Shows the one version the molecules share, or that each keeps its own.
function selectExtendVersion(versions) {
    dropExtendVersionOption();
    var sel = document.getElementById('orcaVersion');
    var value = versions.length === 1 ? versions[0] : '';
    if (![].some.call(sel.options, function (o) { return o.value === value; })) {
        extendVersionOption = document.createElement('option');
        extendVersionOption.value = value;
        extendVersionOption.textContent = value || "each molecule's own (" + versions.join(', ') + ')';
        sel.appendChild(extendVersionOption);
    }
    sel.value = value;
}

function dropExtendVersionOption() {
    if (extendVersionOption && extendVersionOption.parentNode) extendVersionOption.parentNode.removeChild(extendVersionOption);
    extendVersionOption = null;
}

function setField(id, value, locked) {
    var el = document.getElementById(id);
    if (!el) return;
    if (value !== undefined && value !== null) {
        if (el.type === 'checkbox') el.checked = !!value; else el.value = value;
    }
    if (locked) el.disabled = true;
    el.dispatchEvent(new Event('change'));
}

function lockCategoryOptions(key, options) {
    if (!options) return;
    if (key === 'request_spec_uvvis') {
        setField('uvvisNroots', options.uvvis_nroots, true);
        setField('uvvisTda', options.uvvis_tda, true);
    } else if (key === 'request_spec_nmr') {
        ['H', 'C', 'F', 'Si', 'As', 'N'].forEach(function (n) {
            setField('nmrNuc' + n, (options.nmr_nuclei || []).indexOf(n) !== -1, true);
        });
        setField('nmrMethod', options.nmr_method, true);
        setField('nmrDhNprocs', options.nmr_dh_nprocs, true);
        setField('nmrDhMaxcore', options.nmr_dh_maxcore, true);
        setField('nmrReference', options.nmr_reference, true);
    } else if (key === 'request_esd') {
        setField('esdTnWindow', options.esd_tn_window_ev, true);
        setField('esdTemperature', options.esd_temperature_k, true);
        setField('esdIc', options.esd_ic, true);
        setField('esdHtMode', options.request_esd_ht
            ? options.esd_ht_scope + ':' + options.esd_ht_method : 'none', true);
    } else if (key === 'request_densities') {
        ['densityEldens', 'densitySpindens', 'densityGrid', 'densityEldensFile', 'densitySpindensFile'].forEach(function (id) {
            var name = { densityEldens: 'density_eldens', densitySpindens: 'density_spindens', densityGrid: 'density_grid',
                         densityEldensFile: 'density_eldens_file', densitySpindensFile: 'density_spindens_file' }[id];
            setField(id, options[name], true);
        });
    } else if (key === 'request_singlepoint_nbo') {
        setField('nboKeywords', options.nbo_keywords, true);
    }
}

async function enterExtendMode(project) {
    var fb = document.getElementById('projectExtendFeedback');
    fb.textContent = '';
    fb.className = 'submit-feedback';
    var info;
    try { info = await apiJSON('Checking the project…', '/api/projects/' + projectPath(project) + '/extend-info'); }
    catch (err) {
        fb.textContent = errText('', err);
        fb.className = 'submit-feedback error';
        return;
    }
    if (!info.extendable) {
        fb.textContent = info.reason || 'This project cannot be extended.';
        fb.className = 'submit-feedback error';
        return;
    }
    if (extendMode) exitExtendMode();  // another project's locks must not carry over
    var form = document.getElementById('submitForm');
    if (!extendSnapshot) {
        extendSnapshot = [].map.call(form.elements, function (el) {
            return { el: el, checked: el.checked, value: el.value, disabled: el.disabled, readOnly: el.readOnly };
        });
    }
    extendMode = { project: info.project, info: info };
    var smiles = document.getElementById('smiles');
    extendSnapshot.placeholder = smiles.placeholder;
    smiles.value = '';
    smiles.readOnly = true;
    smiles.placeholder = 'All ' + info.molecules + ' molecules of ' + info.project;
    window.lastSmilesResults = null;
    smiles.dispatchEvent(new Event('input'));
    setField('project', info.project, true);
    setField('skipConfsearch', !info.settings.request_confsearch, true);
    setField('requestVertEx', info.settings.request_singlepoint_vertical_excitations, true);
    setField('maxConfS0', info.max_conformers.S0, true);
    selectExtendHeaders(info.headers);
    ['headerConfsearch', 'headerOptimization', 'headerSinglepoint'].forEach(function (id) { setField(id, null, true); });
    var tolerance = info.imag_freq_tolerance;
    setField('imagFreqTolerance', tolerance == null ? '' : tolerance, true);
    document.querySelectorAll('#submitAdvanced [id^="adv-"]').forEach(function (el) {
        var parts = el.id.split('-');
        setField(el.id, info.advanced ? info.advanced[parts[1]][parts[2]] : null, true);
    });
    selectExtendVersion(info.orca_versions);
    setField('orcaVersion', null, true);
    if (!info.advanced) document.getElementById('advSummary').textContent = 'Advanced: none, the legacy headers set everything';
    Object.keys(EXTEND_STATES).forEach(function (state) {
        var ids = EXTEND_STATES[state];
        var share = info.states[state];
        setField(ids[0], share === 'all', share === 'all');
        if (share !== 'none' && info.max_conformers[state] !== undefined) {
            setField(ids[1], info.max_conformers[state], true);
        }
    });
    Object.keys(EXTEND_BOXES).forEach(function (key) {
        var id = EXTEND_BOXES[key];
        var share = info.categories[key];
        var submitOnly = info.submit_only.indexOf(key) !== -1;
        var box = document.getElementById(id);
        if (share === 'all') {
            setField(id, true, true);
        } else if (submitOnly) {
            // Cannot be added later; ticked it would refuse every molecule without it.
            setField(id, false, true);
            box.title = 'Runs inside the energy singlepoints: can only be chosen at the first submission.';
        } else {
            setField(id, false, false);
        }
        if (share !== 'none') lockCategoryOptions(key, info.options[key]);
    });
    var h = info.headers;
    document.getElementById('extendHeaders').textContent = 'Headers of ' + info.project + ' (used for every added job):\n'
        + ['confsearch', 'optimization', 'singlepoint'].map(function (k) {
            return k + ': ' + (h[k] ? h[k].text.trim().split('\n')[0] + (h[k].text.trim().indexOf('\n') !== -1 ? ' …' : '') : '—');
        }).join('\n')
        + '\nImaginary-frequency tolerance: ' + (tolerance == null
            ? 'differs between molecules; each keeps its own' : tolerance + ' cm⁻¹');
    document.getElementById('extendHeaders').style.display = 'block';
    document.getElementById('extendBannerText').innerHTML = '<strong>Extending ' + escHtml(info.project) + '</strong> — '
        + info.molecules + ' molecule(s)' + (info.archived ? ' (' + info.archived + ' archived, skipped)' : '')
        + '. Greyed out: already calculated for every molecule. Tick more to add it; partly present items are added to the molecules without them.';
    document.getElementById('extendBanner').style.display = 'flex';
    document.getElementById('submitBtn').textContent = 'Extend project';
    location.hash = 'submit';
}

function exitExtendMode() {
    if (!extendSnapshot) return;
    extendMode = null;
    dropExtendHeaderOptions();
    dropExtendVersionOption();
    extendSnapshot.forEach(function (s) {
        s.el.checked = s.checked;
        s.el.value = s.value;
        s.el.disabled = s.disabled;
        s.el.readOnly = s.readOnly;
        s.el.title = s.el.title && s.el.title.indexOf('first submission') !== -1 ? '' : s.el.title;
    });
    extendSnapshot.forEach(function (s) { s.el.dispatchEvent(new Event('change')); });
    var smiles = document.getElementById('smiles');
    smiles.placeholder = extendSnapshot.placeholder || '';
    extendSnapshot = null;
    smiles.dispatchEvent(new Event('input'));
    document.getElementById('extendBanner').style.display = 'none';
    document.getElementById('extendHeaders').style.display = 'none';
    document.getElementById('submitBtn').textContent = 'Submit';
}

async function submitExtend(body, btn, feedback) {
    var project = extendMode.project;
    feedback.textContent = 'Extending ' + project + ' …';
    try {
        var out = await sendJSON('POST', '/api/projects/' + projectPath(project) + '/extend', body,
                                 'Extending ' + project + '…').finally(invalidateProjects);
        var data = out.data;
        if (!out.ok) {
            feedback.textContent = detailText(data.detail) || ('HTTP ' + out.status);
            feedback.className = 'submit-feedback error';
        } else {
            var rejected = data.rejected || [];
            var skipped = (data.skipped || []).length;
            feedback.textContent = 'Extended ' + (data.queued || []).length + ' molecule(s) of ' + project
                + (skipped ? ' (' + skipped + ' skipped: ' + data.skipped.map(function (s) {
                    return s.smiles + ', ' + s.reason;
                }).join('; ') + ')' : '')
                + (rejected.length ? ' — not extended: ' + rejected.map(function (r) {
                    return r.smiles + ' (' + r.detail + ')';
                }).join('; ') : '');
            feedback.className = 'submit-feedback ' + (rejected.length ? 'error' : 'success');
            if ((data.queued || []).length) exitExtendMode();
            // Back on the Summary while it ran: show what it queued.
            if (currentRoute() === 'projects.summary' && currentProject === project) loadProjectDetail(project);
        }
    } catch (err) {
        feedback.textContent = err.message;
        feedback.className = 'submit-feedback error';
    }
    btn.disabled = false;
}

document.getElementById('extendBtn').addEventListener('click', function () {
    if (currentProject) enterExtendMode(currentProject);
});
document.getElementById('extendExitBtn').addEventListener('click', exitExtendMode);

document.getElementById('submitForm').addEventListener('submit', async function (e) {
    e.preventDefault();
    var btn = document.getElementById('submitBtn');
    var feedback = document.getElementById('submitFeedback');
    var smilesArea = document.getElementById('smiles');
    btn.disabled = true;
    feedback.textContent = '';
    feedback.className = 'submit-feedback';

    // ── Parse SMILES lines (one per line, blanks ignored). ─────
    var lines = smilesArea.value.split(/\r?\n/)
        .map(function (s) { return s.trim(); })
        .filter(function (s) { return s.length > 0; });
    if (extendMode) {
        lines = [];  // every molecule of the project; the server checks each
    } else if (lines.length === 0) {
        feedback.textContent = 'Enter at least one SMILES.';
        feedback.className = 'submit-feedback error';
        btn.disabled = false;
        return;
    }

    // Every line must have a recorded valid result from the live
    // validator. The server re-validates too, but this avoids
    // a partial-submit race when the user edits during checking.
    var results = window.lastSmilesResults;
    if (!extendMode && (!results || results.length !== lines.length
        || results.some(function (x) { return !x.result.valid && !x.result.unchecked; }))) {
        feedback.textContent = 'Fix the SMILES first — at least one line failed validation.';
        feedback.className = 'submit-feedback error';
        btn.disabled = false;
        return;
    }

    // ── Collect form fields shared across all submissions. ────
    function intOrDefault(id, def) {
        var v = parseInt(document.getElementById(id).value, 10);
        return Number.isFinite(v) && v > 0 ? v : def;
    }
    function pickHeader(slot) {
        var v = document.getElementById(slot).value;
        if (!v) return { id: null, text: null };
        if (v.indexOf('id:') === 0) return { id: parseInt(v.slice(3), 10), text: null };
        return { id: null, text: v };
    }
    var hCs  = pickHeader('headerConfsearch');
    var hOpt = pickHeader('headerOptimization');
    var hSp  = pickHeader('headerSinglepoint');
    var commonBody = {
        project: document.getElementById('project').value.trim() || 'default',
        author: document.getElementById('author').value.trim() || 'web',
        priority: ME.is_admin ? (parseInt(document.getElementById('priority').value, 10) || 10) : 10,
        skip_confsearch: document.getElementById('skipConfsearch').checked,
        request_t1:  document.getElementById('requestT1').checked,
        request_ox:  document.getElementById('requestOx').checked,
        request_red: document.getElementById('requestRed').checked,
        request_singlepoint_vertical_excitations: document.getElementById('requestVertEx').checked,
        request_spec_uvvis: document.getElementById('requestUvvis').checked,
        request_spec_ir:    document.getElementById('requestIr').checked,
        request_spec_nmr:   document.getElementById('requestNmr').checked,
        request_esd:        document.getElementById('requestEsd').checked,
        request_densities:  document.getElementById('requestDensities').checked,
        request_singlepoint_nbo: document.getElementById('requestNbo').checked,
        request_sp_reactivity: document.getElementById('requestReactivity').checked,
        imag_freq_tolerance: parseFloat(document.getElementById('imagFreqTolerance').value) || 0,
        max_conformers_S0:  intOrDefault('maxConfS0',  1),
        max_conformers_T1:  intOrDefault('maxConfT1',  1),
        max_conformers_ox:  intOrDefault('maxConfOx',  1),
        max_conformers_red: intOrDefault('maxConfRed', 1),
        header_confsearch:      hCs.text,
        header_optimization:    hOpt.text,
        header_singlepoint:     hSp.text,
        header_confsearch_id:   hCs.id,
        header_optimization_id: hOpt.id,
        header_singlepoint_id:  hSp.id,
    };
    // Options travel only with their category; a stale value from an
    // unticked panel must not reach the API.
    if (document.getElementById('seedFromS0').checked) commonBody.seed_from_s0 = true;
    if (document.getElementById('verticalsLowestS0').checked) commonBody.verticals_lowest_s0 = true;
    var diversityWindow = parseFloat(document.getElementById('confDiversityWindow').value);
    if (diversityWindow > 0) commonBody.conformer_diversity_window = diversityWindow;
    if (commonBody.request_spec_uvvis) {
        commonBody.uvvis_nroots = intOrDefault('uvvisNroots', 20);
        commonBody.uvvis_tda = document.getElementById('uvvisTda').checked;
    }
    if (commonBody.request_spec_nmr) {
        commonBody.nmr_nuclei = ['H', 'C', 'F', 'Si', 'As', 'N'].filter(function (n) {
            return document.getElementById('nmrNuc' + n).checked;
        });
        commonBody.nmr_method = document.getElementById('nmrMethod').value;
        commonBody.nmr_reference = document.getElementById('nmrReference').value;
        if (commonBody.nmr_method === 'dh') {
            commonBody.nmr_dh_nprocs = intOrDefault('nmrDhNprocs', 12);
            commonBody.nmr_dh_maxcore = intOrDefault('nmrDhMaxcore', 6000);
        }
    }
    if (commonBody.request_esd) {
        var esdWindow = parseFloat(document.getElementById('esdTnWindow').value);
        var esdTemperature = parseFloat(document.getElementById('esdTemperature').value);
        var htMode = document.getElementById('esdHtMode').value;
        commonBody.request_esd_ht = htMode !== 'none';
        if (htMode !== 'none') {
            commonBody.esd_ht_scope = htMode.split(':')[0];
            commonBody.esd_ht_method = htMode.split(':')[1];
        }
        commonBody.esd_tn_window_ev = isFinite(esdWindow) ? esdWindow : 0.3;
        commonBody.esd_temperature_k = isFinite(esdTemperature) ? esdTemperature : 298.15;
        commonBody.esd_ic = document.getElementById('esdIc').checked;
    }
    if (commonBody.request_densities) {
        commonBody.density_eldens = document.getElementById('densityEldens').checked;
        commonBody.density_spindens = document.getElementById('densitySpindens').checked;
        commonBody.density_grid = intOrDefault('densityGrid', 75);
        commonBody.density_eldens_file = document.getElementById('densityEldensFile').value.trim() || 'ElDens.cube';
        commonBody.density_spindens_file = document.getElementById('densitySpindensFile').value.trim() || 'SpinDens.cube';
    }
    if (commonBody.request_singlepoint_nbo) {
        commonBody.nbo_keywords = document.getElementById('nboKeywords').value.trim();
    }

    // Extend inherits the S0's settings server-side.
    if (!extendMode) {
        commonBody.advanced = advancedSettings();
        commonBody.orca_version = document.getElementById('orcaVersion').value;
    }
    if (extendMode) {
        delete commonBody.imag_freq_tolerance;  // S0's applies; the field only shows it
        // Locked to the first S0's; left out, each molecule keeps its own.
        delete commonBody.request_singlepoint_vertical_excitations;
        await submitExtend(commonBody, btn, feedback);
        return;
    }

    // ── One request for the whole textarea. ───────────────────
    // Submitting line by line was one HTTP round trip and one SQLite
    // commit per molecule, each contending with the pipeline worker
    // for the single write lock. /api/submit-batch is one
    // transaction and reports rejections per SMILES.
    var submitted = [];
    var failed    = [];
    feedback.textContent = 'Submitting ' + lines.length + ' molecule(s) …';
    feedback.className = 'submit-feedback';
    try {
        var out = await sendJSON('POST', '/api/submit-batch', Object.assign({}, commonBody, { smiles_list: lines }),
                                 'Submitting ' + lines.length + ' molecule(s)…').finally(invalidateProjects);
        var data = out.data;
        if (out.ok) {
            submitted = data.queued || [];
            failed = (data.rejected || []).map(function (r) {
                return { smiles: r.smiles, error: r.detail };
            });
        } else if (!out.status) {
            // Stopped waiting. The textarea is left as it was: the batch may have been queued.
            feedback.textContent = data.detail;
            feedback.className = 'submit-feedback error';
            refreshAll();
            btn.disabled = false;
            return;
        } else {
            failed = lines.map(function (smi) {
                return { smiles: smi, error: detailText(data.detail) || ('HTTP ' + out.status) };
            });
        }
    } catch (err) {
        failed = lines.map(function (smi) {
            return { smiles: smi, error: err.message };
        });
    }

    // ── Final feedback line. ──────────────────────────────────
    var parts = ['Submitted ' + submitted.length + '/' + lines.length];
    var ids = submitted.map(function (s) { return s.queue_id; }).filter(Boolean);
    if (ids.length) parts.push('IDs: ' + ids.join(', '));
    if (failed.length) {
        parts.push('Failed: ' + failed.map(function (f) {
            return f.smiles + ' (' + f.error + ')';
        }).join('; '));
    }
    feedback.textContent = parts.join(' — ');
    feedback.className = 'submit-feedback ' + (failed.length === 0 ? 'success' : 'error');

    if (failed.length === 0) {
        smilesArea.value = '';
        window.lastSmilesResults = null;
        // Via 'input' rather than by hand: the validator owns the hint,
        // the input's valid/invalid class and the diradical lock, and
        // clearing the box by assignment fires no event of its own.
        smilesArea.dispatchEvent(new Event('input'));
    } else {
        // Keep the failed lines in the textarea so the user can fix and retry.
        smilesArea.value = failed.map(function (f) { return f.smiles; }).join('\n');
        window.lastSmilesResults = null;
        smilesArea.dispatchEvent(new Event('input'));  // re-trigger validation
    }
    refreshAll();
    btn.disabled = false;
});
