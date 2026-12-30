// ── Skip Conformer Search toggle ─────────────────────────────────

document.getElementById('skipConfsearch').addEventListener('change', function () {
    var skip = this.checked;
    ['headerConfsearch', 'adv-confsearch-nprocs', 'adv-confsearch-maxcore'].forEach(function (id) {
        document.getElementById(id).disabled = skip;
    });
});

// ── Show/hide per-state conformer inputs ────────────────────────
// A conformer-count input is visible iff its corresponding state is
// requested via the matching checkbox. S0 has no toggle — always on.

(function () {
    var inputs = document.querySelectorAll('.conf-input[data-requires]');
    function refresh() {
        var seeded = document.getElementById('seedFromS0').checked;
        inputs.forEach(function (el) {
            var cb = document.getElementById(el.dataset.requires);
            el.style.display = (cb && cb.checked && !seeded) ? '' : 'none';
        });
    }
    ['requestT1', 'requestOx', 'requestRed', 'seedFromS0'].forEach(function (id) {
        document.getElementById(id).addEventListener('change', refresh);
    });
    refresh();
})();

// High-accuracy NMR runs on its own cores and memory.
(function () {
    var method = document.getElementById('nmrMethod');
    function refresh() {
        var dh = method.value === 'dh';
        document.getElementById('nmrDhResources').style.display = dh ? '' : 'none';
        document.getElementById('nmrDhMemory').style.display = dh ? '' : 'none';
    }
    method.addEventListener('change', refresh);
    refresh();
})();

// ── Show/hide the settings of ticked categories ─────────────────
// Same rule as categories._NO_TDDFT_GRADIENT_ORCA7_RE: no TDDFT gradients on ORCA 7.
var R2SCAN_RE = /^\s*!(?:[^#\n]*\s)?(r2SCAN(?:0|h|50)?(?:-3c|-D\d\w*)?)(?![\w(-])/im;

// The server's ESD refusal (without its full stop) for *optText* on ORCA *orca*, or null.
function esdVersionProblem(optText, orca) {
    var found = R2SCAN_RE.exec(optText || '');
    var major = parseInt(orca, 10);
    if (!found || !(major >= 7)) return null;
    return 'ESD needs TD-DFT excited-state gradients, which ORCA ' + major + ' does not provide for ' + found[1] +
           '; choose ORCA 6.1 or a hybrid optimisation header (e.g. wB97X-D3/def2-SVP)';
}

// Same rule as the conformer inputs: a .cat-detail panel is visible
// iff its category is ticked. The header notes warn about a choice
// the server would refuse, before the user submits.

(function () {
    var panels = document.querySelectorAll('.cat-detail[data-requires]');
    // Same rules as categories._SP_CONFLICTS.
    var SP_CONFLICT_RE = /%tddft\b|%cis\b|%eprnmr\b|%esd\b|^\s*!.*\bNMR\b|^\s*!.*\b(Freq|NumFreq|AnFreq)\b|^\s*!.*\b\w*Opt(TS|H)?\b/im;
    var TDDFT_RE = /%(tddft|cis)\b/i;
    var ESD_KEYWORD_RE = /^\s*!.*\bESD\b/im;
    // Native B88-exchange functionals lack the third derivatives that
    // TDDFT gradients (S1 optimisation) and IC need in ORCA 6.1; the
    // same rule as categories._NATIVE_B88_RE.
    var B88_RE = /^\s*!(?:.*\s)?(?:RI-)?(B3LYP|BLYP|BP86|BP|B3P86|B3PW91|BPW91|B1LYP|BHANDHLYP|B2PLYP|B2GP-PLYP|X3LYP)(?![\w(])/im;
    // Same rules as categories._DENSITY_CONFLICT / _NBO_CONFLICTS.
    var PLOTS_RE = /%plots\b/i;
    var NBO_CONFLICT_RE = /^\s*!.*\bNBO\b|%nbo\b/im;
    // Same rules as categories._REACTIVITY_CONFLICTS.
    var REACTIVITY_CONFLICT_RE = /^\s*!.*\b(?:Hirshfeld|NBO)\b|%(?:elprop|nbo)\b|^[^#\n]*\bSTABPerform\b/im;

    // Text of the header chosen in a slot; headerCache is filled by
    // fetchHeaders, which calls refreshCategoryDetails when done.
    function chosenHeaderText(selectId, kind) {
        if (extendMode) return extendMode.info.headers[kind] ? extendMode.info.headers[kind].text : '';
        if (typeof headerCache === 'undefined' || !headerCache) return '';
        var v = document.getElementById(selectId).value;
        if (v.indexOf('id:') === 0) {
            var id = parseInt(v.slice(3), 10);
            var row = headerCache.custom.filter(function (c) { return c.id === id; })[0];
            return row ? row.text : '';
        }
        if (v) return v;
        var def = headerCache.defaults.filter(function (d) { return d.kind === kind; })[0];
        return def ? def.text : '';
    }

    function setNote(id, ok, okText, badText) {
        var el = document.getElementById(id);
        if (!el) return;
        el.textContent = ok ? okText : badText;
        el.classList.toggle('warn', !ok);
    }

    function refresh() {
        panels.forEach(function (el) {
            var cb = document.getElementById(el.dataset.requires);
            el.style.display = (cb && cb.checked) ? '' : 'none';
        });
        setNote('uvvisHeaderNote',
                !SP_CONFLICT_RE.test(chosenHeaderText('headerSinglepoint', 'singlepoint')),
                '',
                'The chosen singlepoint header already has a %tddft / NMR / %eprnmr / %esd block, or a Freq / optimisation keyword — UV/Vis will be refused.');
        setNote('nmrHeaderNote',
                !SP_CONFLICT_RE.test(chosenHeaderText('headerSinglepoint', 'singlepoint')),
                '',
                'The chosen singlepoint header already has a %tddft / NMR / %eprnmr / %esd block, or a Freq / optimisation keyword — NMR will be refused.');
        var optText = chosenHeaderText('headerOptimization', 'optimization');
        var spText = chosenHeaderText('headerSinglepoint', 'singlepoint');
        var esdProblems = [];
        if (TDDFT_RE.test(optText)) esdProblems.push('the optimisation header already has a %tddft block');
        if (B88_RE.test(optText)) {
            esdProblems.push('the optimisation header uses a native B88 functional — use its LibXC version, e.g. !LibXC(B3LYP)');
        }
        var noGradient = esdVersionProblem(optText, extendMode ? '' : document.getElementById('orcaVersion').value);
        if (noGradient) esdProblems.push(noGradient);
        if (SP_CONFLICT_RE.test(spText) || ESD_KEYWORD_RE.test(spText)) {
            esdProblems.push('the singlepoint header already has a TDDFT / NMR / ESD block, or a Freq / optimisation keyword');
        }
        var spB88 = B88_RE.test(spText) && document.getElementById('esdIc').checked;
        setNote('esdHeaderNote', !esdProblems.length && !spB88, '',
                esdProblems.length
                    ? 'ESD will be refused: ' + esdProblems.join('; ') + '.'
                    : 'The singlepoint header uses a native B88 functional: the IC rate will fail (ORCA 6.1 needs its LibXC version, e.g. !LibXC(B3LYP)); the other rates are unaffected.');
        if (window.lockCompositeAdvanced) window.lockCompositeAdvanced(optText, spText);
        setNote('densitiesHeaderNote', !PLOTS_RE.test(spText), '',
                'The chosen singlepoint header already has a %plots block — Densities will be refused; use the tick box instead.');
        setNote('nboHeaderNote', !NBO_CONFLICT_RE.test(spText), '',
                'The chosen singlepoint header already has the NBO keyword or a %nbo block — NBO will be refused; use the tick box instead.');
        setNote('reactivityHeaderNote', !REACTIVITY_CONFLICT_RE.test(spText), '',
                'The chosen singlepoint header already has Hirshfeld, NBO, %elprop, %nbo or STABPerform — Reactivity will be refused; pick a header without them.');
    }

    var watched = {};
    panels.forEach(function (el) { watched[el.dataset.requires] = true; });
    Object.keys(watched).concat(['headerOptimization', 'headerSinglepoint', 'esdIc', 'orcaVersion']).forEach(function (id) {
        var el = document.getElementById(id);
        if (el) el.addEventListener('change', refresh);
    });
    window.refreshCategoryDetails = refresh;
    refresh();
})();

// ── Live SMILES validation (multi-line) ─────────────────────────
// Debounces input by 300 ms, splits the textarea by newlines,
// validates each unique non-empty line via /api/validate-smiles-batch
// (100 a request, cached per SMILES), and reports per-line state. The
// submit handler reads window.lastSmilesResults to gate sending.

(function () {
    var input     = document.getElementById('smiles');
    var hint      = document.getElementById('smilesHint');
    var submitBtn = document.getElementById('submitBtn');
    var debounceTimer = null;
    var lastToken = null;          // join of the lines we're currently checking
    var cache = Object.create(null);  // smiles -> {valid, error, ...}
    window.lastSmilesResults = null;  // [{smiles, result}, ...] when all lines validated

    function getLines() {
        return input.value.split(/\r?\n/)
            .map(function (s) { return s.trim(); })
            .filter(function (s) { return s.length > 0; });
    }

    function setState(state, text) {
        hint.style.display = text ? 'block' : 'none';
        hint.textContent = text || '';
        hint.className = 'smiles-hint ' + (state || '');
        input.classList.toggle('invalid', state === 'invalid');
        input.classList.toggle('valid',   state === 'valid');
        submitInvalid = (state === 'invalid');
        if (submitBtn) submitBtn.disabled = submitInvalid || !identityKnown;
    }

    // ── Diradical lock ───────────────────────────────────────
    // A diradical is only ever calculated as a triplet, so T1 / ox /
    // red are cleared and disabled while one is in the textarea.
    // The server enforces this too; this is so the form can't ask
    // for something that would come back as a per-line rejection.
    var STATE_BOXES = ['requestT1', 'requestOx', 'requestRed', 'requestNmr', 'requestEsd'];
    var stashedChecks = null;   // user's choices before the lock
    var lockNote = document.getElementById('diradicalNote');

    function setDiradicalLock(locked) {
        if (locked === (stashedChecks !== null)) return;  // no change
        if (locked) {
            stashedChecks = {};
            STATE_BOXES.forEach(function (id) {
                var cb = document.getElementById(id);
                stashedChecks[id] = cb.checked;
                cb.checked = false;
                cb.disabled = true;
                // The conformer-count row syncs on 'change', which a
                // scripted .checked assignment does not fire.
                cb.dispatchEvent(new Event('change'));
            });
        } else {
            STATE_BOXES.forEach(function (id) {
                var cb = document.getElementById(id);
                cb.disabled = false;
                cb.checked = stashedChecks[id];
                cb.dispatchEvent(new Event('change'));
            });
            stashedChecks = null;
        }
        if (lockNote) lockNote.style.display = locked ? '' : 'none';
    }

    var VALIDATE_BATCH = 100;

    // Each uncached line once, 100 a request; only real answers are cached, an error is asked again
    // next time. Returns the answers by SMILES, or null when a newer keystroke superseded *token*.
    async function validateLines(lines, token) {
        var answers = Object.create(null);
        var seen = Object.create(null);
        var missing = lines.filter(function (s) { return !cache[s] && !seen[s] && (seen[s] = true); });
        for (var i = 0; i < missing.length; i += VALIDATE_BATCH) {
            var chunk = missing.slice(i, i + VALIDATE_BATCH);
            try {
                var data = await apiJSON(null, '/api/validate-smiles-batch', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ smiles_list: chunk }),
                });
                if (!Array.isArray(data) || data.length !== chunk.length) throw new Error('unexpected reply');
                chunk.forEach(function (s, j) { cache[s] = data[j]; });
            } catch (err) {
                // Neither valid nor invalid: the server re-checks on submit.
                chunk.forEach(function (s) {
                    answers[s] = { valid: false, unchecked: true, error: 'Could not check: ' + err.message };
                });
            }
            if (lastToken !== token) return null;
        }
        lines.forEach(function (s) { if (cache[s]) answers[s] = cache[s]; });
        return answers;
    }

    async function checkAll(lines) {
        var token = lines.join('\n');
        lastToken = token;
        setState('checking', lines.length === 1
            ? 'Checking...'
            : 'Checking ' + lines.length + ' SMILES...');

        var answers = await validateLines(lines, token);
        if (!answers || lastToken !== token) return;  // superseded by a newer keystroke
        var results = lines.map(function (s) { return { smiles: s, result: answers[s] }; });
        window.lastSmilesResults = results;

        var diradicals = results.filter(function (x) { return x.result.diradical; });
        setDiradicalLock(diradicals.length > 0);

        if (lines.length === 1) {
            // Single line: rich detail (atoms, charge, mult, canonical)
            var r = results[0].result;
            if (r.valid) {
                var note = 'OK — ' + r.atoms + ' atoms (' + r.heavy_atoms + ' heavy), '
                         + 'charge ' + r.charge + ', mult ' + r.multiplicity;
                if (r.diradical) note += ' (diradical — triplet only)';
                if (r.canonical && r.canonical !== lines[0]) note += ', canonical: ' + r.canonical;
                setState('valid', note);
            } else if (r.unchecked) {
                setState('unchecked', r.error);
            } else {
                setState('invalid', r.error || 'Invalid SMILES.');
            }
            return;
        }

        // Multi-line: summary + per-invalid detail
        var invalid = results.filter(function (x) { return !x.result.valid && !x.result.unchecked; });
        var unchecked = results.filter(function (x) { return x.result.unchecked; });
        if (invalid.length === 0 && unchecked.length) {
            setState('unchecked', unchecked.length + '/' + lines.length + ' not checked. '
                     + unchecked[0].result.error);
        } else if (invalid.length === 0) {
            var ok = lines.length + ' SMILES — all valid';
            if (diradicals.length) ok += ' (' + diradicals.length + ' diradical — triplet only)';
            setState('valid', ok);
        } else {
            var details = invalid.slice(0, 3).map(function (x) {
                var q = x.smiles.length > 80 ? x.smiles.slice(0, 80) + '…' : x.smiles;
                return '"' + q + '" — ' + (x.result.error || 'invalid');
            }).join('; ');
            if (invalid.length > 3) details += '; …(' + (invalid.length - 3) + ' more)';
            setState('invalid', invalid.length + '/' + lines.length + ' invalid: ' + details);
        }
    }

    input.addEventListener('input', function () {
        if (debounceTimer) clearTimeout(debounceTimer);
        var lines = getLines();
        if (!lines.length) {
            window.lastSmilesResults = null;
            setDiradicalLock(false);
            setState(null, '');
            return;
        }
        debounceTimer = setTimeout(function () { checkAll(lines); }, 300);
    });
    input.addEventListener('blur', function () {
        var lines = getLines();
        if (lines.length && (!hint.textContent || hint.classList.contains('checking')
                             || hint.classList.contains('unchecked'))) {
            checkAll(lines);
        }
    });
})();

// ── Headers: fetch, manage, and populate dropdowns ──────────────

// Selected option value encodes the source:
//   ""            -> let the backend use the package fallback default
//                    (only ever needed when no custom header for this
//                    kind exists; the seeded rows otherwise cover it)
//   "id:<n>"      -> custom DB header (the standard path)
//
// Untagged custom headers do NOT appear in slot dropdowns — assign
// a kind in the Headers manager to surface them here. Legacy (full)
// headers do not appear either: Advanced owns their settings.

function normalizeHeaderText(s) {
    return (s || '').replace(/\s+/g, ' ').trim();
}

function populateHeaderSelect(selectEl, kind, defaults, custom) {
    var current = selectEl.value;
    selectEl.innerHTML = '';

    // Headers tagged with EXACTLY this kind.
    var relevant = custom.filter(function (c) { return c.kind === kind && !c.legacy; });

    if (relevant.length === 0) {
        // Fallback: nothing seeded for this slot, let backend use defaults.py.
        var fb = document.createElement('option');
        fb.value = '';
        fb.textContent = 'Package default';
        selectEl.appendChild(fb);
        return;
    }

    relevant.forEach(function (c) {
        var o = document.createElement('option');
        o.value = 'id:' + c.id;
        o.textContent = c.description || ('Header #' + c.id);
        o.title = c.description || '';
        selectEl.appendChild(o);
    });

    // Preserve selection across reloads where possible
    if (current && [].some.call(selectEl.options, function (o) { return o.value === current; })) {
        selectEl.value = current;
        return;
    }

    // Nothing selected before: preselect the stored header whose text
    // matches the package default for this kind, else take the first option.
    var def = defaults.filter(function (d) { return d.kind === kind; })[0];
    if (def) {
        var defText = normalizeHeaderText(def.text);
        var match = relevant.filter(function (c) { return normalizeHeaderText(c.text) === defText; })[0];
        if (match) selectEl.value = 'id:' + match.id;
    }
}

// ── Method family: what the server applies to what the form leaves unnamed ──
// The server takes the project's own headers, Advanced settings and ORCA version for anything a
// submission does not name (/api/submit-defaults shows it). The form names only the controls the
// user changed; the lookup only fills the others for display.
var SUBMIT_HEADER_SELECTS = { confsearch: 'headerConfsearch', optimization: 'headerOptimization',
                              singlepoint: 'headerSinglepoint' };
var submitDirty = {};          // control id -> true once the user changed it
var submitDefaults = null;     // the last /api/submit-defaults reply for the form's project
var submitDefaultsSeq = 0;
var submitDefaultsTimer = null;
var HEADER_STAGES = { headerConfsearch: 'confsearch', headerOptimization: 'optimization',
                      headerSinglepoint: 'singlepoint' };
var projectHeaderOptions = []; // "Header #id (this project)" options added for the shown project
var submitResetNote = '';      // kept while the form stays on the project it was shown for

function isMethodControl(id) {
    return /^(headerConfsearch|headerOptimization|headerSinglepoint|orcaVersion|adv-.+)$/.test(id || '');
}

// A user's own change (a trusted event) makes the control part of the submission; a header change
// shows its stage's Advanced settings as the server will then run them.
function noteSubmitChange(event) {
    if (!event.isTrusted || !isMethodControl(event.target.id)) return;
    submitDirty[event.target.id] = true;
    if (HEADER_STAGES[event.target.id]) {
        if (window.refreshCategoryDetails) window.refreshCategoryDetails();
        showStageAdvanced(HEADER_STAGES[event.target.id]);
        refreshAdvanced();
    }
}

// The text of the header a slot's select shows.
function shownHeaderText(slot) {
    var v = document.getElementById(SUBMIT_HEADER_SELECTS[slot]).value, id = parseInt(v.slice(3), 10);
    if (v.indexOf('id:') !== 0) return v;
    var own = submitDefaults && submitDefaults.headers[slot];
    if (own && own.id === id) return own.text;
    var row = (typeof headerCache !== 'undefined' ? headerCache.custom : []).filter(function (c) {
        return c.id === id;
    })[0];
    return row ? row.text : null;
}

// What the server runs a stage's untouched settings at: the project's with its own header, else the config's.
function stageAdvanced(stage) {
    var d = submitDefaults, own = d && d.headers[stage];
    if (d && d.advanced && d.inherited.advanced.indexOf(stage) !== -1 && own && shownHeaderText(stage) === own.text) {
        return d.advanced[stage];
    }
    return advancedDefaults ? advancedDefaults[stage] : null;
}

// Shows *stage*'s settings in its controls the user has not changed (3c-locked ones keep omit).
function showStageAdvanced(stage) {
    var values = stageAdvanced(stage);
    if (!values) return;
    document.querySelectorAll('#submitAdvanced [id^="adv-' + stage + '-"]').forEach(function (el) {
        var key = el.id.split('-')[2];
        if (!submitDirty[el.id] && !el.disabled && values[key] !== undefined) el.value = values[key];
    });
}

// Header ids, Advanced settings and ORCA version of the controls the user changed; the server decides the rest.
function methodFields() {
    var out = {};
    Object.keys(SUBMIT_HEADER_SELECTS).forEach(function (slot) {
        var id = SUBMIT_HEADER_SELECTS[slot], v = document.getElementById(id).value;
        if (!submitDirty[id] || !v) return;
        if (v.indexOf('id:') === 0) out['header_' + slot + '_id'] = parseInt(v.slice(3), 10);
        else out['header_' + slot] = v;
    });
    var adv = {};
    document.querySelectorAll('#submitAdvanced [id^="adv-"]').forEach(function (el) {
        if (!submitDirty[el.id]) return;
        var parts = el.id.split('-');
        adv[parts[1]] = adv[parts[1]] || {};
        adv[parts[1]][parts[2]] = el.type === 'number' ? parseInt(el.value, 10) : el.value.trim();
    });
    if (Object.keys(adv).length) out.advanced = adv;
    if (submitDirty.orcaVersion) out.orca_version = document.getElementById('orcaVersion').value;
    return out;
}

// Shows *d* (a /api/submit-defaults reply) in every control the user has not changed.
function applySubmitDefaults(d) {
    Object.keys(SUBMIT_HEADER_SELECTS).forEach(function (slot) {
        var sel = document.getElementById(SUBMIT_HEADER_SELECTS[slot]), h = d.headers[slot];
        if (submitDirty[sel.id] || !h || h.id == null) return;
        var value = 'id:' + h.id;
        if (![].some.call(sel.options, function (o) { return o.value === value; })) {
            // Untagged or another kind: shown as the project's, as the server will run it.
            var opt = document.createElement('option');
            opt.value = value;
            opt.textContent = 'Header #' + h.id + ' (this project)';
            sel.appendChild(opt);
            projectHeaderOptions.push(opt);
        }
        sel.value = value;
    });
    // First the header notes and the 3c lock of the shown headers, then each stage's settings.
    if (window.refreshCategoryDetails) window.refreshCategoryDetails();
    Object.keys(SUBMIT_HEADER_SELECTS).forEach(showStageAdvanced);
    var orca = document.getElementById('orcaVersion');
    if (!submitDirty.orcaVersion && [].some.call(orca.options, function (o) { return o.value === d.orca_version; })) {
        orca.value = d.orca_version;
    }
    refreshAdvanced();
}

function setSubmitDefaultsNote(text, warn) {
    var el = document.getElementById('submitDefaultsNote');
    el.textContent = text;
    el.classList.toggle('warn', !!warn);
    el.style.display = text ? '' : 'none';
}

// Asks what a submission into the form's project gets; a reply for an older name is dropped. Switching to
// another project drops the changes made for the previous one, and says so.
async function fetchSubmitDefaults() {
    if (extendMode) return;
    var seq = ++submitDefaultsSeq;
    var name = document.getElementById('project').value.trim() || 'default';
    var d;
    try { d = await apiJSON(null, '/api/submit-defaults?project=' + encodeURIComponent(name)); }
    catch (err) {
        if (seq === submitDefaultsSeq) setSubmitDefaultsNote('Cannot show what ' + name + ' runs at: ' + err.message, true);
        return;
    }
    if (seq !== submitDefaultsSeq || extendMode) return;
    if (submitDefaults && d.project !== submitDefaults.project) {
        var changed = Object.keys(submitDirty).length;
        submitDirty = {};
        projectHeaderOptions.forEach(function (o) { if (o.parentNode) o.parentNode.removeChild(o); });
        projectHeaderOptions = [];
        submitResetNote = changed ? 'Your method changes for ' + submitDefaults.project +
                                    ' were reset: the form shows what ' + d.project + ' runs at.' : '';
    }
    var notes = (submitResetNote ? [submitResetNote] : []).concat(d.warnings || []);
    submitDefaults = d;
    applySubmitDefaults(d);
    setSubmitDefaultsNote(notes.join(' '), notes.length > 0);
}

document.getElementById('submitForm').addEventListener('change', noteSubmitChange);
document.getElementById('submitForm').addEventListener('input', noteSubmitChange);
document.getElementById('project').addEventListener('input', function () {
    clearTimeout(submitDefaultsTimer);
    submitDefaultsTimer = setTimeout(fetchSubmitDefaults, 300);
});
document.getElementById('project').addEventListener('change', fetchSubmitDefaults);

// ── Advanced settings ───────────────────────────────────────────
// Controls are adv-<stage>-<key>; choices and defaults come from the server.

function advancedSettings() {
    var adv = {};
    document.querySelectorAll('#submitAdvanced [id^="adv-"]').forEach(function (el) {
        var parts = el.id.split('-');
        adv[parts[1]] = adv[parts[1]] || {};
        adv[parts[1]][parts[2]] = el.type === 'number' ? parseInt(el.value, 10) : el.value.trim();
    });
    return adv;
}

function advancedSummary(adv) {
    var o = adv.optimization, s = adv.singlepoint;
    var bits = [
        o.grid === 'omit' ? 'ORCA grid' : o.grid,
        o.scf_convergence === 'omit' ? 'ORCA SCF' : o.scf_convergence + ' SCF',
        o.solvation === 'omit' ? 'gas phase' : o.solvation + '(' + o.solvent + ')',
        o.nprocs + '×' + o.maxcore + ' / ' + s.nprocs + '×' + s.maxcore + ' MB',
    ];
    var differs = ['grid', 'scf_convergence', 'ri', 'aux_basis', 'solvation', 'solvent'].some(function (k) {
        return o[k] !== s[k] && !(k === 'solvent' && o.solvation === 'omit' && s.solvation === 'omit');
    });
    return 'Advanced: ' + bits.join(' · ') + (differs ? ' · singlepoint differs' : '');
}

// Same rule as advanced.composite_method: a 3c method sets its own RI and auxiliary basis.
var COMPOSITE_RE = /^\s*!(?:[^#\n]*\s)?[\w()]+-3c(?=\s|#|$)/im;
var advancedDefaults = null;

function lockCompositeAdvanced(optText, spText) {
    if (extendMode || !advancedDefaults) return;
    [['optimization', optText], ['singlepoint', spText]].forEach(function (pair) {
        var composite = COMPOSITE_RE.test(pair[1] || '');
        ['ri', 'aux_basis'].forEach(function (key) {
            var el = document.getElementById('adv-' + pair[0] + '-' + key);
            if (composite) el.value = 'omit';
            else if (el.disabled) el.value = advancedDefaults[pair[0]][key];
            el.disabled = composite;
            el.title = composite ? 'Set by the 3c method of the header' : '';
        });
    });
    refreshAdvanced();
}
window.lockCompositeAdvanced = lockCompositeAdvanced;

function refreshAdvanced() {
    ['optimization', 'singlepoint'].forEach(function (stage) {
        var solvation = document.getElementById('adv-' + stage + '-solvation');
        document.getElementById('adv-' + stage + '-solvent').disabled = solvation.disabled || solvation.value === 'omit';
    });
    if (!document.getElementById('adv-optimization-grid').value) return;
    var orca = document.getElementById('orcaVersion').value;
    document.getElementById('advSummary').textContent = advancedSummary(advancedSettings()) +
        (orca ? ' · ORCA ' + orca : '');
}

async function fetchAdvancedDefaults() {
    try {
        var data = await apiJSON(null, '/api/advanced-defaults');
        document.querySelectorAll('#submitAdvanced [id^="adv-"]').forEach(function (el) {
            var parts = el.id.split('-');
            var choices = data.choices[parts[2]];
            if (choices) {
                el.innerHTML = choices.map(function (c) {
                    return '<option value="' + escHtml(c) + '">' + escHtml(c === 'omit' ? 'ORCA default' : c) + '</option>';
                }).join('');
            }
            el.value = data.advanced[parts[1]][parts[2]];
        });
        document.getElementById('imagFreqTolerance').value = data.imag_freq_tolerance;
        var orca = document.getElementById('orcaVersion');
        orca.innerHTML = data.orca_versions.map(function (v) {
            return '<option value="' + escHtml(v) + '">' + escHtml(v) + '</option>';
        }).join('');
        orca.value = data.orca_version;
        advancedDefaults = data.advanced;
        refreshAdvanced();
        if (window.refreshCategoryDetails) window.refreshCategoryDetails();
    } catch (err) {
        console.warn('Failed to load the Advanced defaults:', err);
    }
}

document.querySelectorAll('#submitAdvanced [id^="adv-"], #orcaVersion').forEach(function (el) {
    el.addEventListener('change', refreshAdvanced);
    el.addEventListener('input', refreshAdvanced);
});

// Cache so the manager and the submit form share one fetch
var headerCache = { defaults: [], custom: [] };

async function fetchHeaders() {
    try {
        var data = await apiJSON(null, '/api/headers');
        headerCache.defaults = data.defaults || [];
        headerCache.custom = data.custom || [];

        populateHeaderSelect(document.getElementById('headerConfsearch'),    'confsearch',    headerCache.defaults, headerCache.custom);
        populateHeaderSelect(document.getElementById('headerOptimization'),  'optimization',  headerCache.defaults, headerCache.custom);
        populateHeaderSelect(document.getElementById('headerSinglepoint'),   'singlepoint',   headerCache.defaults, headerCache.custom);
        if (extendMode) selectExtendHeaders(extendMode.info.headers);
        else if (submitDefaults) applySubmitDefaults(submitDefaults);
        if (window.refreshCategoryDetails) window.refreshCategoryDetails();
        renderHeadersList();
    } catch (err) {
        console.warn('Failed to load headers:', err);
        ['headerConfsearch', 'headerOptimization', 'headerSinglepoint'].forEach(function (id) {
            var sel = document.getElementById(id);
            sel.innerHTML = '<option value="">Default</option>';
        });
    }
}

// ── Headers manager (CRUD) ──────────────────────────────────────

var editingHeaderId = null;

function renderHeadersList() {
    var list = document.getElementById('headersList');
    var rows = [];

    headerCache.custom.forEach(function (c) {
        rows.push(
            '<div class="header-row">' +
                '<div class="id">#' + escHtml(c.id) + '</div>' +
                '<div class="kind">' + escHtml(c.kind || 'any') + '</div>' +
                '<div class="desc" title="' + escHtml(c.description || '') + '">' + escHtml(c.description || ('Header #' + c.id)) + '</div>' +
                '<div class="badges">' + (c.validated ? '<span class="badge badge-successful">validated</span>' : '') +
                    (c.legacy ? '<span class="badge badge-pending" title="Sets what Advanced owns; kept for running projects, not offered on the submit form.">legacy</span>' : '') + '</div>' +
                // Only admin writes headers; the server refuses anyone else.
                (ME.is_admin ? '<div class="actions">' +
                    '<button type="button" class="btn-mini" data-action="edit"   data-id="' + escHtml(c.id) + '">Edit</button>' +
                    '<button type="button" class="btn-mini danger" data-action="delete" data-id="' + escHtml(c.id) + '">Delete</button>' +
                '</div>' : '') +
            '</div>'
        );
    });

    if (rows.length === 0) {
        list.innerHTML = '<div class="empty-state">No headers yet'
            + (ME.is_admin ? ' — click "+ New Header" to create one.' : '.') + '</div>';
    } else {
        list.innerHTML = rows.join('');
    }

    // Wire row buttons
    list.querySelectorAll('button[data-action]').forEach(function (btn) {
        btn.addEventListener('click', function () {
            var action = btn.dataset.action;
            var id = btn.dataset.id;
            if (action === 'edit')        { openHeaderEditor(parseInt(id, 10)); }
            else if (action === 'delete') { deleteHeader(parseInt(id, 10)); }
        });
    });
}

function openHeaderEditor(id) {
    editingHeaderId = id;
    var editor = document.getElementById('headerEditor');
    var title  = document.getElementById('headerEditorTitle');
    var kindEl = document.getElementById('headerKind');
    var descEl = document.getElementById('headerDescription');
    var textEl = document.getElementById('headerText');
    var fb     = document.getElementById('headerFeedback');
    fb.textContent = '';
    fb.className = 'submit-feedback';

    if (id == null) {
        title.textContent = 'New Header';
        kindEl.value = '';
        descEl.value = '';
        textEl.value = '';
    } else {
        var h = headerCache.custom.find(function (c) { return c.id === id; });
        if (!h) return;
        title.textContent = 'Edit Header #' + id;
        kindEl.value = h.kind || '';
        descEl.value = h.description || '';
        textEl.value = h.text || '';
    }
    editor.classList.add('open');
}

function closeHeaderEditor() {
    document.getElementById('headerEditor').classList.remove('open');
    editingHeaderId = null;
}

async function saveHeader() {
    var fb = document.getElementById('headerFeedback');
    fb.textContent = '';
    fb.className = 'submit-feedback';

    var body = {
        header_text: document.getElementById('headerText').value,
        description: document.getElementById('headerDescription').value || null,
        kind:        document.getElementById('headerKind').value || null,
    };
    if (!body.header_text.trim()) {
        fb.textContent = 'Header text is required.';
        fb.className = 'submit-feedback error';
        return;
    }

    try {
        var url    = editingHeaderId == null ? '/api/headers' : ('/api/headers/' + editingHeaderId);
        var method = editingHeaderId == null ? 'POST'         : 'PUT';
        var out = await sendJSON(method, url, body, 'Saving header…');
        var data = out.data;
        if (out.ok && data.copied) {
            // The old header stays as it ran; the editor now edits the copy.
            editingHeaderId = data.id;
            document.getElementById('headerEditorTitle').textContent = 'Edit Header #' + data.id;
            fb.textContent = 'In use; saved as new header #' + data.id;
            fb.className = 'submit-feedback success';
            await fetchHeaders();
        } else if (out.ok) {
            fb.textContent = (editingHeaderId == null ? 'Created' : 'Updated') + ' header #' + data.id;
            fb.className = 'submit-feedback success';
            await fetchHeaders();
            setTimeout(closeHeaderEditor, 600);
        } else {
            fb.textContent = out.status ? 'Error: ' + (detailText(data.detail) || ('HTTP ' + out.status)) : data.detail;
            fb.className = 'submit-feedback error';
        }
    } catch (err) {
        fb.textContent = 'Network error: ' + err.message;
        fb.className = 'submit-feedback error';
    }
}

async function deleteHeader(id) {
    if (!confirm('Delete header #' + id + '? This cannot be undone.')) return;
    try {
        var out = await sendJSON('DELETE', '/api/headers/' + id, undefined, 'Deleting header…');
        if (out.ok) {
            await fetchHeaders();
        } else {
            alert(out.status ? 'Cannot delete: ' + (out.data.detail || 'unknown error') : out.data.detail);
        }
    } catch (err) {
        alert('Network error: ' + err.message);
    }
}

// Headers manager buttons
(function () {
    document.getElementById('newHeaderBtn').addEventListener('click', function () { openHeaderEditor(null); });
    document.getElementById('saveHeaderBtn').addEventListener('click', saveHeader);
    document.getElementById('cancelHeaderBtn').addEventListener('click', closeHeaderEditor);
})();

// ── Submit form ──────────────────────────────────────────────────

// Kept across a sign-in: the filled fields (locked and read-only ones are the page's own) and the Extend target.
var SUBMIT_FORM_KEY = 'autodft_submit_form';

function saveSubmitForm() {
    var fields = {};
    [].forEach.call(document.getElementById('submitForm').elements, function (el) {
        if (!el.id || el.disabled || el.readOnly) return;
        if (el.type === 'checkbox') fields[el.id] = el.checked;
        else if (el.value !== '') fields[el.id] = el.value;
    });
    try {
        sessionStorage.setItem(SUBMIT_FORM_KEY, JSON.stringify({
            fields: fields, extend: extendMode ? extendMode.project : null, dirty: Object.keys(submitDirty) }));
    } catch (_) {}
}

// Once, after whoami and the header and Advanced selects are filled.
async function restoreSubmitForm() {
    var saved = null;
    try { saved = JSON.parse(sessionStorage.getItem(SUBMIT_FORM_KEY)); } catch (_) {}
    if (saved && saved.fields) {
        (saved.dirty || []).forEach(function (id) { submitDirty[id] = true; });
        if (saved.extend) await enterExtendMode(saved.extend);
        Object.keys(saved.fields).forEach(function (id) {
            var el = document.getElementById(id);
            if (!el || el.disabled || el.readOnly) return;
            if (el.type === 'checkbox') el.checked = !!saved.fields[id];
            else el.value = saved.fields[id];
            el.dispatchEvent(new Event(el.type === 'checkbox' || el.tagName === 'SELECT' ? 'change' : 'input'));
        });
    }
    // Only now: a reload mid-restore finds it again.
    try { sessionStorage.removeItem(SUBMIT_FORM_KEY); } catch (_) {}
    await fetchSubmitDefaults();
}
