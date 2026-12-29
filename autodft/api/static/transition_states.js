// ── Project Overview > Transition states subpage ────────────────

// species: /ts/species; candidates: /ts/candidates of the picked reactants; open: {id: detail} of the open cards.
// viewers: {element id: {viewer, label}} of the mode views; preview: the preview's viewer.
// modeTokens: {card id: n}, the latest Mode click of each card; an older one drops its result.
var tsState = { project: null, species: null, reactions: null, candidates: null, open: {}, unit: 'kcal',
                viewers: {}, preview: null, deleting: null, modeTokens: {} };

var TS_OPEN_SHELL = 'Open-shell singlet side: barriers from restricted references are unreliable ' +
                    '(broken-symmetry UKS is out of scope).';

// A viewer stops animating and lets its WebGL context go.
function tsReleaseViewer(viewer) {
    try { viewer.stopAnimate(); } catch (_) {}
    try { viewer.clear(); } catch (_) {}
}

function tsDropViewer(vid) {
    if (tsState.viewers[vid]) tsReleaseViewer(tsState.viewers[vid].viewer);
    delete tsState.viewers[vid];
}

// Every 3D view of the page: on leaving it and on a project switch.
function tsStopViewers() {
    Object.keys(tsState.viewers).forEach(tsDropViewer);
    if (tsState.preview) tsReleaseViewer(tsState.preview);
    tsState.preview = null;
}

function tsApi(path) {
    return '/api/projects/' + projectPath(tsState.project) + '/ts' + path;
}

// The loaded reactions if they are the selected project's.
function tsShown() {
    var sel = document.getElementById('projectSelectTS');
    return tsState.project === (sel ? sel.value : currentProject) ? tsState.reactions : null;
}

// A kcal/mol value in the selected unit, without the unit.
function tsEnergy(kcal, unitKey) {
    if (kcal === null || kcal === undefined) return '—';
    var u = SA_UNITS[unitKey] || SA_UNITS.kcal;
    return fmtFixed(kcal / SA_UNITS.kcal.scale * u.scale, unitKey === 'eV' ? 3 : unitKey === 'kJ' ? 1 : 2);
}

function tsUnitLabel(unitKey) {
    return (SA_UNITS[unitKey] || SA_UNITS.kcal).label;
}

function tsImag(cm) {
    return cm === null || cm === undefined ? '—' : Math.round(Math.abs(cm)) + 'i';
}

function tsSpeciesText(s) {
    return 'mol ' + s.molecule_id + ' ' + s.description + '  ' + s.smiles + '  (' + s.formula + ', ' +
           s.charge + ', M' + s.multiplicity + ')';
}

function tsFamilyText(f) {
    var h = f.headers || {};
    function label(stage) {
        var x = h[stage] || {};
        return x.label || (x.id == null ? '–' : 'header ' + x.id);
    }
    return label('optimization') + ' // ' + label('singlepoint') + ' · ORCA ' + f.orca_version + ' · ' +
           f.species.length + ' species';
}

// Whether a side of two open-shell species meets a singlet TS (design 1.1.1).
function tsOpenShellSinglet(multiplicity, sides) {
    return multiplicity === 1 && sides.some(function (side) {
        return side.length === 2 && side.every(function (s) { return s.multiplicity > 1; });
    });
}

function tsOptions(list, blank) {
    return (blank ? '<option value="">' + escHtml(blank) + '</option>' : '') + list.map(function (s) {
        return '<option value="' + escHtml(s.state_id) + '">' + escHtml(tsSpeciesText(s)) + '</option>';
    }).join('');
}

// ── New reaction form ──

function tsFamily() {
    var key = document.getElementById('tsFamily').value;
    return ((tsState.species || {}).families || []).filter(function (f) { return f.family === key; })[0] || null;
}

function tsReactantIds() {
    return ['tsReactant1', 'tsReactant2'].map(function (id) { return document.getElementById(id).value; })
        .filter(function (v) { return v; }).map(Number);
}

// The picked candidate {products, allowed, default, open_shell_singlet, existing}, or null.
function tsCandidate() {
    var key = document.getElementById('tsProduct').value;
    var c = tsState.candidates;
    if (!key || !c) return null;
    var list = key[0] === 's' ? c.singles : c.pairs;
    return list[parseInt(key.slice(1), 10)] || null;
}

// {multiplicity: reaction id} of the candidate's reactions create refuses as existing (409).
function tsTaken(c) {
    var out = {};
    (c.existing || []).forEach(function (e) { out[e.multiplicity] = e.reaction_id; });
    return out;
}

// Whether every allowed multiplicity already has its reaction.
function tsExists(c) {
    var taken = tsTaken(c);
    return c.allowed.every(function (m) { return taken[m] != null; });
}

function tsBody() {
    var c = tsCandidate();
    if (!c) return null;
    var body = { reactants: tsReactantIds(), products: c.products.map(function (p) { return p.state_id; }),
                 multiplicity: parseInt(document.getElementById('tsMult').value, 10) };
    var mapped = document.getElementById('tsMapped').value.trim();
    if (mapped) body.mapped_smiles = mapped;
    return body;
}

function tsArchived() {
    var meta = projectCache.find(function (p) { return p.name === tsState.project; }) || {};
    return !!meta.archived;
}

// want: the multiplicity to keep when allowed (default: the one shown).
function tsSyncForm(want) {
    var c = tsCandidate();
    var mult = document.getElementById('tsMult');
    var keep = want || mult.value;
    var taken = c ? tsTaken(c) : {};
    var free = c ? c.allowed.filter(function (m) { return taken[m] == null; }) : [];
    mult.innerHTML = c ? c.allowed.map(function (m) {
        return '<option value="' + m + '"' + (taken[m] != null ? ' disabled>' + m + ' (reaction #' +
               escHtml(taken[m]) + ' exists)' : '>' + m) + '</option>';
    }).join('') : '';
    if (free.length) {
        mult.value = free.indexOf(parseInt(keep, 10)) !== -1 ? keep
                   : String(free.indexOf(c.default) !== -1 ? c.default : free[0]);
    }
    mult.disabled = free.length < 2;
    var m = parseInt(mult.value, 10);
    var warn = c && c.open_shell_singlet && m === 1 ? '<div class="pp-summary pp-warn">⚠ ' + escHtml(TS_OPEN_SHELL) + '</div>' : '';
    if (c) {
        warn += '<div class="sa-card-note">Allowed TS multiplicities: ' + escHtml(c.allowed.join(', ')) +
                ' (the lowest is the default).' + (c.existing || []).map(function (e) {
                    return ' Reaction #' + escHtml(e.reaction_id) + ' exists at M ' + escHtml(e.multiplicity) + '.';
                }).join('') + '</div>';
    }
    document.getElementById('tsWarn').innerHTML = warn;
    document.getElementById('tsPreviewBtn').disabled = !free.length;
    tsRenderStructures();
    var start = document.getElementById('tsStartBtn');
    start.disabled = !free.length || !identityKnown || tsArchived();
    start.title = tsArchived() ? 'Project is archived — new reactions cannot start.' : '';
}

function tsClearPreview() {
    if (tsState.preview) tsReleaseViewer(tsState.preview);
    tsState.preview = null;
    document.getElementById('tsPreview').innerHTML = '';
}

function tsProductText(c) {
    var taken = tsTaken(c);
    return c.products.map(function (p) {
        return p.smiles + ' (mol ' + p.molecule_id + ' ' + p.description + ', M' + p.multiplicity + ')';
    }).join(' + ') + ' · TS M: ' + c.allowed.join(', ') + (c.open_shell_singlet ? ' ⚠ open-shell singlet' : '') +
        (tsExists(c) ? ' — reaction exists (#' + c.allowed.map(function (m) { return taken[m]; }).join(', #') + ')' : '');
}

// The product select: one option per candidate; one whose reaction exists at every allowed M is disabled.
function tsRenderProducts(c, text) {
    var sel = document.getElementById('tsProduct');
    sel.disabled = !c;
    if (!c) { sel.innerHTML = '<option value="">' + escHtml(text || '(pick a reactant first)') + '</option>'; return; }
    function group(title, list, prefix) {
        return list.length ? '<optgroup label="' + title + '">' + list.map(function (x, i) {
            return '<option value="' + prefix + i + '"' + (tsExists(x) ? ' disabled' : '') + '>' +
                   escHtml(tsProductText(x)) + '</option>';
        }).join('') + '</optgroup>' : '';
    }
    var n = c.singles.length + c.pairs.length;
    sel.innerHTML = '<option value="">' + (n ? '(pick a product)' : '(no matching product)') + '</option>' +
                    group('1 product', c.singles, 's') + group('2 products', c.pairs, 'p');
}

function tsStructCard(s) {
    var e = [['E(SP)', s.e_sp_eh], ['G', s.g_eh]].filter(function (x) { return x[1] != null; })
        .map(function (x) { return x[0] + ' ' + fmtFixed(x[1], 6) + ' Eh'; });
    return '<div class="ts-struct"><div class="struct" data-smiles="' + escHtml(s.smiles) + '"></div>' +
           '<div class="mono ts-struct-smiles">' + escHtml(s.smiles) + '</div>' +
           '<div class="sa-card-note">' + escHtml(s.description) + ' · M' + escHtml(s.multiplicity) + ' · mol ' +
           escHtml(s.molecule_id) + '</div>' + (e.length ? e : ['no energy']).map(function (x) {
               return '<div class="sa-card-note mono ts-struct-energy">' + escHtml(x) + '</div>';
           }).join('') + '</div>';
}

// 2D cards of the picked reactants → products (RDKit.js, as on the Molecules page).
function tsRenderStructures() {
    var f = tsFamily(), byId = {};
    (f ? f.species : []).forEach(function (s) { byId[s.state_id] = s; });
    var reactants = tsReactantIds().map(function (id) { return byId[id]; }).filter(Boolean);
    var c = tsCandidate();
    function side(list) { return list.map(tsStructCard).join('<div class="ts-struct-sign">+</div>'); }
    var host = document.getElementById('tsStructures');
    host.innerHTML = reactants.length ? side(reactants) +
        (c ? '<div class="ts-struct-sign">→</div>' + side(c.products) : '') : '';
    host.querySelectorAll('div.struct').forEach(function (div) { drawStructureInto(div, div.dataset.smiles); });
}

function tsFillReactants() {
    var f = tsFamily();
    var list = f ? f.species : [];
    ['tsReactant1', 'tsReactant2'].forEach(function (id, i) {
        var sel = document.getElementById(id), keep = sel.value;
        sel.innerHTML = tsOptions(list, i ? '(none)' : '(pick a reactant)');
        if (list.some(function (s) { return String(s.state_id) === keep; })) sel.value = keep;
    });
}

// Products for the picked reactants; keep: the product key and multiplicity to restore.
async function tsLoadCandidates(keep) {
    var project = tsState.project;
    var ids = tsReactantIds();
    var feedback = document.getElementById('tsNewFeedback');
    tsState.candidates = null;
    tsClearPreview();
    feedback.textContent = '';
    feedback.className = 'submit-feedback';
    document.getElementById('tsCharge').textContent = '–';
    if (!ids.length) { tsRenderProducts(null); tsSyncForm(); return; }
    var sel = document.getElementById('tsProduct');
    tsRenderProducts(null, '(looking for products…)');
    tsRenderStructures();
    try {
        var c = await apiJSON('Looking for products…', tsApi('/candidates?reactants=' + ids.join(',')));
        if (tsState.project !== project || tsReactantIds().join(',') !== ids.join(',')) return;
        tsState.candidates = c;
        document.getElementById('tsCharge').textContent = c.charge + ' (' + c.formula + ')';
        tsRenderProducts(c);
        if (keep && keep.product) {
            var key = tsCandidateKeys(c).filter(function (k) { return k[1] === keep.product; })[0];
            var opt = key && sel.querySelector('option[value="' + key[0] + '"]');
            if (opt && !opt.disabled) sel.value = key[0];
        }
    } catch (err) {
        if (tsState.project !== project) return;
        tsRenderProducts(null, '(no products)');
        feedback.innerHTML = errHtml('Products: ', err);
        feedback.className = 'submit-feedback error';
    }
    tsSyncForm(keep && keep.mult);
}

function tsRenderForm(keep) {
    var sp = tsState.species;
    var fam = document.getElementById('tsFamily');
    var families = sp.families || [];
    fam.innerHTML = families.map(function (f) {
        return '<option value="' + escHtml(f.family) + '">' + escHtml(tsFamilyText(f)) + '</option>';
    }).join('') || '<option value="">(no species finished yet)</option>';
    if (keep.family && families.some(function (f) { return f.family === keep.family; })) fam.value = keep.family;
    var skipped = (sp.skipped || []).length
        ? '<details style="margin-top: 6px;"><summary style="cursor: pointer;">' + sp.skipped.length +
          ' state(s) cannot be picked</summary>' + sp.skipped.map(function (s) {
              return '<div>state ' + escHtml(s.state_id) + ': ' + escHtml(s.reason) + '</div>';
          }).join('') + '</details>'
        : '';
    document.getElementById('tsNewNote').innerHTML =
        'Only species of one method family (headers, Advanced settings, ORCA version) can react; products are ' +
        'listed only when atoms, charge and spin match. One reaction per start; lists go through the API or ' +
        '<code>autodft submit --reactions</code>.' + skipped;
    tsFillReactants();
    if (keep.r1) document.getElementById('tsReactant1').value = keep.r1;
    if (keep.r2) document.getElementById('tsReactant2').value = keep.r2;
    return tsLoadCandidates(keep);
}

// [[radio value, product state ids]] of every candidate.
function tsCandidateKeys(c) {
    function ids(x) { return x.products.map(function (p) { return p.state_id; }).join(','); }
    return c.singles.map(function (x, i) { return ['s' + i, ids(x)]; })
        .concat(c.pairs.map(function (x, i) { return ['p' + i, ids(x)]; }));
}

// The picks to restore after a reload; the product by its state ids, not its place in the list.
function tsFormSnapshot() {
    var c = tsCandidate();
    return { family: document.getElementById('tsFamily').value,
             r1: document.getElementById('tsReactant1').value, r2: document.getElementById('tsReactant2').value,
             product: c ? c.products.map(function (p) { return p.state_id; }).join(',') : null,
             mult: document.getElementById('tsMult').value };
}

// ── Preview (3D: active bonds as red cylinders, broken ones dashed) ──

function tsAtoms(xyz) {
    var lines = String(xyz).trim().split(/\r?\n/);
    var n = parseInt(lines[0], 10);
    return lines.slice(2, 2 + n).map(function (l) {
        var t = l.trim().split(/\s+/);
        return { el: t[0], x: parseFloat(t[1]), y: parseFloat(t[2]), z: parseFloat(t[3]) };
    });
}

function tsBondList(p, key) {
    return (p[key] || []).length ? p[key].map(function (b) { return escHtml(b.label); }).join(', ') : '—';
}

function tsRenderPreview(p) {
    var xyz = p.endpoints.reactant || p.endpoints.start;
    var end = p.endpoints.reactant ? 'the reactant end' : 'the start of the constrained optimisation that builds the reactant end';
    var warn = (p.warnings || []).map(function (w) {
        return '<div class="pp-summary pp-warn">⚠ ' + escHtml(w) + '</div>';
    }).join('');
    document.getElementById('tsPreview').innerHTML =
        '<div class="pp-summary">' + escHtml(p.kind.replace('to', ' → ')) + ' · ' + escHtml(p.formula) +
        ' · charge ' + escHtml(p.charge) + ' · M ' + escHtml(p.multiplicity) + ' · ORCA ' + escHtml(p.orca_version) +
        ' · NEB at ' + (p.neb_level === 'gfn2' ? 'GFN2-xTB' : 'g-xTB') + ' · ' + escHtml(p.n_matches) +
        ' match(es), ' + escHtml(p.n_rearrangements) + ' rearrangement(s)</div>' +
        '<div class="pp-summary">formed <b>' + tsBondList(p, 'formed') + '</b> · broken <b>' +
        tsBondList(p, 'broken') + '</b></div>' + warn +
        (xyz ? '<div class="sa-card-note">3D: ' + end + ' (before g-xTB); formed bonds red, broken ones red dashed.</div>' +
               '<div id="tsPreviewViewer" class="density-viewer" style="height: 360px;"></div>' : '');
    if (xyz) tsDrawPreview(xyz, p);
}

async function tsDrawPreview(xyz, p) {
    var el = document.getElementById('tsPreviewViewer');
    if (!webglAvailable()) {
        el.outerHTML = '<div class="pp-waiting pp-warn">This browser cannot show 3D views (WebGL is unavailable).</div>';
        return;
    }
    try {
        var $3D = await load3Dmol();
        if (document.getElementById('tsPreviewViewer') !== el) return;
        var atoms = tsAtoms(xyz);
        if (tsState.preview) tsReleaseViewer(tsState.preview);
        var viewer = tsState.preview = $3D.createViewer(el, { backgroundColor: 'white' });
        viewer.addModel(xyz, 'xyz');
        viewer.setStyle({}, { stick: { radius: 0.12 }, sphere: { scale: 0.22 } });
        var labelled = {};
        [['formed', false], ['broken', true]].forEach(function (kind) {
            (p[kind[0]] || []).forEach(function (b) {
                var a = atoms[b.atoms[0]], c = atoms[b.atoms[1]];
                viewer.addCylinder({ start: { x: a.x, y: a.y, z: a.z }, end: { x: c.x, y: c.y, z: c.z },
                                     radius: 0.09, color: 'red', dashed: kind[1], fromCap: 1, toCap: 1 });
                b.atoms.forEach(function (i) {
                    if (labelled[i]) return;
                    labelled[i] = true;
                    viewer.addLabel(p.symbols[i] + (i + 1), { position: atoms[i], fontSize: 11,
                        fontColor: 'black', backgroundColor: 'white', backgroundOpacity: 0.7 });
                });
            });
        });
        viewer.zoomTo();
        viewer.render();
    } catch (e) {
        if (document.getElementById('tsPreviewViewer') === el) {
            el.outerHTML = '<div class="pp-waiting pp-warn">' + escHtml('3D view failed: ' + e.message) + '</div>';
        }
    }
}

async function tsPreview() {
    var body = tsBody();
    if (!body) return;
    var feedback = document.getElementById('tsNewFeedback');
    var project = tsState.project;
    tsClearPreview();
    feedback.textContent = '';
    feedback.className = 'submit-feedback';
    var out;
    try { out = await sendJSON('POST', tsApi('/preview'), body, 'Mapping the reaction…'); }
    catch (err) { out = { ok: false, status: 0, data: { detail: err.message } }; }
    if (tsState.project !== project) return;
    if (!out.ok) {
        feedback.textContent = 'Preview: ' + (detailText(out.data.detail) || 'HTTP ' + out.status);
        feedback.className = 'submit-feedback error';
        return;
    }
    tsRenderPreview(out.data);
}

async function tsStart() {
    var body = tsBody();
    if (!body) return;
    var btn = document.getElementById('tsStartBtn');
    var feedback = document.getElementById('tsNewFeedback');
    var project = tsState.project;
    btn.disabled = true;
    feedback.textContent = 'Starting…';
    feedback.className = 'submit-feedback';
    var out;
    try { out = await sendJSON('POST', tsApi(''), body, 'Starting the TS search…'); }
    catch (err) { out = { ok: false, status: 0, data: { detail: err.message } }; }
    if (tsState.project !== project) return;
    tsSyncForm();
    if (!out.ok) {
        feedback.textContent = detailText(out.data.detail) || 'HTTP ' + out.status;
        feedback.className = 'submit-feedback error';
        return;
    }
    var row = (out.data.created || [])[0] || {};
    feedback.textContent = 'Reaction #' + row.id + ' created; the controller maps it on its next tick.';
    feedback.className = 'submit-feedback success';
    invalidateProjects();
    // No product stays picked: a second click would start the same reaction again.
    tsLoadCandidates().then(function () {
        feedback.textContent = 'Reaction #' + row.id + ' created; the controller maps it on its next tick.';
        feedback.className = 'submit-feedback success';
    });
    await tsLoadReactions().catch(ignoreAbort);
}

// ── Reactions table ──

function tsIrcCell(r) {
    var v = r.summary.irc;
    if (v === 'ok') return '<span style="color: var(--green);">✓</span>';
    if (v) return '<span class="pp-warn">' + escHtml(v) + '</span>';
    return r.status === 'running' || r.status === 'created' ? '…' : '—';
}

function tsStageCell(r) {
    var t = r.tasks || {};
    var html = badge(r.status) + ' ' + escHtml(r.stage) +
               (t.total ? ' <span class="sa-metric-sub">(' + t.successful + '/' + t.total + ' tasks)</span>' : '');
    if (r.stage === 'done' && r.summary.conformers) html += ' <span class="sa-metric-sub">' + r.summary.conformers + ' conf</span>';
    if (r.error) html += '<div class="pp-warn" style="font-size: 0.78rem;">' + escHtml(r.error) + '</div>';
    if (r.flag) html += '<div class="pp-warn" style="font-size: 0.78rem;">flag: ' + escHtml(r.flag) + '</div>';
    return html;
}

function tsRow(r, unitKey) {
    var s = r.summary;
    var open = !!tsState.open[r.id];
    var title = s.no_barrier ? ' title="' + escHtml('No barrier: ' + s.no_barrier) + '"' : '';
    return '<tr data-ts-id="' + escHtml(r.id) + '">' +
           '<td class="mono">' + escHtml(r.id) + '</td>' +
           '<td class="mono" style="word-break: break-all; max-width: 280px;">' + escHtml(r.reaction) + '</td>' +
           '<td>' + escHtml(r.multiplicity) + '</td>' +
           '<td>' + tsStageCell(r) + '</td>' +
           '<td class="mono"' + title + '>' + tsEnergy(s.dG_fwd_kcal, unitKey) + '</td>' +
           '<td class="mono">' + tsEnergy(s.dE_fwd_kcal, unitKey) + '</td>' +
           '<td class="mono">' + tsEnergy(s.dG_rev_kcal, unitKey) + '</td>' +
           '<td class="mono">' + tsEnergy(s.dG_r_kcal, unitKey) + '</td>' +
           '<td class="mono">' + tsImag(s.imaginary_cm) + '</td>' +
           '<td>' + tsIrcCell(r) + '</td>' +
           '<td>' + escHtml(r.neb_level) + (s.neb_barrier_kcal != null
               ? ' <span class="sa-metric-sub">' + tsEnergy(s.neb_barrier_kcal, unitKey) + '</span>' : '') + '</td>' +
           '<td style="white-space: nowrap;">' +
           '<button type="button" class="btn-mini ts-open" data-ts-id="' + escHtml(r.id) + '">' +
           (open ? 'Hide' : 'Details') + '</button> ' +
           (r.status === 'failed' ? '<button type="button" class="btn-mini ts-retry" data-ts-id="' + escHtml(r.id) +
                                    '">Retry</button> ' : '') +
           '<button type="button" class="btn-mini danger ts-delete" data-ts-id="' + escHtml(r.id) + '">Delete</button>' +
           '</td></tr>';
}

function tsTable(rows, unitKey) {
    if (!rows.length) {
        return '<div class="sa-card"><div class="sa-col-title">Reactions</div>' +
               '<div class="sa-card-note">No transition-state reactions in this project yet.</div></div>';
    }
    var u = escHtml(tsUnitLabel(unitKey));
    return '<div class="sa-card" id="tsReactions"><div class="sa-col-title">Reactions</div>' +
           '<div class="table-scroll" style="max-height: none;"><table><thead><tr><th>#</th><th>Reaction</th><th>M</th>' +
           '<th>Stage</th><th>ΔG‡ fwd (' + u + ')</th><th>ΔE‡ fwd</th><th>ΔG‡ rev</th><th>ΔG<sub>r</sub></th>' +
           '<th>ν‡ (cm⁻¹)</th><th>IRC</th><th>NEB</th><th></th></tr></thead>' +
           '<tbody id="tsReactionsBody">' + rows.map(function (r) { return tsRow(r, unitKey); }).join('') +
           '</tbody></table></div></div>';
}

// ── Reaction card ──

function tsBarrierItems(side, keys, unitKey) {
    var b = side || {};
    return keys.map(function (k) {
        var note = '';
        if (k[1] === 'dG_kcal' && b.correction_kcal) {
            note = 'incl. ' + tsEnergy(b.correction_kcal, unitKey) + ' (1 M standard state); raw ' +
                   tsEnergy(b.dG_raw_kcal, unitKey);
        }
        return { label: k[0], valueHtml: tsEnergy(b[k[1]], unitKey) + ' <span class="sa-metric-sub">' +
                 escHtml(tsUnitLabel(unitKey)) + '</span>', note: note };
    });
}

// R ─ TS ─ P levels of ΔG (ΔE when no ΔG), relative to the separated reactants.
function tsProfileSvg(b, unitKey) {
    var key = b.forward && b.forward.dG_kcal != null ? 'dG_kcal' : 'dE_kcal';
    var levels = [['R', 0], ['TS', (b.forward || {})[key]], ['P', (b.reaction || {})[key]]];
    var vals = levels.map(function (l) { return l[1]; }).filter(function (v) { return v != null; });
    if (vals.length < 2) return '';
    var W = 420, H = 170, T = 22, B = 28;
    var lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals);
    function py(v) { return T + (hi - v) / ((hi - lo) || 1) * (H - T - B); }
    var parts = [], prev = null;
    levels.forEach(function (l, i) {
        if (l[1] == null) return;
        var x0 = 20 + i * 140, x1 = x0 + 100, y = py(l[1]);
        if (prev) parts.push('<line x1="' + prev[0] + '" y1="' + prev[1].toFixed(1) + '" x2="' + x0 + '" y2="' +
                             y.toFixed(1) + '" stroke="var(--border)" stroke-dasharray="4 3"/>');
        parts.push('<line x1="' + x0 + '" y1="' + y.toFixed(1) + '" x2="' + x1 + '" y2="' + y.toFixed(1) +
                   '" stroke="var(--accent)" stroke-width="2.5"/>');
        parts.push('<text x="' + (x0 + 50) + '" y="' + (y - 6).toFixed(1) + '" text-anchor="middle" font-size="11" ' +
                   'fill="var(--text-secondary)">' + l[0] + ' ' + tsEnergy(l[1], unitKey) + '</text>');
        prev = [x1, y];
    });
    return '<div class="pp-plot"><div class="pp-plot-title">' + (key === 'dG_kcal' ? 'ΔG' : 'ΔE') +
           ' profile from the separated species (' + escHtml(tsUnitLabel(unitKey)) + ')</div>' +
           '<svg class="ts-profile-svg" viewBox="0 0 ' + W + ' ' + H + '" width="100%" style="max-width: 520px;" ' +
           'role="img" aria-label="energy profile">' + parts.join('') + '</svg></div>';
}

function tsNebSvg(neb, unitKey) {
    var pts = neb.interp && neb.interp.length ? neb.interp : neb.images;
    if (!pts || pts.length < 2) return '';
    var W = 420, H = 110, L = 8, R = 8, T = 8, B = 8;
    var ys = pts.map(function (p) { return p[1]; }).concat(neb.images.map(function (p) { return p[1]; }));
    var lo = Math.min.apply(null, ys), hi = Math.max.apply(null, ys);
    function px(f) { return L + f * (W - L - R); }
    function py(v) { return T + (hi - v) / ((hi - lo) || 1) * (H - T - B); }
    var line = pts.map(function (p) { return px(p[0]).toFixed(1) + ',' + py(p[1]).toFixed(1); }).join(' ');
    var dots = neb.images.map(function (p) {
        return '<circle cx="' + px(p[0]).toFixed(1) + '" cy="' + py(p[1]).toFixed(1) + '" r="2.5" fill="var(--accent)"/>';
    }).join('');
    return '<div class="pp-plot"><div class="pp-plot-title">' + (neb.level === 'gfn2' ? 'GFN2-xTB' : 'g-xTB') +
           ' NEB · barrier ' + tsEnergy(neb.barrier_kcal, unitKey) + ', reverse ' + tsEnergy(neb.reverse_kcal, unitKey) +
           ' ' + escHtml(tsUnitLabel(unitKey)) + ' (xTB, for comparison)</div>' +
           '<svg class="ts-neb-svg" viewBox="0 0 ' + W + ' ' + H + '" width="100%" style="max-width: 520px;" ' +
           'role="img" aria-label="NEB profile"><polyline fill="none" stroke="var(--accent)" stroke-width="1.5" points="' +
           line + '"/>' + dots + '</svg></div>';
}

function tsConformerRows(conformers, id, unitKey) {
    var gs = conformers.map(function (c) { return c.g; }).filter(function (g) { return g != null; });
    var gmin = gs.length ? Math.min.apply(null, gs) : null;
    return conformers.map(function (c) {
        var bonds = (c.active_bonds || []).map(function (b) {
            return escHtml(b.label) + ' ' + (b.length == null ? '–' : b.length.toFixed(2)) + ' Å';
        }).join('<br>');
        var irc = c.irc ? (c.irc.verdict === 'ok' ? '✓' : escHtml(c.irc.verdict || c.irc.status)) : '—';
        var tags = (c.reported ? ' <span class="badge badge-successful">reported</span>' : '') +
                   (c.duplicate ? ' <span class="badge badge-created">duplicate</span>' : '');
        var actions = c.xyz
            ? '<button type="button" class="btn-mini ts-mode-btn" data-ts-id="' + escHtml(id) + '" data-conf="' +
              escHtml(c.conformer) + '">Mode</button> <button type="button" class="btn-mini ts-xyz-btn" data-ts-id="' +
              escHtml(id) + '" data-conf="' + escHtml(c.conformer) + '">.xyz</button> '
            : '';
        actions += '<button type="button" class="btn-mini ts-file-btn" data-ts-id="' + escHtml(id) +
                   '" data-kind="out" data-task="' + escHtml(c.ts_opt_task_id) + '">.out</button>';
        return '<tr><td class="mono">' + escHtml(c.conformer) + tags + '</td><td>' + badge(c.status) + '</td>' +
               '<td class="mono">' + (c.e_sp == null ? '—' : fmtFixed(c.e_sp, 6)) + '</td>' +
               '<td class="mono">' + (c.g == null ? '—' : fmtFixed(c.g, 6)) + '</td>' +
               '<td class="mono">' + (c.g == null || gmin == null ? '—'
                   : tsEnergy((c.g - gmin) * SA_UNITS.kcal.scale, unitKey)) + '</td>' +
               '<td class="mono">' + tsImag(c.imaginary_cm) + '</td>' +
               '<td class="mono">' + (c.ts_character == null ? '—' : fmtFixed(c.ts_character, 2)) + '</td>' +
               '<td class="mono">' + (c.rmsd == null ? '—' : fmtFixed(c.rmsd, 3)) + '</td>' +
               '<td>' + irc + '</td><td class="mono" style="font-size: 0.75rem;">' + (bonds || '—') + '</td>' +
               '<td style="white-space: nowrap;">' + actions + '</td></tr>';
    }).join('');
}

function tsSpeciesLine(list) {
    return list.map(function (s) {
        return '<span class="mono">' + escHtml(s.smiles) + '</span> (mol ' + escHtml(s.molecule_id) + ' ' +
               escHtml(s.description) + ', M' + escHtml(s.multiplicity) + ', conformer ' + escHtml(s.conformer) +
               (s.pinned === false ? ', <span class="pp-warn">not the geometry it was built on</span>' : '') + ')';
    }).join(' + ');
}

function tsCard(d, unitKey) {
    var res = d.results || {};
    var b = res.barriers;
    var notes = [];
    if (d.error) notes.push('<div class="pp-summary pp-warn">Error: ' + escHtml(d.error) + '</div>');
    if (d.flag) notes.push('<div class="pp-summary pp-warn">Flag: ' + escHtml(d.flag) + '</div>');
    if (!d.flag && (res.no_barrier || d.summary.no_barrier)) {
        notes.push('<div class="pp-summary">No barrier yet: ' + escHtml(res.no_barrier || d.summary.no_barrier) + '</div>');
    }
    (d.summary.warnings || []).forEach(function (w) { notes.push('<div class="pp-summary pp-warn">⚠ ' + escHtml(w) + '</div>'); });
    var sp = res.species || {};
    if (tsOpenShellSinglet(d.multiplicity, [sp.reactants || [], sp.products || []])) {
        notes.push('<div class="pp-summary pp-warn">⚠ ' + escHtml(TS_OPEN_SHELL) + '</div>');
    }
    if (d.archived) notes.push('<div class="pp-waiting">Archived: raw outputs removed; files may be gone.</div>');
    var species = sp.reactants ? '<div class="pp-summary">' + tsSpeciesLine(sp.reactants) + ' → ' +
                                 tsSpeciesLine(sp.products || []) + '</div>' : '';
    var energies = '';
    if (b) {
        energies = '<div class="sa-grid">' +
            renderSaColumn('Forward', tsBarrierItems(b.forward, [['ΔG‡', 'dG_kcal'], ['ΔE‡', 'dE_kcal']], unitKey)) +
            renderSaColumn('Reverse', tsBarrierItems(b.reverse, [['ΔG‡', 'dG_kcal'], ['ΔE‡', 'dE_kcal']], unitKey)) +
            renderSaColumn('Reaction', tsBarrierItems(b.reaction, [['ΔG_r', 'dG_kcal'], ['ΔE_r', 'dE_kcal']], unitKey)) +
            '</div><div class="sa-card-note">' + (b.solvated
                ? 'Implicit solvation: ΔG carries RT ln 24.46 per extra species (1 atm → 1 M, ' + escHtml(b.temperature_k) + ' K).'
                : 'Gas phase: no standard-state correction.') + '</div>' + tsProfileSvg(b, unitKey);
    }
    var neb = res.neb ? tsNebSvg(res.neb, unitKey) : '';
    var conformers = (res.conformers || []).length
        ? '<div class="sa-col-title" style="margin-top: 14px;">TS conformers</div><div class="table-scroll" style="max-height: none;">' +
          '<table><thead><tr><th>#</th><th>Status</th><th>E(sp) Eh</th><th>G Eh</th><th>ΔG (' +
          escHtml(tsUnitLabel(unitKey)) + ')</th><th>ν‡ (cm⁻¹)</th><th>Character</th><th>RMSD Å</th><th>IRC</th>' +
          '<th>Active bonds</th><th></th></tr></thead><tbody>' + tsConformerRows(res.conformers, d.id, unitKey) +
          '</tbody></table></div>'
        : '<div class="pp-waiting">No TS conformer yet.</div>';
    var files = ['xyz', 'out', 'mep', 'interp', 'irc'].map(function (k) {
        var label = { xyz: 'TS .xyz', out: '.out', mep: 'MEP trj', interp: 'NEB .interp', irc: 'IRC trj' }[k];
        return '<button type="button" class="btn-mini ts-file-btn" data-ts-id="' + escHtml(d.id) + '" data-kind="' + k +
               '">' + label + '</button>';
    }).join(' ');
    var vid = 'tsModeViewer' + d.id;
    return '<div class="sa-card" data-ts-card="' + escHtml(d.id) + '"><div class="sa-card-head">' +
           '<span class="sa-mol-id">#' + escHtml(d.id) + '</span><span class="sa-smiles">' + escHtml(d.reaction) + '</span>' +
           '<span class="sa-metric-sub">' + escHtml(d.kind.replace('to', ' → ')) + ' · charge ' + escHtml(d.charge) +
           ' · M ' + escHtml(d.multiplicity) + ' · ORCA ' + escHtml(d.orca_version) + ' · NEB ' + escHtml(d.neb_level) +
           '</span><button type="button" class="btn-mini ts-open" data-ts-id="' + escHtml(d.id) + '">Hide</button></div>' +
           species + (d.mapped_smiles ? '<div class="pp-summary">Mapped SMILES <span class="mono">' +
           escHtml(d.mapped_smiles) + '</span></div>' : '') + notes.join('') + energies + neb + conformers +
           '<div class="sa-col-title" style="margin-top: 14px;">Imaginary mode</div>' +
           '<div class="sa-card-note" id="tsModeStatus' + escHtml(d.id) + '">' +
           (tsState.viewers[vid] ? escHtml(tsState.viewers[vid].label) : 'Mode on a conformer row animates its imaginary mode (read from its .out).') +
           '</div><div id="' + vid + '" class="density-viewer" style="height: 360px;' +
           (tsState.viewers[vid] ? '' : ' display: none;') + '"></div>' +
           '<div class="sa-col-title" style="margin-top: 14px;">Downloads</div><div class="sp-dens" style="justify-content: flex-start;">' + files +
           '</div><div class="sa-card-note" id="tsFileStatus' + escHtml(d.id) + '"></div></div>';
}

function tsRender() {
    var host = document.getElementById('tsCards');
    var unitKey = tsState.unit;
    // 3D viewers survive a redraw: their elements are moved into the new card.
    var keep = {};
    Object.keys(tsState.viewers).forEach(function (k) {
        var el = document.getElementById(k);
        if (el) keep[k] = el;
    });
    var open = (tsState.reactions || []).filter(function (r) { return tsState.open[r.id]; });
    host.innerHTML = tsTable(tsState.reactions || [], unitKey) + open.map(function (r) {
        var d = tsState.open[r.id];
        return d.id ? tsCard(d, unitKey) : '<div class="sa-card" data-ts-card="' + escHtml(r.id) + '">' + d.html + '</div>';
    }).join('');
    Object.keys(tsState.viewers).forEach(function (k) {
        var slot = document.getElementById(k);
        if (slot && keep[k]) slot.replaceWith(keep[k]);
        else tsDropViewer(k);
    });
    var meta = tsState.reactions && tsState.reactions.length
        ? tsState.reactions.length + ' reaction(s); barriers from the separated species; the reported TS = ' +
          'lowest-G conformer, barriers once its IRC confirms it'
        : '';
    document.getElementById('tsMeta').textContent = meta;
}

async function tsLoadDetail(id) {
    var project = tsState.project;
    try {
        var d = await apiJSON('Reading reaction #' + id + '…', tsApi('/' + id));
        if (tsState.project !== project || !tsState.open[id]) return;
        tsState.open[id] = d;
    } catch (err) {
        if (tsState.project !== project || !tsState.open[id]) return;
        tsState.open[id] = { html: '<div class="pp-waiting">' + errHtml('Could not load reaction #' + id + ': ', err) + '</div>' };
    }
    tsRender();
}

async function tsLoadReactions() {
    var project = tsState.project;
    var rows = await apiJSON('Reading reactions…', tsApi(''));
    if (tsState.project !== project) return;
    tsState.reactions = rows;
    Object.keys(tsState.open).forEach(function (id) {
        if (!rows.some(function (r) { return String(r.id) === id; })) delete tsState.open[id];
    });
    tsRender();
    await Promise.all(Object.keys(tsState.open).map(function (id) { return tsLoadDetail(id); }));
}

function tsToggle(id) {
    if (tsState.open[id]) {
        delete tsState.open[id];
        tsDropViewer('tsModeViewer' + id);
        tsRender();
        return;
    }
    tsState.open[id] = { html: '<div class="pp-waiting">Reading reaction #' + escHtml(id) + '…</div>' };
    tsRender();
    tsLoadDetail(id);
}

async function tsRetry(id) {
    var out;
    try { out = await sendJSON('POST', tsApi('/' + id + '/retry'), undefined, 'Retrying reaction #' + id + '…'); }
    catch (err) { out = { ok: false, status: 0, data: { detail: err.message } }; }
    if (!out.ok) { alert('Retry failed: ' + (detailText(out.data.detail) || 'HTTP ' + out.status)); return; }
    invalidateProjects();
    await tsLoadReactions().catch(ignoreAbort);
}

// Preview, typed reaction SMILES, delete (the molecule-wipe pattern).
async function tsPrepareDelete(id) {
    var slot = document.getElementById('tsDeleteSlot');
    var project = tsState.project;
    var res;
    try { res = await sendJSON('GET', tsApi('/' + id + '/delete-preview'), undefined, 'Measuring what a delete removes…'); }
    catch (err) {
        if (isAbort(err)) return;
        res = { ok: false, status: 0, data: { detail: err.message } };
    }
    if (tsState.project !== project) return;
    if (!res.ok) { alert('Could not load preview: ' + (detailText(res.data.detail) || res.status)); return; }
    var p = res.data;
    slot.innerHTML = '<div class="admin-confirm" id="tsDeleteBox"><div class="admin-summary">' +
        'This permanently deletes reaction #' + escHtml(id) + ' and its host molecule:\n  ' +
        escHtml(adminRowsLine(p.rows)) + '\n  raw data   ' + escHtml(atLeast(p.files) + p.files.human) + '</div>' +
        '<div class="form-row" style="margin-top: 10px;"><input type="text" id="tsDeleteConfirm" ' +
        'placeholder="Type the reaction SMILES: ' + escHtml(p.confirmation_required) + '" style="max-width: 420px;">' +
        '<button type="button" class="btn btn-danger" id="tsDeleteGo">Delete permanently</button>' +
        '<button type="button" class="btn" id="tsDeleteCancel">Cancel</button></div>' +
        '<div class="submit-feedback" id="tsDeleteFeedback"></div></div>';
    document.getElementById('tsDeleteCancel').addEventListener('click', function () { slot.innerHTML = ''; });
    document.getElementById('tsDeleteGo').addEventListener('click', async function () {
        var feedback = document.getElementById('tsDeleteFeedback');
        var typed = document.getElementById('tsDeleteConfirm').value;
        if (typed !== p.confirmation_required) {
            feedback.textContent = 'Type the reaction SMILES exactly to confirm.';
            feedback.className = 'submit-feedback error';
            return;
        }
        this.disabled = true;
        var out;
        try { out = await sendJSON('POST', tsApi('/' + id + '/delete'), { confirm: typed }, 'Deleting reaction #' + id + '…'); }
        catch (err) { out = { ok: false, status: 0, data: { detail: err.message } }; }
        if (!out.ok) {
            feedback.textContent = detailText(out.data.detail) || 'HTTP ' + out.status;
            feedback.className = 'submit-feedback error';
            this.disabled = false;
            return;
        }
        invalidateProjects();
        slot.innerHTML = '';
        delete tsState.open[id];
        tsDropViewer('tsModeViewer' + id);
        await tsLoadReactions().catch(ignoreAbort);
    });
}

// ── Downloads and the imaginary mode ──

function tsDownload(id, kind, task) {
    var url = tsApi('/' + id + '/files/' + kind) + (task ? '?task_id=' + encodeURIComponent(task) : '');
    return downloadProbed('Downloading ' + kind + '…', url, document.getElementById('tsFileStatus' + id));
}

function tsConformer(id, n) {
    var d = tsState.open[id];
    return ((d && d.results && d.results.conformers) || []).filter(function (c) { return String(c.conformer) === String(n); })[0];
}

// A conformer's geometry from the cached results, saved as a file.
function tsSaveXyz(id, n) {
    var c = tsConformer(id, n);
    if (!c || !c.xyz) return;
    var a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([c.xyz], { type: 'text/plain' }));
    a.download = 'ts' + id + '_conf' + n + '.xyz';
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(function () { URL.revokeObjectURL(a.href); }, 1000);
}

// The most negative mode of the last frequency block of an ORCA output: {freq, mode [[dx, dy, dz]...]}.
function tsImaginaryMode(out) {
    var lines = String(out).split(/\r?\n/);
    function last(title, from) {
        for (var i = lines.length - 1; i >= from; i--) if (lines[i].indexOf(title) !== -1) return i;
        return -1;
    }
    var f = last('VIBRATIONAL FREQUENCIES', 0);
    if (f < 0) return null;
    var m = last('NORMAL MODES', f);
    var freqs = {}, k = -1;
    for (var i = f + 1; i < (m < 0 ? lines.length : m); i++) {
        var r = /^\s*(\d+):\s*(-?\d+\.\d+)/.exec(lines[i]);
        if (!r) continue;
        freqs[r[1]] = parseFloat(r[2]);
        if (freqs[r[1]] < 0 && (k < 0 || freqs[r[1]] < freqs[k])) k = parseInt(r[1], 10);
    }
    if (m < 0 || k < 0) return null;
    var cols = null, vec = [];
    for (var j = m + 1; j < lines.length; j++) {
        var line = lines[j].trim();
        if (!line) continue;
        var t = line.split(/\s+/);
        if (t.every(function (x) { return /^\d+$/.test(x); })) { cols = t.map(Number); continue; }
        if (!cols) continue;
        if (!/^\d+$/.test(t[0]) || t.length !== cols.length + 1) break;
        var c = cols.indexOf(k);
        if (c !== -1) vec[parseInt(t[0], 10)] = parseFloat(t[c + 1]);
    }
    if (!vec.length || vec.length % 3) return null;
    var mode = [];
    for (var a = 0; a < vec.length; a += 3) mode.push([vec[a], vec[a + 1], vec[a + 2]]);
    return { freq: freqs[k], mode: mode };
}

// One period of the mode as multi-frame xyz, largest displacement 0.5 Å.
function tsModeFrames(xyz, mode, frames) {
    var atoms = tsAtoms(xyz);
    var big = Math.max.apply(null, mode.map(function (v) { return Math.hypot(v[0], v[1], v[2]); })) || 1;
    var out = [];
    for (var f = 0; f < frames; f++) {
        var s = 0.5 / big * Math.sin(2 * Math.PI * f / frames);
        out.push(atoms.length + '\nframe ' + f + '\n' + atoms.map(function (a, i) {
            return a.el + ' ' + (a.x + s * mode[i][0]).toFixed(5) + ' ' + (a.y + s * mode[i][1]).toFixed(5) + ' ' +
                   (a.z + s * mode[i][2]).toFixed(5);
        }).join('\n'));
    }
    return out.join('\n') + '\n';
}

// The conformer's mode from the payload; read from its .out for a payload collected before the mode was stored.
async function tsModeOf(id, c) {
    if (c.mode) return { freq: c.imaginary_cm, mode: c.mode };
    var resp = await loadingFetch('Reading the imaginary mode…',
        tsApi('/' + id + '/files/out') + '?task_id=' + encodeURIComponent(c.ts_opt_task_id));
    if (!resp.ok) throw await apiError(resp);
    return tsImaginaryMode(await resp.text());
}

async function tsShowMode(id, n) {
    var c = tsConformer(id, n);
    var vid = 'tsModeViewer' + id;
    var status = document.getElementById('tsModeStatus' + id);
    if (!c || !c.xyz) return;
    if (!webglAvailable()) {
        status.className = 'pp-waiting pp-warn';
        status.textContent = 'This browser cannot show 3D views (WebGL is unavailable).';
        return;
    }
    var project = tsState.project;
    var token = tsState.modeTokens[id] = (tsState.modeTokens[id] || 0) + 1;
    status.className = 'sa-card-note';
    status.textContent = 'Reading the imaginary mode of conformer ' + n + '…';
    try {
        var lib = load3Dmol();
        var found = await tsModeOf(id, c);
        var $3D = await lib;
        if (tsState.modeTokens[id] !== token || currentRoute() !== 'projects.transition-states' ||
            tsState.project !== project || !tsState.open[id]) return;
        status = document.getElementById('tsModeStatus' + id);
        var el = document.getElementById(vid);
        if (!status || !el) return;
        if (!found || found.mode.length !== tsAtoms(c.xyz).length) {
            status.textContent = 'Conformer ' + n + ': no imaginary mode to animate.';
            return;
        }
        var label = 'Conformer ' + n + ' · ν‡ ' + tsImag(found.freq) + ' cm⁻¹ (displacements exaggerated)';
        el.style.display = '';
        // One viewer per card: Mode again swaps its frames.
        var viewer = tsState.viewers[vid] && tsState.viewers[vid].viewer;
        if (viewer) {
            viewer.stopAnimate();
            viewer.removeAllModels();
        } else {
            el.innerHTML = '';
            viewer = $3D.createViewer(el, { backgroundColor: 'white' });
        }
        viewer.addModelsAsFrames(tsModeFrames(c.xyz, found.mode, 20), 'xyz');
        viewer.setStyle({}, { stick: { radius: 0.12 }, sphere: { scale: 0.22 } });
        viewer.zoomTo();
        viewer.animate({ loop: 'forward', interval: 50 });
        viewer.render();
        tsState.viewers[vid] = { viewer: viewer, label: label };
        status.textContent = label;
    } catch (e) {
        status = document.getElementById('tsModeStatus' + id);
        if (status) status.innerHTML = errHtml('Imaginary mode: ', e);
    }
}

// ── Page load ──

async function loadTransitionStatesPage() {
    var sel  = document.getElementById('projectSelectTS');
    var name = sel ? sel.value : currentProject;
    var empty = document.getElementById('tsEmptyState');
    var body  = document.getElementById('tsBody');
    var same = tsState.project === name;
    var keep = same && tsState.species ? tsFormSnapshot() : {};
    tsState.species = tsState.reactions = tsState.candidates = null;
    if (!same) {
        tsStopViewers();
        tsState.open = {};
        document.getElementById('tsMapped').value = '';
        tsClearPreview();
        document.getElementById('tsNewFeedback').textContent = '';
        document.getElementById('tsDeleteSlot').innerHTML = '';
        // Nothing of the last project's form stays pickable.
        ['tsFamily', 'tsReactant1', 'tsReactant2'].forEach(function (id) {
            document.getElementById(id).innerHTML = '';
        });
        document.getElementById('tsCharge').textContent = '–';
        tsRenderProducts(null);
        tsSyncForm();
    }
    tsState.project = name;
    if (!name) {
        empty.style.display = 'block';
        body.style.display = 'none';
        return;
    }
    empty.style.display = 'none';
    body.style.display = 'block';
    var host = document.getElementById('tsCards');
    host.innerHTML = '<div class="empty-state" style="padding: 30px 0;">Reading reactions…</div>';
    try {
        var species = await apiJSON('Reading reactions…', tsApi('/species'));
        if (currentProject !== name || tsState.project !== name) return;
        tsState.species = species;
        var form = tsRenderForm(keep);
        await Promise.all([tsLoadReactions(), form]);
    } catch (err) {
        if (currentProject !== name || tsState.project !== name) return;
        host.innerHTML = '<div class="empty-state" style="padding: 30px 0;">' + errHtml('Error: ', err) + '</div>';
    }
}

(function () {
    document.getElementById('tsFamily').addEventListener('change', function () {
        tsFillReactants();
        tsLoadCandidates();
    });
    ['tsReactant1', 'tsReactant2'].forEach(function (id) {
        document.getElementById(id).addEventListener('change', function () { tsLoadCandidates(); });
    });
    document.getElementById('tsProduct').addEventListener('change', function () { tsClearPreview(); tsSyncForm(); });
    document.getElementById('tsMult').addEventListener('change', function () { tsClearPreview(); tsSyncForm(); });
    document.getElementById('tsMapped').addEventListener('input', tsClearPreview);
    document.getElementById('tsPreviewBtn').addEventListener('click', tsPreview);
    document.getElementById('tsStartBtn').addEventListener('click', tsStart);
    document.getElementById('tsUnit').addEventListener('change', function () {
        tsState.unit = this.value;
        if (tsShown()) tsRender();
    });
    document.getElementById('tsCards').addEventListener('click', function (e) {
        var btn = e.target.closest('button');
        if (!btn || !btn.dataset.tsId) return;
        var id = btn.dataset.tsId;
        if (btn.classList.contains('ts-open')) tsToggle(id);
        else if (btn.classList.contains('ts-retry')) tsRetry(id);
        else if (btn.classList.contains('ts-delete')) tsPrepareDelete(id);
        else if (btn.classList.contains('ts-mode-btn')) tsShowMode(id, btn.dataset.conf);
        else if (btn.classList.contains('ts-xyz-btn')) tsSaveXyz(id, btn.dataset.conf);
        else if (btn.classList.contains('ts-file-btn')) tsDownload(id, btn.dataset.kind, btn.dataset.task);
    });
})();
