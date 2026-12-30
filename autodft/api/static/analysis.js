// ── Project Overview > State Analysis subpage ───────────────────

// Cache the last analysis payload so flipping the toggle and
// changing the unit don't re-fetch. Cleared whenever the project
// changes. Backend ships every energy in Hartree; the frontend
// converts via fmtEnergy() below.
var saState = { project: null, payload: null, mode: 'lowest_energy', unit: 'kcal' };

// The loaded analysis if it is the selected project's.
function saShown() {
    var sel = document.getElementById('projectSelectSA');
    return saState.project === (sel ? sel.value : currentProject) ? saState.payload : null;
}

// Conversions from Hartree to each supported unit + per-unit
// precision for the displayed value.
var SA_UNITS = {
    'kcal': { label: 'kcal/mol',  scale: 627.5094740631,  digits: 2 },
    'eV':   { label: 'eV',        scale: 27.211386245988, digits: 3 },
    'kJ':   { label: 'kJ/mol',    scale: 2625.4996394799, digits: 1 },
    'Eh':   { label: 'Eh',        scale: 1.0,             digits: 5 },
};

function fmtFixed(value, digits) {
    if (value === null || value === undefined || Number.isNaN(value)) return '—';
    return Number(value).toFixed(digits);
}
function fmtEnergy(hartree, unitKey) {
    if (hartree === null || hartree === undefined) return '—';
    var u = SA_UNITS[unitKey] || SA_UNITS.kcal;
    return fmtFixed(hartree * u.scale, u.digits) + ' <span class="sa-metric-sub">' + u.label + '</span>';
}
function fmtVolts(v) {
    if (v === null || v === undefined) return '—';
    return fmtFixed(v, 3) + ' <span class="sa-metric-sub">V</span>';
}
function fmtRmsd(a) {
    if (a === null || a === undefined) return '—';
    return fmtFixed(a, 3) + ' Å';
}

function renderSaMetaLine(payload) {
    if (!payload) { document.getElementById('saMeta').innerHTML = ''; return; }
    var mecn = payload.solvation_mecn;
    var bits = [];
    bits.push('MeCN solvation: ' +
              (mecn ? '<span class="yes">detected</span>'
                    : '<span class="no">not detected — V vs SCE hidden</span>'));
    bits.push('SCE reference: ' + fmtFixed(payload.sce_ref, 2) + ' V (Pavlishchuk-Addison 2000)');
    if (payload.archived) {
        bits.push('<span class="yes">archived project</span> — energies from frozen CSV');
    }
    document.getElementById('saMeta').innerHTML = bits.join(' · ');
}

// Build one column of metrics. Each item: {label, valueHtml, note}.
function renderSaColumn(title, items) {
    var rows = items.map(function (it) {
        return '<div class="sa-metric">' +
               '<div class="sa-metric-label">' + symHtml(it.label) + '</div>' +
               '<div class="sa-metric-value">' + it.valueHtml + '</div>' +
               (it.note ? '<div class="sa-metric-sub">' + escHtml(it.note) + '</div>' : '') +
               '</div>';
    }).join('');
    return '<div class="sa-col">' +
           '<div class="sa-col-title">' + symHtml(title) + '</div>' +
           rows +
           '</div>';
}

// A method family: the molecule's states at one header set (confsearch/opt/SP ids).
function saFamilyLabel(m) {
    var ids = (m.header_ids || []).map(function (h) { return h == null ? '–' : h; });
    return 'S0 state ' + (m.state_id == null ? '–' : m.state_id) + ' · headers ' + ids.join('/');
}

function renderSaCards(payload, mode, unitKey) {
    var host = document.getElementById('saCards');
    if (!payload || !payload.molecules || payload.molecules.length === 0) {
        host.innerHTML = '<div class="empty-state" style="padding: 30px 0;">No molecules analysed yet.</div>';
        return;
    }
    var perMolecule = {};
    payload.molecules.forEach(function (m) { perMolecule[m.id] = (perMolecule[m.id] || 0) + 1; });
    host.innerHTML = payload.molecules.map(function (m) {
        var label = perMolecule[m.id] > 1 ? ' <span class="sa-smiles">(' + escHtml(saFamilyLabel(m)) + ')</span>' : '';
        if (!m.modes) {
            return '<div class="sa-card">' +
                   '<div class="sa-card-head">' +
                   '<span class="sa-mol-id">#' + escHtml(m.id) + '</span>' +
                   '<span class="sa-smiles">' + escHtml(m.smiles) + '</span>' + label +
                   '</div>' +
                   '<div class="sa-card-note">' + escHtml(m.note || 'No analysis available.') + '</div>' +
                   '</div>';
        }
        var ana = m.modes[mode] || m.modes.lowest_energy;
        var picks = ana.picks || {};
        var t   = ana.triplet || {};
        var ox  = ana.ox      || {};
        var red = ana.red     || {};

        // Triplet column — 3 rows: adiabatic, fwd reorg, bwd reorg.
        var tripletItems = [
            { label: 'Adiabatic ΔE(T1)',
              valueHtml: fmtEnergy(t.dE_adiabatic_h, unitKey),
              note: (picks.T1 ? '' : 'T1 state not calculated') },
            { label: 'Forward λ (S0 → T1)',
              valueHtml: fmtEnergy(t.lambda_fwd_h, unitKey),
              note: (t.lambda_fwd_h === null ? 'Needs vert_spin_change at S0 + SP at T1' : '') },
            { label: 'Backward λ (T1 → S0)',
              valueHtml: fmtEnergy(t.lambda_bwd_h, unitKey),
              note: (t.lambda_bwd_h === null ? 'Needs vert_spin_change at T1 + SP at S0' : '') },
        ];

        // Oxidation column — 4 rows.
        var oxItems = [
            { label: 'ΔG (oxidation)',
              valueHtml: fmtEnergy(ox.dG_h, unitKey),
              note: (picks.ox ? '' : 'ox state not calculated') },
            { label: 'E°(Ox) vs SCE',
              valueHtml: fmtVolts(ox.E_vs_sce_v),
              note: ox.note || (payload.solvation_mecn ? '' : 'requires MeCN solvation') },
            { label: 'Forward λ (S0 → ox)',
              valueHtml: fmtEnergy(ox.lambda_fwd_h, unitKey),
              note: (ox.lambda_fwd_h === null ? 'Needs vert_ox at S0 + SP at ox' : '') },
            { label: 'Backward λ (ox → S0)',
              valueHtml: fmtEnergy(ox.lambda_bwd_h, unitKey),
              note: (ox.lambda_bwd_h === null ? 'Needs vert_red at ox + SP at S0' : '') },
        ];

        // Reduction column — 4 rows.
        var redItems = [
            { label: 'ΔG (reduction)',
              valueHtml: fmtEnergy(red.dG_h, unitKey),
              note: (picks.red ? '' : 'red state not calculated') },
            { label: 'E°(Red) vs SCE',
              valueHtml: fmtVolts(red.E_vs_sce_v),
              note: red.note || (payload.solvation_mecn ? '' : 'requires MeCN solvation') },
            { label: 'Forward λ (S0 → red)',
              valueHtml: fmtEnergy(red.lambda_fwd_h, unitKey),
              note: (red.lambda_fwd_h === null ? 'Needs vert_red at S0 + SP at red' : '') },
            { label: 'Backward λ (red → S0)',
              valueHtml: fmtEnergy(red.lambda_bwd_h, unitKey),
              note: (red.lambda_bwd_h === null ? 'Needs vert_ox at red + SP at S0' : '') },
        ];

        var grid =
            renderSaColumn('Triplet',   tripletItems) +
            renderSaColumn('Oxidation', oxItems) +
            renderSaColumn('Reduction', redItems);

        var pickRows = Object.keys(picks).map(function (st) {
            var p = picks[st];
            var rmsd = (st === 'S0' || p.rmsd_to_s0 === null)
                       ? '' : ' (RMSD ' + fmtRmsd(p.rmsd_to_s0) + ' vs S0)';
            var broken = (p.connectivity && !p.connectivity.ok)
                       ? ' <span class="pp-warn">⚠ geometry ' + escHtml(p.connectivity.detail) + '</span>' : '';
            return '<div><code>' + escHtml(st) + '</code> — conformer ' +
                   escHtml(p.conformer_index) + rmsd + broken + '</div>';
        }).join('');

        return '<div class="sa-card">' +
               '<div class="sa-card-head">' +
               '<span class="sa-mol-id">#' + escHtml(m.id) + '</span>' +
               '<span class="sa-smiles">' + escHtml(m.smiles) + '</span>' + label +
               '</div>' +
               '<div class="sa-grid">' + grid + '</div>' +
               '<div class="sa-picks">Conformers used:' + pickRows + '</div>' +
               '</div>';
    }).join('');
}

async function loadStateAnalysisPage() {
    var sel  = document.getElementById('projectSelectSA');
    var name = sel ? sel.value : currentProject;
    var empty = document.getElementById('saEmptyState');
    var host  = document.getElementById('saCards');
    saState.project = saState.payload = null;
    if (!name) {
        empty.style.display = 'block';
        host.style.display = 'none';
        renderSaMetaLine(null);
        return;
    }
    empty.style.display = 'none';
    host.style.display = 'block';
    host.innerHTML = '<div class="empty-state" style="padding: 30px 0;">Computing analysis…</div>';

    try {
        var payload = await apiJSON('Computing state analysis…', '/api/projects/' + projectPath(name) + '/state-analysis');
        // Another project was picked meanwhile.
        if (currentProject !== name) return;
        saState.project = name;
        saState.payload = payload;
        renderSaMetaLine(payload);
        renderSaCards(payload, saState.mode, saState.unit);
    } catch (err) {
        if (currentProject !== name) return;
        host.innerHTML = '<div class="empty-state" style="padding: 30px 0;">' +
                         errHtml('Error: ', err) + '</div>';
        renderSaMetaLine(null);
    }
}

(function () {
    var buttons = document.querySelectorAll('.sa-toggle-btn');
    buttons.forEach(function (b) {
        b.addEventListener('click', function () {
            buttons.forEach(function (x) { x.classList.remove('active'); });
            b.classList.add('active');
            saState.mode = b.dataset.mode;
            if (saShown()) renderSaCards(saState.payload, saState.mode, saState.unit);
        });
    });
    var unitSel = document.getElementById('saUnit');
    if (unitSel) {
        unitSel.addEventListener('change', function () {
            saState.unit = this.value;
            if (saShown()) renderSaCards(saState.payload, saState.mode, saState.unit);
        });
    }
    var exportBtn = document.getElementById('saExportBtn');
    if (exportBtn) {
        exportBtn.addEventListener('click', async function () {
            var name = (document.getElementById('projectSelectSA') || {}).value;
            if (!name) return;
            if (!saShown()) { alert('The state analysis of ' + name + ' has not loaded; export once it shows.'); return; }
            exportBtn.disabled = true;
            var origLabel = exportBtn.textContent;
            exportBtn.textContent = 'Preparing…';
            // The workbook is built by a background job (re-parsing every
            // molecule's outputs is slow on a big project); poll, then
            // download the produced file.
            var started = await startProjectJob(
                '/api/projects/' + projectPath(name) + '/state-analysis/export',
                undefined, 'Starting the State Analysis workbook…'
            );
            if (!started.ok) {
                alert('Export failed: ' + started.detail);
                exportBtn.disabled = false;
                exportBtn.textContent = origLabel;
                return;
            }
            await pollProjectJob(started.project, started.job.id, {
                onRunning: function () { exportBtn.textContent = 'Building…'; },
                onSuccess: function (job) {
                    exportBtn.disabled = false;
                    exportBtn.textContent = origLabel;
                    // Content-Disposition on the download endpoint makes
                    // this save the .xlsx rather than navigate to it.
                    window.location = '/api/jobs/' + job.id + '/download';
                },
                onError: function (e) {
                    alert('Export failed: ' + e);
                    exportBtn.disabled = false;
                    exportBtn.textContent = origLabel;
                },
            });
        });
    }
})();

// ── Project Overview > Photophysics subpage ─────────────────────
// The API ships sticks and Boltzmann weights; broadening happens
// here so the line widths can change without a round trip.

var ppState = { project: null, payload: null, details: {} };

// The loaded spectra if they are the selected project's.
function ppShown() {
    var sel = document.getElementById('projectSelectPP');
    return ppState.project === (sel ? sel.value : currentProject) ? ppState.payload : null;
}

var HC_EV_NM = 1239.84193;

function ppUvCurve(ensemble, fwhmEv) {
    var sigma = fwhmEv / (2 * Math.sqrt(2 * Math.LN2));
    var lo = 180;
    if (ensemble.shortest_nm) lo = Math.max(100, Math.min(180, Math.floor(ensemble.shortest_nm) - 10));
    var points = [];
    for (var nm = lo; nm <= 700; nm += 1) {
        var e = HC_EV_NM / nm, y = 0;
        ensemble.conformers.forEach(function (c) {
            c.transitions.forEach(function (t) {
                var d = (e - t.energy_ev) / sigma;
                y += c.weight * t.fosc * Math.exp(-0.5 * d * d);
            });
        });
        points.push([nm, y]);
    }
    return points;
}

function ppIrCurve(ensemble, fwhmCm, scale) {
    var gamma = fwhmCm / 2, points = [];
    for (var nu = 400; nu <= 4000; nu += 2) {
        var y = 0;
        ensemble.conformers.forEach(function (c) {
            c.modes.forEach(function (m) {
                if (m.frequency_cm <= 0) return;
                var d = nu - m.frequency_cm * scale;
                y += c.weight * m.intensity_km_mol * gamma * gamma / (d * d + gamma * gamma);
            });
        });
        points.push([nu, y]);
    }
    return points;
}

function ppPeak(points) {
    var best = points[0];
    points.forEach(function (p) { if (p[1] > best[1]) best = p; });
    return best;
}

function ppSvg(points, xLabel, reverseX) {
    var W = 560, H = 220, L = 12, R = 12, T = 10, B = 34;
    var xmin = points[0][0], xmax = points[points.length - 1][0];
    var ymax = ppPeak(points)[1] || 1;
    function px(x) {
        var f = (x - xmin) / ((xmax - xmin) || 1);
        return L + (reverseX ? 1 - f : f) * (W - L - R);
    }
    function py(y) { return T + (1 - y / ymax) * (H - T - B); }
    var line = points.map(function (p) {
        return px(p[0]).toFixed(1) + ',' + py(p[1]).toFixed(1);
    }).join(' ');
    var ticks = [];
    for (var i = 0; i <= 4; i++) {
        var x = xmin + i * (xmax - xmin) / 4;
        ticks.push('<text x="' + px(x).toFixed(1) + '" y="' + (H - 18) +
                   '" text-anchor="middle" font-size="10" fill="var(--text-muted)">' +
                   Math.round(x) + '</text>');
    }
    return '<svg viewBox="0 0 ' + W + ' ' + H + '" width="100%" role="img" aria-label="' +
           escHtml(xLabel) + '">' +
           '<line x1="' + L + '" y1="' + (H - B) + '" x2="' + (W - R) + '" y2="' + (H - B) +
           '" stroke="var(--border)"/>' +
           '<polyline fill="none" stroke="var(--accent)" stroke-width="1.5" points="' + line + '"/>' +
           ticks.join('') +
           '<text x="' + (W / 2) + '" y="' + (H - 3) +
           '" text-anchor="middle" font-size="11" fill="var(--text-secondary)">' +
           escHtml(xLabel) + '</text></svg>';
}

var PP_WEIGHTING = { G: 'weighted on G', E_sp: 'weighted on E (no G)', equal: 'equal weights (no energies)' };

function ppCounts(ens) {
    var bits = [ens.count + ' conformer' + (ens.count === 1 ? '' : 's')];
    if (ens.pending) bits.push(ens.pending + ' pending');
    if (ens.failed) bits.push(ens.failed + ' failed');
    if (ens.unavailable) bits.push(ens.unavailable + ' without output');
    if (ens.unweighted) bits.push(ens.unweighted + ' without energy');
    if (ens.duplicates) bits.push(ens.duplicates + ' duplicate' + (ens.duplicates === 1 ? '' : 's') + ' dropped');
    if (ens.count) bits.push(PP_WEIGHTING[ens.weighting] || ens.weighting);
    return bits.join(', ');
}

var NMR_LABELS = { H: '¹H', C: '¹³C', F: '¹⁹F', Si: '²⁹Si', As: '⁷⁵As', N: '¹⁴N' };

var NMR_REFERENCE_NAMES = { 'C[Si](C)(C)C': 'TMS', 'ClC(Cl)Cl': 'CHCl₃', 'FC(Cl)(Cl)Cl': 'CFCl₃' };
function ppNmr(nmr) {
    var parts = [];
    ['H', 'C', 'F', 'Si', 'As', 'N'].forEach(function (el) {
        var signals = (nmr.nuclei || {})[el];
        if (!signals || !signals.length) return;
        var ref = (nmr.reference || {})[el] || {};
        var head = NMR_LABELS[el] + ' NMR · ';
        if (el === 'As' || el === 'N') {
            head += 'no reference — shielding σ, anisotropy Δσ and quadrupole coupling C<sub>Q</sub>';
            var asRows = signals.map(function (s) {
                var cq = s.efg_cq_mhz != null ? s.efg_cq_mhz.toFixed(1) : '—';
                var eta = s.efg_eta != null ? s.efg_eta.toFixed(3) : '—';
                return '<tr><td class="num">' + escHtml(s.shielding_ppm.toFixed(1)) + '</td><td class="num">' +
                       escHtml(s.anisotropy_ppm != null ? s.anisotropy_ppm.toFixed(1) : '—') + '</td><td class="num">' +
                       escHtml(cq) + '</td><td class="num">' + escHtml(eta) + '</td><td>' +
                       escHtml(s.atoms.map(function (a) { return a + 1; }).join(', ')) + '</td></tr>';
            }).join('');
            parts.push('<div class="pp-plot"><div class="pp-plot-title">' + head + ' · ' + escHtml(ppCounts(nmr)) +
                       '</div><table class="pp-nmr"><thead><tr><th><span class="sym">σ (ppm)</span></th><th><span class="sym">Δσ (ppm)</span></th>' +
                       '<th><span class="sym">C<sub>Q</sub> (MHz)</span></th>' +
                       '<th><span class="sym">η</span></th><th>Atoms</th></tr></thead><tbody>' + asRows + '</tbody></table></div>');
            return;
        }
        if (ref.status === 'ok') {
            head += 'δ vs ' + escHtml(NMR_REFERENCE_NAMES[ref.compound] || ref.compound) +
                    (ref.delta_ref_ppm ? ' (δ ' + ref.delta_ref_ppm.toFixed(2) + ' ppm, ' + escHtml(ref.delta_ref_solvent || '') + ')' : '') +
                    (ref.method_matches === false ? ' — reference computed at a different method!' : '');
        } else {
            head += 'reference ' + escHtml(ref.status || 'missing') + ' — shieldings σ shown';
        }
        var rows = signals.map(function (s) {
            var value = (s.shift_ppm !== null && s.shift_ppm !== undefined)
                ? s.shift_ppm.toFixed(2) : ('σ ' + s.shielding_ppm.toFixed(2));
            return '<tr><td class="num">' + escHtml(value) + '</td><td class="num">' +
                   escHtml(s.count) + '</td><td>' + escHtml(s.atoms.map(function (a) { return a + 1; }).join(', ')) + '</td></tr>';
        }).join('');
        parts.push('<div class="pp-plot"><div class="pp-plot-title">' + head + ' · ' +
                   escHtml(ppCounts(nmr)) + (nmr.equivalence === 'none' ? ' · no symmetry averaging' : '') +
                   '</div><table class="pp-nmr"><thead><tr><th><span class="sym">δ (ppm)</span></th><th><span class="sym">n</span></th><th>Atoms</th></tr></thead><tbody>' +
                   rows + '</tbody></table></div>');
    });
    return parts.join('');
}

var ESD_RATES = [
    ['isc', 'k<sub>ISC</sub> (S₁→T<sub>n</sub>)'], ['risc', 'k<sub>RISC</sub> (T₁→S₁)'],
    ['ic', 'k<sub>IC</sub> (S₁→S₀)'], ['fluorescence', 'k<sub>F</sub>'],
    ['isc_t1_s0', 'k<sub>ISC</sub> (T₁→S₀)'], ['phosphorescence', 'k<sub>P</sub>']
];

function ppRate(v) { return v === 0 ? '0' : v.toExponential(2); }

function ppEsdSummary(esd) {
    if (esd.status === 'waiting' || esd.status === 'failed') {
        return '<div class="pp-summary">ESD · ' + escHtml(esd.reason || esd.status) + '</div>';
    }
    var bits = [];
    if (esd.delta_est_ev !== undefined) {
        bits.push('ΔE<sub>ST</sub> <b>' + escHtml(esd.delta_est_ev.toFixed(3)) + ' eV</b>');
    }
    ['isc', 'fluorescence', 'risc'].forEach(function (key) {
        var r = esd.rates[key];
        var label = ESD_RATES.filter(function (p) { return p[0] === key; })[0][1];
        if (r && r.status === 'successful') bits.push(label + ' ' + escHtml(ppRate(r.rate_s)) + ' s⁻¹');
    });
    var d = esd.derived || {};
    if (d.phi_fluorescence !== undefined) bits.push('Φ<sub>F</sub> ' + escHtml(d.phi_fluorescence.toFixed(3)));
    var open = ESD_RATES.filter(function (p) {
        var r = esd.rates[p[0]];
        return !r || (r.status !== 'successful' && r.status !== 'not requested');
    }).length;
    return '<div class="pp-summary">ESD (' + (esd.herzberg_teller ? 'FC+HT' : 'FC') + ', ' +
           escHtml(esd.temperature_k) + ' K) · ' + bits.join(' · ') +
           (open ? ' · ' + open + ' rate(s) not in' : '') +
           (esd.flags.length ? ' · <span class="pp-warn">' + esd.flags.length + ' warning(s)</span>' : '') +
           '</div>';
}

function ppEsdJobs(r) {
    var ht = r.ht_reason ? '<div class="pp-summary">' + (r.ht ? 'FC+HT' : 'FC') + ': ' + escHtml(r.ht_reason) + '</div>' : '';
    if (!r.jobs) return escHtml(r.reason || '') + ht;
    return r.jobs.map(function (j) {
        var label = j.triplet ? 'T' + j.triplet : '';
        if (j.sublevel !== undefined) label += (label ? ' ' : '') + 'sublevel ' + j.sublevel;
        var bits = [label ? label + ': ' + ppRate(j.rate_s) : ppRate(j.rate_s)];
        if (j.dele_cm !== undefined) bits.push('ΔE ' + Math.round(j.dele_cm) + ' cm⁻¹');
        if (j.socme_cm !== undefined) bits.push('SOCME ' + j.socme_cm.toFixed(2) + ' cm⁻¹');
        if (j.ht_percent !== null && j.ht_percent !== undefined) bits.push(j.ht_percent.toFixed(0) + '% HT');
        return escHtml(bits.join(', '));
    }).join('<br>') + ht;
}

function ppEsd(esd) {
    var rows = ESD_RATES.map(function (pair) {
        var r = esd.rates[pair[0]] || { status: 'waiting' };
        var value = r.status === 'successful' ? escHtml(ppRate(r.rate_s)) : escHtml(r.status);
        return '<tr><td>' + pair[1] + '</td><td class="num">' + value + '</td><td>' + ppEsdJobs(r) + '</td></tr>';
    }).join('');
    var d = esd.derived || {};
    var facts = [];
    if (esd.delta_est_ev !== undefined) facts.push('ΔE<sub>ST</sub> ' + escHtml(esd.delta_est_ev.toFixed(3)) + ' eV (TDDFT)');
    if (esd.delta_est_uks_ev !== undefined) facts.push(escHtml(esd.delta_est_uks_ev.toFixed(3)) + ' eV (vs UKS T₁)');
    if (esd.rates.fluorescence && esd.rates.fluorescence.e00_ev) facts.push('E<sub>00</sub>(S₁) ' + escHtml(esd.rates.fluorescence.e00_ev.toFixed(3)) + ' eV');
    if (esd.rates.phosphorescence && esd.rates.phosphorescence.e00_ev) facts.push('E<sub>00</sub>(T₁) ' + escHtml(esd.rates.phosphorescence.e00_ev.toFixed(3)) + ' eV');
    if (d.tau_s1_ns !== undefined) facts.push('τ(S₁) ' + escHtml(d.tau_s1_ns.toPrecision(3)) + ' ns, Φ<sub>F</sub> ' + escHtml(d.phi_fluorescence.toFixed(3)) + ', Φ<sub>ISC</sub> ' + escHtml(d.phi_isc.toFixed(3)));
    if (d.tau_t1_us !== undefined) facts.push('τ(T₁) ' + escHtml(d.tau_t1_us.toPrecision(3)) + ' µs, Φ<sub>P</sub>(T₁) ' + escHtml(d.phi_phosphorescence.toFixed(3)));
    var socme = esd.socme_cm || {};
    if (socme.S1_T1_at_T1 !== undefined && socme.S1_T1_at_T1 !== null) facts.push('⟨S₁|H<sub>SO</sub>|T₁⟩ ' + escHtml(socme.S1_T1_at_T1.toFixed(2)) + ' cm⁻¹');
    var flags = (esd.flags || []).map(function (f) { return '<div class="pp-warn">⚠ ' + escHtml(f) + '</div>'; }).join('');
    return '<div class="pp-plot"><div class="pp-plot-title">ESD (' + (esd.herzberg_teller ? 'FC+HT' : 'FC') + ', ' +
           escHtml(esd.temperature_k) + ' K, Tn window ' + escHtml(esd.tn_window_ev) + ' eV)</div>' +
           '<table class="pp-esd"><thead><tr><th>Process</th><th>k (s⁻¹)</th><th>Channels / notes</th></tr></thead><tbody>' +
           rows + '</tbody></table>' +
           (facts.length ? '<div class="pp-summary">' + facts.join(' · ') + '</div>' : '') + flags + '</div>';
}

function ppNboCharge(v) { return (v >= 0 ? '+' : '') + v.toFixed(2); }

function ppNboNoCharges(s) {
    if (s.pending) return 'no charges yet (' + s.pending + ' pending)';
    var bits = [];
    if (s.failed) bits.push(s.failed + ' failed');
    if (s.unavailable) bits.push(s.unavailable + ' unavailable');
    return bits.length ? 'no charges (' + bits.join(', ') + ')' : 'no charges';
}

function ppNboSummary(nbo) {
    var parts = nbo.states.map(function (s) {
        if (!s.extremes) return escHtml(s.state) + ': ' + ppNboNoCharges(s);
        var neg = s.extremes.most_negative, pos = s.extremes.most_positive;
        return escHtml(s.state) + ': most negative ' + escHtml(neg.element) + escHtml(neg.index + 1) +
               ' ' + escHtml(ppNboCharge(neg.charge)) + ', most positive ' + escHtml(pos.element) +
               escHtml(pos.index + 1) + ' ' + escHtml(ppNboCharge(pos.charge));
    });
    return '<div class="pp-summary">NBO · ' + parts.join(' · ') + '</div>';
}

function ppNbo(nbo) {
    return nbo.states.map(function (s) {
        var hasSpin = s.atoms.length > 0 && s.atoms[0].spin !== null && s.atoms[0].spin !== undefined;
        var rows = s.atoms.map(function (a) {
            var cells = '<td>' + escHtml(a.element) + escHtml(a.index + 1) + '</td><td class="num">' +
                        escHtml(a.charge.toFixed(3)) + '</td>';
            if (hasSpin) cells += '<td class="num">' + escHtml(a.spin.toFixed(3)) + '</td>';
            return '<tr>' + cells + '</tr>';
        }).join('');
        return '<div class="pp-plot"><div class="pp-plot-title">NBO ' + escHtml(s.state) + ' · ' +
               escHtml(ppCounts(s)) + '</div><table class="pp-nmr"><thead><tr><th>Atom</th><th>Charge</th>' +
               (hasSpin ? '<th>Spin</th>' : '') + '</tr></thead><tbody>' + rows + '</tbody></table></div>';
    }).join('');
}

function ppSummary(m) {
    var rows = [];
    if (m.stage) {
        rows.push('<div class="pp-summary">' + (m.stage === 'searching'
            ? 'Conformers are still being computed.'
            : 'No conformer finished its optimisation.') + '</div>');
    }
    if (m.uvvis) {
        var uv = m.uvvis.peak
            ? 'strongest transition <b>' + escHtml(m.uvvis.peak.wavelength_nm) + ' nm</b> (f = ' +
              escHtml(m.uvvis.peak.fosc.toFixed(3)) + ')'
            : 'no spectrum yet';
        if (m.uvvis.shortest_nm && m.uvvis.shortest_nm > 200) {
            uv += ' · roots reach only ' + escHtml(Math.round(m.uvvis.shortest_nm)) + ' nm';
        }
        rows.push('<div class="pp-summary">UV/Vis · ' + uv + ' · ' + escHtml(ppCounts(m.uvvis)) + '</div>');
    }
    if (m.ir) {
        var ir = m.ir.peak
            ? 'strongest band <b>' + escHtml(Math.round(m.ir.peak.frequency_cm)) + ' cm⁻¹</b> (unscaled)'
            : 'no spectrum yet';
        rows.push('<div class="pp-summary">IR · ' + ir + ' · ' + escHtml(ppCounts(m.ir)) + '</div>');
    }
    if (m.nmr) {
        var signals = ['H', 'C', 'F'].filter(function (el) { return m.nmr.signals[el]; })
            .map(function (el) { return m.nmr.signals[el] + ' ' + NMR_LABELS[el]; });
        var refs = Object.keys(m.nmr.reference || {}).filter(function (el) {
            return m.nmr.reference[el].status !== 'ok';
        }).map(function (el) { return NMR_LABELS[el] + ' reference ' + m.nmr.reference[el].status; });
        rows.push('<div class="pp-summary">NMR · ' +
                  (signals.length ? '<b>' + escHtml(signals.join(', ')) + '</b> signals' : 'no shifts yet') +
                  (refs.length ? ' · ' + escHtml(refs.join(', ')) : '') +
                  ' · ' + escHtml(ppCounts(m.nmr)) + '</div>');
    }
    if (m.esd) rows.push(ppEsdSummary(m.esd));
    if (m.nbo) rows.push(ppNboSummary(m.nbo));
    (m.broken_bonds || []).forEach(function (b) {
        rows.push('<div class="pp-summary pp-warn">⚠ ' + escHtml(b.state) + ' conformer ' +
                  escHtml(b.conformer_index) + ' geometry ' + escHtml(b.detail) + '</div>');
    });
    if (m.archived) rows.push('<div class="pp-waiting">Archived: raw outputs removed.</div>');
    return rows.join('');
}

function ppPlots(m, detail) {
    var uvFwhm  = parseFloat(document.getElementById('ppUvFwhm').value)  || 0.3;
    var irFwhm  = parseFloat(document.getElementById('ppIrFwhm').value)  || 15;
    var irScale = parseFloat(document.getElementById('ppIrScale').value) || 0.95;
    var parts = [];
    if (detail.uvvis && detail.uvvis.conformers.length) {
        var uv = ppUvCurve(detail.uvvis, uvFwhm);
        parts.push('<div class="pp-plot"><div class="pp-plot-title">UV/Vis · λ<sub>max</sub> ≈ ' +
                   escHtml(ppPeak(uv)[0]) + ' nm (broadened)</div>' +
                   ppSvg(uv, 'Wavelength (nm)', false) + '</div>');
    }
    if (detail.ir && detail.ir.conformers.length) {
        var ir = ppIrCurve(detail.ir, irFwhm, irScale);
        parts.push('<div class="pp-plot"><div class="pp-plot-title">IR · strongest band ≈ ' +
                   escHtml(ppPeak(ir)[0]) + ' cm⁻¹ (unscaled harmonic × ' + escHtml(irScale.toFixed(3)) +
                   ', broadened)</div>' +
                   ppSvg(ir, 'Wavenumber (cm⁻¹)', true) + '</div>');
    }
    if (detail.nmr && detail.nmr.count) parts.push(ppNmr(detail.nmr));
    if (detail.esd && detail.esd.seed_task_id) parts.push(ppEsd(detail.esd));
    if (detail.nbo && detail.nbo.states.length) parts.push(ppNbo(detail.nbo));
    return parts.join('') || '<div class="pp-waiting">Nothing to plot yet.</div>';
}

function ppKey(m) { return m.id + ':' + m.state_id; }

function renderPhotophysics(payload) {
    var host = document.getElementById('ppCards');
    if (!payload.molecules.length) {
        host.innerHTML = '<div class="empty-state" style="padding: 30px 0;">' +
                         'No molecule in this project was submitted with UV/Vis, IR, NMR, ESD or NBO.</div>';
        return;
    }
    var perMolecule = {};
    payload.molecules.forEach(function (m) { perMolecule[m.id] = (perMolecule[m.id] || 0) + 1; });
    host.innerHTML = payload.molecules.map(function (m) {
        var key = ppKey(m);
        var detail = ppState.details[key];
        var label = perMolecule[m.id] > 1 ? ' <span class="sa-smiles">(state ' + escHtml(m.state_id) + ')</span>' : '';
        return '<div class="sa-card" data-pp="' + escHtml(key) + '"><div class="sa-card-head">' +
               '<span class="sa-mol-id">#' + escHtml(m.id) + '</span>' +
               '<span class="sa-smiles">' + escHtml(m.smiles) + '</span>' + label +
               '<button type="button" class="btn-mini pp-open" data-mol="' + escHtml(m.id) + '">' +
               (detail ? 'Hide spectra' : 'Show spectra') + '</button></div>' +
               ppSummary(m) +
               '<div class="pp-body">' + (detail ? detail.html : '') + '</div></div>';
    }).join('');
    Array.prototype.forEach.call(host.querySelectorAll('.pp-open'), function (btn) {
        btn.addEventListener('click', function () { ppToggle(parseInt(btn.getAttribute('data-mol'), 10)); });
    });
}

async function ppToggle(molId) {
    var mols = ppState.payload.molecules.filter(function (m) { return m.id === molId; });
    var open = mols.some(function (m) { return ppState.details[ppKey(m)]; });
    if (open) {
        mols.forEach(function (m) { delete ppState.details[ppKey(m)]; });
        renderPhotophysics(ppState.payload);
        return;
    }
    var project = ppState.project, shown = ppState.payload;
    try {
        var payload = await apiJSON('Loading spectra…', '/api/projects/' + projectPath(project) +
                                    '/photophysics?molecule_id=' + molId);
        // The spectra were (re)loaded meanwhile.
        if (ppState.payload !== shown) return;
        if (!payload.molecules) throw new Error('The reply has no spectra.');
        payload.molecules.forEach(function (d) {
            ppState.details[ppKey(d)] = { data: d, html: ppPlots(d, d) };
        });
    } catch (err) {
        if (ppState.payload !== shown) return;
        mols.forEach(function (m) {
            ppState.details[ppKey(m)] = { data: null,
                html: '<div class="pp-waiting">' + errHtml('Could not load spectra: ', err) + '</div>' };
        });
    }
    renderPhotophysics(ppState.payload);
}

function ppRedrawOpen() {
    Object.keys(ppState.details).forEach(function (key) {
        var d = ppState.details[key];
        if (d.data) d.html = ppPlots(d.data, d.data);
    });
    if (ppShown()) renderPhotophysics(ppState.payload);
}

async function loadPhotophysicsPage() {
    var sel  = document.getElementById('projectSelectPP');
    var name = sel ? sel.value : currentProject;
    var empty = document.getElementById('ppEmptyState');
    var host  = document.getElementById('ppCards');
    ppState.project = ppState.payload = null;
    ppState.details = {};
    if (!name) {
        empty.style.display = 'block';
        host.style.display = 'none';
        return;
    }
    empty.style.display = 'none';
    host.style.display = 'block';
    host.innerHTML = '<div class="empty-state" style="padding: 30px 0;">Reading spectra…</div>';
    try {
        var payload = await apiJSON('Reading spectra…', '/api/projects/' + projectPath(name) + '/photophysics');
        // Another project was picked meanwhile.
        if (currentProject !== name) return;
        if (!payload.molecules) throw new Error('The reply has no spectra.');
        ppState.project = name;
        ppState.payload = payload;
        renderPhotophysics(payload);
    } catch (err) {
        if (currentProject !== name) return;
        host.innerHTML = '<div class="empty-state" style="padding: 30px 0;">' +
                         errHtml('Error: ', err) + '</div>';
    }
}
