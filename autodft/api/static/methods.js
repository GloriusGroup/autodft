// ── Methods subpage ─────────────────────────────────────────────

function methodsValue(v) {
    if (v == null) return '–';
    return escHtml(typeof v === 'object' ? JSON.stringify(v) : String(v));
}

function methodsGroupCard(g, index) {
    var stages = ['confsearch', 'optimization', 'singlepoint'];
    var keys = [['grid', 'Grid'], ['scf_convergence', 'SCF convergence'],
                ['geom_convergence', 'Geometry convergence'], ['ri', 'RI'], ['aux_basis', 'Aux basis'],
                ['solvation', 'Solvation'], ['solvent', 'Solvent'], ['nprocs', 'Cores'],
                ['maxcore', 'Memory per core (MB)']];
    var tags = {'setting': 'badge-successful', 'header': 'badge-pending', 'ORCA default': 'badge-created'};
    var pre = '<pre class="mono" style="background: var(--bg-input); border: 1px solid var(--border); ' +
              'border-radius: 6px; padding: 8px 10px; font-size: 0.78rem; white-space: pre-wrap; ' +
              'word-break: break-all; margin: 4px 0;">';
    var states = Object.keys(g.states).map(function (d) {
        return escHtml(d) + ' ×' + g.states[d];
    }).join(', ');
    var headers = stages.map(function (s) {
        return '<div class="sa-card-note">' + escHtml(s) + '</div>' + pre +
               (g.headers[s] == null ? '–' : escHtml(g.headers[s])) + '</pre>';
    }).join('');
    var cols = stages.filter(function (s) { return g.settings[s]; });
    var rows = keys.filter(function (k) {
        return cols.some(function (s) { return g.settings[s][k[0]]; });
    }).map(function (k) {
        return '<tr><td>' + escHtml(k[1]) + '</td>' + cols.map(function (s) {
            var c = g.settings[s][k[0]];
            if (!c) return '<td>–</td>';
            return '<td class="mono">' + methodsValue(c.value) + ' <span class="badge ' +
                   (tags[c.source] || 'badge-created') + '" style="font-size: 0.68rem; padding: 1px 6px;">' +
                   escHtml(c.source) + '</span></td>';
        }).join('') + '</tr>';
    }).join('');
    var table = '<table><thead><tr><th>Setting</th>' + cols.map(function (s) {
        return '<th>' + escHtml(s) + '</th>';
    }).join('') + '</tr></thead><tbody>' + rows + '</tbody></table>';
    var cutoffs = Object.keys(g.imag_cutoff).map(function (d) {
        var c = g.imag_cutoff[d];
        return '<div>' + escHtml(d) + ': ' + methodsValue(c.value) + ' cm⁻¹ <span style="color: var(--text-muted);">(' +
               escHtml(c.rule) + ')</span></div>';
    }).join('');
    var cats = Object.keys(g.categories).sort().map(function (k) {
        return '<div><code>' + escHtml(k) + '</code> = ' + methodsValue(g.categories[k]) + '</div>';
    }).join('');
    var inputs = g.inputs.map(function (i) {
        // Retried jobs per strategy that changed them.
        var counts = i.retry_strategies || {};
        var strategies = Object.keys(counts).map(function (n) { return escHtml(n) + ' ' + escHtml(counts[n]); });
        return '<details style="margin-top: 6px;"><summary class="mono" style="cursor: pointer;">' +
               escHtml(i.task_type) + ' · charge ' + escHtml(i.charge) +
               ' · multiplicity ' + escHtml(i.multiplicity) +
               (i.states ? ' · ' + escHtml(i.states.join(', ')) : '') + ' · ' +
               escHtml(i.retried_jobs) + ' retried' + (strategies.length ? ' (' + strategies.join(', ') + ')' : '') +
               '</summary>' +
               pre + escHtml(i.input) + '</pre></details>';
    }).join('');
    return '<div class="sa-card">' +
           '<div class="sa-card-head"><span class="sa-mol-id">Group ' + (index + 1) + '</span>' +
           '<span>' + escHtml(g.molecules) + ' molecule' + (g.molecules === 1 ? '' : 's') + ' · ' + states +
           '</span></div>' +
           '<div class="sa-picks"><div>ORCA ' + escHtml(g.orca_version) + '</div></div>' +
           '<div class="sa-col-title">Headers</div>' + headers +
           '<div class="sa-col-title" style="margin-top: 14px;">Settings</div>' +
           '<div class="table-scroll">' + table + '</div>' +
           '<div class="sa-col-title" style="margin-top: 14px;">Imaginary-frequency cutoffs</div>' +
           '<div class="sa-picks">' + cutoffs + '</div>' +
           '<div class="sa-col-title" style="margin-top: 14px;">Categories and options</div>' +
           '<div class="sa-picks">' + (cats || '–') + '</div>' +
           '<div class="sa-col-title" style="margin-top: 14px;">ORCA inputs</div>' +
           '<div class="sa-card-note">What a fresh job gets; a retry may change it (see the retry strategies ' +
           'below). "retried" counts the jobs of that type that ran as retries.</div>' + inputs +
           '</div>';
}

function methodsPipelineCard(p) {
    var stages = Object.keys(p.stages).map(function (name) {
        var s = p.stages[name];
        return '<tr><td>' + escHtml(name) + '</td><td class="mono">' + escHtml(s.time_limit) +
               '</td><td class="mono">' + escHtml(s.default_nprocs) + '</td><td class="mono">' +
               escHtml(s.default_mem_per_core) + '</td></tr>';
    }).join('');
    var retry = Object.keys(p.retry).map(function (name) {
        return '<div><code>' + escHtml(name) + '</code> ' + escHtml(p.retry[name]) + '</div>';
    }).join('');
    var versions = Object.keys(p.orca_versions).map(function (t) {
        return '<div><code>' + escHtml(t) + '</code> ' + p.orca_versions[t].map(function (v) {
            return v == null ? 'unknown' : escHtml(v);
        }).join(', ') + '</div>';
    }).join('');
    var mixed = p.orca_mixed.length
        ? '<div class="sa-card-note" style="color: var(--yellow);">Mixed ORCA releases in this project: ' +
          escHtml(p.orca_mixed.join(', ')) + '</div>'
        : '';
    var headersMixed = Object.keys(p.headers_mixed || {}).map(function (stage) {
        return '<div class="sa-card-note" style="color: var(--yellow);">Mixed ' + escHtml(stage) +
               ' headers in this project: ' + p.headers_mixed[stage].map(function (t) {
                   return '<code>' + escHtml(t.trim().split('\n')[0]) + '</code>';
               }).join(', ') + '</div>';
    }).join('');
    if ((p.advanced_mixed || []).length) {
        headersMixed += '<div class="sa-card-note" style="color: var(--yellow);">Mixed Advanced settings in this ' +
                        'project: ' + escHtml(p.advanced_mixed.join(', ')) + '</div>';
    }
    var installs = Object.keys(p.orca.versions).sort().map(function (v) {
        return escHtml(v) + (v === p.orca.default_version ? ' (default)' : '') + ' <code>' +
               escHtml(p.orca.versions[v]) + '</code>';
    }).join(', ');
    return '<div class="sa-card">' +
           '<div class="sa-card-head"><span class="sa-mol-id">Pipeline (current config)</span></div>' +
           '<div class="sa-picks"><div>Max attempts: ' + escHtml(p.max_attempts) + '</div>' +
           '<div>SLURM partition <code>' + escHtml(p.slurm.partition) + '</code>, nice ' +
           (p.slurm.nice ? 'on' : 'off') + '</div>' +
           '<div>ORCA ' + installs + ', mpi_env <code>' +
           escHtml(p.orca.mpi_env || '–') + '</code></div></div>' +
           '<div class="sa-col-title" style="margin-top: 14px;">Retry strategies</div>' +
           '<div class="sa-picks">' + retry + '</div>' +
           '<div class="sa-col-title" style="margin-top: 14px;">Stages</div>' +
           '<div class="table-scroll"><table><thead><tr><th>Stage</th><th>Time limit</th>' +
           '<th>Default cores</th><th>Default MB/core</th></tr></thead><tbody>' + stages + '</tbody></table></div>' +
           '<div class="sa-col-title" style="margin-top: 14px;">ORCA releases of the successful jobs, per job type</div>' +
           mixed + headersMixed + '<div class="sa-picks">' + (versions || '–') + '</div>' +
           '</div>';
}

function methodsCards(payload) {
    var groups = payload.groups.length
        ? payload.groups.map(methodsGroupCard).join('')
        : '<div class="empty-state" style="padding: 30px 0;">No states in this project yet.</div>';
    return groups + methodsPipelineCard(payload.pipeline);
}

async function loadMethodsPage() {
    var sel  = document.getElementById('projectSelectMethods');
    var name = sel ? sel.value : currentProject;
    var empty = document.getElementById('mtEmptyState');
    var host  = document.getElementById('mtCards');
    if (!name) {
        empty.style.display = 'block';
        host.style.display = 'none';
        return;
    }
    empty.style.display = 'none';
    host.style.display = 'block';
    host.innerHTML = '<div class="empty-state" style="padding: 30px 0;">Reading methods…</div>';
    try {
        var payload = await apiJSON('Reading methods…', '/api/projects/' + projectPath(name) + '/methods');
        if (!payload.groups) throw new Error('The reply has no methods.');
        host.innerHTML = methodsCards(payload);
    } catch (err) {
        host.innerHTML = '<div class="empty-state" style="padding: 30px 0;">' +
                         errHtml('Error: ', err) + '</div>';
    }
}

['ppUvFwhm', 'ppIrFwhm', 'ppIrScale'].forEach(function (id) {
    var el = document.getElementById(id);
    if (el) {
        el.addEventListener('input', function () {
            ppRedrawOpen();
        });
    }
});

(function () {
    var exportBtn = document.getElementById('ppExportBtn');
    if (exportBtn) {
        exportBtn.addEventListener('click', async function () {
            var sel = document.getElementById('projectSelectPP');
            var name = sel ? sel.value : null;
            if (!name) return;
            if (!ppShown()) { alert('The spectra of ' + name + ' have not loaded; export once they show.'); return; }
            exportBtn.disabled = true;
            var origLabel = exportBtn.textContent;
            exportBtn.textContent = 'Preparing…';
            // The workbook + JSON are built by a background job
            // (re-parsing every molecule's outputs is slow on a big
            // project); poll, then download the workbook.
            var started = await startProjectJob(
                '/api/projects/' + projectPath(name) + '/export?format=photophysics',
                undefined, 'Starting the photophysics workbook…'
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
