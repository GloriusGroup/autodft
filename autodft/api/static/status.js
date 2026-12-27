// ── Data fetching ────────────────────────────────────────────────

// Polled slots keep their last good values, dimmed, while their read fails.
function markStale(ids, stale) {
    ids.forEach(function (id) { document.getElementById(id).classList.toggle('stale', stale); });
}

async function pollRead(ids, label, url, read) {
    try { var data = await (read || apiJSON)(label, url); }
    catch (err) {
        if (!isAbort(err)) markStale(ids, true);
        throw err;
    }
    markStale(ids, false);
    return data;
}

async function fetchOverview() {
    var data = await pollRead(['cardQueue', 'cardPending', 'cardRunning', 'cardFailed', 'cardMolecules'],
                              null, '/api/overview');
    document.getElementById('cardMolecules').textContent = data.molecules != null ? data.molecules : '--';
    document.getElementById('cardRunning').textContent = (data.job_groups && data.job_groups.running) || 0;
    document.getElementById('cardPending').textContent = (data.job_groups && data.job_groups.pending) || 0;
    document.getElementById('cardFailed').textContent = (data.tasks && data.tasks['failed']) || 0;
    document.getElementById('cardQueue').textContent = data.queue_length != null ? data.queue_length : '--';
}

async function fetchQueue() {
    var items = await pollRead(['queueBody'], null, '/api/queue');
    var tbody = document.getElementById('queueBody');
    if (!items || items.length === 0) {
        tbody.innerHTML = '<tr><td colspan="4" class="empty-state">Queue empty</td></tr>';
        return;
    }
    tbody.innerHTML = items.map(function (q) {
        return '<tr>' +
            '<td>' + escHtml(q.id) + '</td>' +
            '<td class="smiles-cell" title="' + escHtml(q.smiles) + '">' + escHtml(q.smiles || '-') + '</td>' +
            '<td>' + escHtml(q.priority) + '</td>' +
            '<td>' + fmtTime(q.time_created) + '</td>' +
            '</tr>';
    }).join('');
}

// Each table shows the newest JOBS_SHOWN jobs of its card's group, then how many more there are.
var JOBS_SHOWN = 200;

async function fetchJobTable(group, bodyId, emptyText) {
    var reply = await pollRead([bodyId], null, '/api/jobs?status=' + group + '&limit=' + JOBS_SHOWN, apiReply);
    var jobs = reply.data, tbody = document.getElementById(bodyId);
    if (jobs.length === 0) {
        tbody.innerHTML = '<tr><td colspan="5" class="empty-state">' + emptyText + '</td></tr>';
        return;
    }
    var more = Number(reply.headers.get('X-Total-Count')) - jobs.length;
    tbody.innerHTML = jobs.map(function (j) {
        return '<tr>' +
            '<td>' + escHtml(j.id) + '</td>' +
            '<td>' + escHtml(j.slurm_jobid || '-') + '</td>' +
            '<td>' + escHtml(j.task_id) + '</td>' +
            '<td>' + escHtml(j.attempt) + '</td>' +
            '<td>' + fmtTime(j.time_start) + '</td>' +
            '</tr>';
    }).join('') + (more > 0 ? '<tr><td colspan="5" class="empty-state">+' + escHtml(more) + ' more</td></tr>' : '');
}

async function fetchJobs() {
    await Promise.all([fetchJobTable('pending', 'pendingJobsBody', 'No pending jobs'),
                       fetchJobTable('running', 'runningJobsBody', 'No running jobs')]);
}

// ── Failed entrypoints (surfaced on the Current Status page) ───

async function fetchFailed(ui) {
    var rows = await pollRead(['failedBody'], ui ? 'Loading failed entrypoints…' : null, '/api/entrypoints/failed');
    var tbody = document.getElementById('failedBody');
    if (!rows || rows.length === 0) {
        tbody.innerHTML = '<tr><td colspan="4" class="empty-state">No failed entrypoints. The pipeline is healthy.</td></tr>';
        return;
    }
    tbody.innerHTML = rows.map(function (e) {
        return '<tr>' +
            '<td>' + escHtml(e.id) + '</td>' +
            '<td class="smiles-cell" title="' + escHtml(e.smiles) + '">' + escHtml(e.smiles) + '</td>' +
            '<td><span class="badge badge-failed" title="' + escHtml(e.processing_error || '') + '">' + escHtml((e.processing_error || '').slice(0, 80)) + '</span></td>' +
            '<td>' + fmtTime(e.time_started) + '</td>' +
            '</tr>';
    }).join('');
}
