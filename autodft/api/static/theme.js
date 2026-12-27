// Apply the persisted theme BEFORE first paint so the page never
// flashes the wrong colours. Default is dark. Falls back silently
// if localStorage is unavailable (e.g. private browsing in some
// contexts).
(function () {
    var saved = null;
    try { saved = localStorage.getItem('autodft_theme'); } catch (_) {}
    document.documentElement.setAttribute('data-theme', saved || 'dark');
})();
