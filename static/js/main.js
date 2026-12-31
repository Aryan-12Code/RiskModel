/**
 * RiskModel — Main Frontend JavaScript
 * Handles authentication, prediction submissions, SHAP chart visualizations,
 * history tracking, and UI interactions.
 */

document.addEventListener('DOMContentLoaded', function() {
    updateAuthUI();
    initDashboard();
});

// ============================================================================
// Authentication UI and Handlers
// ============================================================================

let isRedirectingToLogin = false;

function clearAuthStorage() {
    const keys = ['rm_token', 'rm_username', 'rm_role'];
    keys.forEach(key => {
        sessionStorage.removeItem(key);
        localStorage.removeItem(key);
    });
}

function clearTokenAndRedirect() {
    clearAuthStorage();
    if (isRedirectingToLogin) return;
    isRedirectingToLogin = true;
    window.location.href = '/login';
}

function updateAuthUI() {
    const token = sessionStorage.getItem('rm_token');
    const username = sessionStorage.getItem('rm_username');
    const authSection = document.getElementById('authSection');
    const loginBtn = document.getElementById('loginBtn');
    const userSection = document.getElementById('userSection');
    const usernameBadge = document.getElementById('usernameBadge');

    if (!authSection) return;

    if (token) {
        if (loginBtn) loginBtn.classList.add('d-none');
        if (userSection) userSection.classList.remove('d-none');
        if (usernameBadge) usernameBadge.textContent = username || 'User';
    } else {
        if (loginBtn) loginBtn.classList.remove('d-none');
        if (userSection) userSection.classList.add('d-none');
    }
}

function handleLogout() {
    clearAuthStorage();
    showNotification('You have been logged out successfully.', 'info');
    updateAuthUI();
    setTimeout(() => {
        window.location.href = '/login';
    }, 500);
}

async function handleLoginSubmit(event) {
    event.preventDefault();
    const form = event.target;
    if (!form.checkValidity()) {
        form.classList.add('was-validated');
        return;
    }

    const username = document.getElementById('username').value.trim();
    const password = document.getElementById('password').value;
    const loginError = document.getElementById('loginError');
    const loginErrorText = document.getElementById('loginErrorText');
    const submitBtn = document.getElementById('loginSubmitBtn');
    const btnText = document.getElementById('loginBtnText');
    const spinner = document.getElementById('loginSpinner');

    if (loginError) loginError.classList.add('d-none');
    submitBtn.disabled = true;
    btnText.classList.add('d-none');
    spinner.classList.remove('d-none');

    try {
        const response = await fetch('/api/auth/login', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ username, password })
        });

        const resData = await response.json();

        if (response.ok && resData.status === 'success') {
            const token = resData.data.token;
            const user = resData.data.user;
            sessionStorage.setItem('rm_token', token);
            sessionStorage.setItem('rm_username', (user && user.username) || username);
            sessionStorage.setItem('rm_role', (user && user.role) || 'analyst');
            window.location.href = '/';
        } else {
            const errMsg = resData.message || 'Invalid username or password';
            if (loginError && loginErrorText) {
                loginErrorText.textContent = errMsg;
                loginError.classList.remove('d-none');
            } else {
                showNotification(errMsg, 'danger');
            }
        }
    } catch (err) {
        if (loginError && loginErrorText) {
            loginErrorText.textContent = 'Connection error. Please try again.';
            loginError.classList.remove('d-none');
        } else {
            showNotification('Connection error. Please try again.', 'danger');
        }
    } finally {
        submitBtn.disabled = false;
        btnText.classList.remove('d-none');
        spinner.classList.add('d-none');
    }
}

// ============================================================================
// Notifications
// ============================================================================

function showNotification(message, type = 'info') {
    const container = document.getElementById('flashContainer');
    if (!container) return;

    const alert = document.createElement('div');
    alert.className = `alert alert-${type} alert-dismissible fade show rm-alert`;
    alert.setAttribute('role', 'alert');

    const icon = document.createElement('i');
    icon.className = 'bi bi-info-circle me-2';
    alert.appendChild(icon);

    alert.appendChild(document.createTextNode(String(message)));

    const closeBtn = document.createElement('button');
    closeBtn.type = 'button';
    closeBtn.className = 'btn-close';
    closeBtn.setAttribute('data-bs-dismiss', 'alert');
    closeBtn.setAttribute('aria-label', 'Close');
    alert.appendChild(closeBtn);

    container.appendChild(alert);

    setTimeout(() => {
        alert.classList.remove('show');
        setTimeout(() => alert.remove(), 200);
    }, 4000);
}

// ============================================================================
// Prediction Handling & SHAP Visualizations
// ============================================================================

let shapChartInstance = null;
let predictionVersion = 0;

function resetPrediction() {
    predictionVersion++;
    removePredictionSaveWarning();
    document.getElementById('predictionForm')?.classList.remove('was-validated');
    document.getElementById('resultsSection')?.classList.add('d-none');
    document.getElementById('resultsPlaceholder')?.classList.remove('d-none');
    document.getElementById('loadingCard')?.classList.add('d-none');
    document.getElementById('submitSpinner')?.classList.add('d-none');
    document.getElementById('submitText')?.classList.remove('d-none');
    const button = document.getElementById('submitBtn');
    if (button) button.disabled = false;
    renderExplanation(null);
}

const SAVE_WARNING_MESSAGE =
    'Prediction generated successfully but could not be saved. It will not appear in prediction history.';
const INVALID_PREDICTION_MESSAGE = 'The server returned invalid prediction data.';
const VALID_RISK_LEVELS = new Set(['low', 'medium', 'high']);

function removePredictionSaveWarning() {
    const existing = document.getElementById('predictionSaveWarning');
    if (existing) existing.remove();
}

function showPredictionSaveWarning() {
    const resultsSection = document.getElementById('resultsSection');
    if (!resultsSection) return;

    removePredictionSaveWarning();

    const warning = document.createElement('div');
    warning.id = 'predictionSaveWarning';
    warning.className = 'alert alert-warning d-flex align-items-center mb-4';
    warning.setAttribute('role', 'alert');

    const icon = document.createElement('i');
    icon.className = 'bi bi-exclamation-triangle-fill me-2';
    warning.appendChild(icon);

    warning.appendChild(document.createTextNode(SAVE_WARNING_MESSAGE));

    if (typeof resultsSection.prepend === 'function') {
        resultsSection.prepend(warning);
    } else if (resultsSection.firstChild) {
        resultsSection.insertBefore(warning, resultsSection.firstChild);
    } else {
        resultsSection.appendChild(warning);
    }
}

function isValidPredictionData(data) {
    if (data === null || typeof data !== 'object' || Array.isArray(data)) {
        return false;
    }
    if (typeof data.risk_score !== 'number' || !Number.isFinite(data.risk_score)) {
        return false;
    }
    if (data.risk_score < 0 || data.risk_score > 1) {
        return false;
    }
    if (typeof data.risk_level !== 'string' || !VALID_RISK_LEVELS.has(data.risk_level.toLowerCase())) {
        return false;
    }
    return true;
}

async function handlePredictionSubmit(event) {
    event.preventDefault();
    resetPrediction();
    const version = predictionVersion;
    const form = event.target;

    if (!form.checkValidity()) {
        form.classList.add('was-validated');
        return;
    }

    const payload = {
        age: parseInt(document.getElementById('age').value, 10),
        income: parseFloat(document.getElementById('income').value),
        employment_length: parseFloat(document.getElementById('employment_length').value),
        loan_amount: parseFloat(document.getElementById('loan_amount').value),
        interest_rate: parseFloat(document.getElementById('interest_rate').value),
        credit_score: parseInt(document.getElementById('credit_score').value, 10),
        debt_to_income: parseFloat(document.getElementById('debt_to_income').value),
        debt_to_income_unit: 'percent',
        num_credit_lines: parseInt(document.getElementById('num_credit_lines').value, 10),
        num_late_payments: parseInt(document.getElementById('num_late_payments').value, 10),
        loan_purpose: document.getElementById('loan_purpose').value,
        home_ownership: document.getElementById('home_ownership').value,
        annual_revenue: parseFloat(document.getElementById('annual_revenue').value || 0),
        monthly_expenses: parseFloat(document.getElementById('monthly_expenses').value || 0),
        savings_balance: parseFloat(document.getElementById('savings_balance').value || 0)
    };

    const submitBtn = document.getElementById('submitBtn');
    const submitText = document.getElementById('submitText');
    const submitSpinner = document.getElementById('submitSpinner');
    const placeholder = document.getElementById('resultsPlaceholder');
    const loadingCard = document.getElementById('loadingCard');
    const resultsSection = document.getElementById('resultsSection');

    submitBtn.disabled = true;
    submitText.classList.add('d-none');
    submitSpinner.classList.remove('d-none');

    removePredictionSaveWarning();
    if (placeholder) placeholder.classList.add('d-none');
    if (resultsSection) resultsSection.classList.add('d-none');
    if (loadingCard) loadingCard.classList.remove('d-none');

    try {
        const token = sessionStorage.getItem('rm_token');
        const headers = { 'Content-Type': 'application/json' };
        if (token) headers['Authorization'] = 'Bearer ' + token;

        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: headers,
            body: JSON.stringify(payload)
        });

        if (version !== predictionVersion) return;
        if (response.status === 401) {
            clearTokenAndRedirect();
            return;
        }

        const resData = await response.json();

        if (version !== predictionVersion) return;
        if (response.ok && (resData.status === 'success' || resData.status === 'partial_success')) {
            const displayed = displayPredictionResults(resData.data);
            if (!displayed) {
                if (placeholder) placeholder.classList.remove('d-none');
            } else if (
                resData.status === 'partial_success' ||
                resData.prediction_saved === false ||
                resData.data.prediction_saved === false
            ) {
                showPredictionSaveWarning();
            }
        } else {
            showNotification(resData.message || 'Prediction failed. Ensure model is trained.', 'danger');
            if (placeholder) placeholder.classList.remove('d-none');
        }
    } catch (err) {
        if (version !== predictionVersion) return;
        showNotification('Failed to connect to risk assessment engine.', 'danger');
        if (placeholder) placeholder.classList.remove('d-none');
    } finally {
        if (version !== predictionVersion) return;
        submitBtn.disabled = false;
        submitText.classList.remove('d-none');
        submitSpinner.classList.add('d-none');
        if (loadingCard) loadingCard.classList.add('d-none');
    }
}

function displayPredictionResults(data) {
    const resultsSection = document.getElementById('resultsSection');
    const gaugeScore = document.getElementById('gaugeScore');
    const gaugeArc = document.getElementById('gaugeArc');
    const badge = document.getElementById('riskLevelBadge');

    if (!isValidPredictionData(data)) {
        removePredictionSaveWarning();
        if (resultsSection) resultsSection.classList.add('d-none');
        showNotification(INVALID_PREDICTION_MESSAGE, 'danger');
        return false;
    }

    if (!resultsSection) return false;
    resultsSection.classList.remove('d-none');

    const score = data.risk_score;
    const level = data.risk_level.toLowerCase();

    // Update gauge arc: length = 251.3 * score
    const circumference = 251.3;
    const dashLength = (score * circumference).toFixed(1);
    if (gaugeArc) {
        gaugeArc.setAttribute('stroke-dasharray', `${dashLength} ${circumference}`);
    }
    if (gaugeScore) {
        gaugeScore.textContent = (score * 100).toFixed(1) + '%';
    }

    // Update risk level badge
    if (badge) {
        badge.className = 'badge fs-5 px-4 py-2 ';
        if (level === 'low') {
            badge.classList.add('rm-badge-low');
            badge.textContent = 'LOW RISK';
        } else if (level === 'medium') {
            badge.classList.add('rm-badge-medium');
            badge.textContent = 'MEDIUM RISK';
        } else {
            badge.classList.add('rm-badge-high');
            badge.textContent = 'HIGH RISK';
        }
    }

    renderExplanation(data);
    return true;
}

function featureLabel(name) {
    const labels = {
        debt_to_income: 'Debt-to-income ratio', income: 'Annual income',
        num_late_payments: 'Late payments', num_credit_lines: 'Credit lines',
        credit_utilization: 'Credit utilization proxy'
    };
    return Object.hasOwn(labels, name) ? labels[name] :
        name.replace(/^(num|cat)__/, '').replaceAll('_', ' ').replace(/^./, c => c.toUpperCase());
}

function formatPoints(points) {
    return (points > 0 ? '+' : '') + points.toFixed(2) + ' pp';
}

function renderExplanation(data) {
    const meta = data?.shap_metadata;
    const base = meta?.base_value;
    const values = meta?.grouped_contributions ?? data?.shap_explanation;
    const entries = Object.entries(values || {});
    const valid = data?.shap_available === true && meta?.output_space === 'probability'
        && meta.model_scope === 'ensemble' && Number.isFinite(base) && base >= 0 && base <= 1
        && !Array.isArray(values) && entries.length > 0 && entries.every(([, v]) => Number.isFinite(v))
        && Math.abs(entries.reduce((sum, [, v]) => sum + v, base) - data.risk_score) <= 1e-5;
    const summary = document.getElementById('shapBaseline');
    if (summary) summary.textContent = valid
        ? 'Baseline risk ' + (100 * base).toFixed(1) + '% → Predicted risk ' +
          (100 * data.risk_score).toFixed(1) + '%' : '';
    const note = document.getElementById('shapNote');
    if (note) note.hidden = !valid;
    renderTopFactors(valid ? values : null);
    renderShapChart(valid ? values : null, valid);
}

function renderShapChart(shapData, shapAvailable = true, shapError = null) {
    const canvas = document.getElementById('shapChart');
    if (!canvas) return;

    if (shapChartInstance) {
        shapChartInstance.destroy();
        shapChartInstance = null;
    }

    // Handle being passed data object directly or shapData dict
    if (shapData && typeof shapData === 'object' && 'shap_available' in shapData) {
        shapAvailable = shapData.shap_available;
        shapError = shapData.shap_error || shapError;
        shapData = shapData.shap_explanation;
    }

    let msgEl = document.getElementById('shapUnavailableMsg');

    if (shapAvailable === false || !shapData || Object.keys(shapData).length === 0) {
        canvas.style.display = 'none';
        if (!msgEl) {
            msgEl = document.createElement('div');
            msgEl.id = 'shapUnavailableMsg';
            msgEl.className = 'text-center text-muted py-4';
            canvas.parentElement.appendChild(msgEl);
        }
        if (shapAvailable === false && shapError) {
            msgEl.textContent = `SHAP explanation not available: ${shapError}`;
        } else {
            msgEl.textContent = 'SHAP explanation not available';
        }
        msgEl.style.display = 'block';
        return;
    }

    canvas.style.display = 'block';
    if (msgEl) {
        msgEl.style.display = 'none';
    }

    const sortedEntries = Object.entries(shapData)
        .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
        .slice(0, 8);

    const labels = sortedEntries.map(e => featureLabel(e[0]));
    const values = sortedEntries.map(e => 100 * e[1]);
    const limit = Math.max(0.01, ...values.map(Math.abs)) * 1.05;
    const colors = values.map(v => v === 0 ? '#94a3b8' : v > 0 ? '#e94560' : '#10b981');

    const ctx = canvas.getContext('2d');
    shapChartInstance = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Risk contribution (pp)',
                data: values,
                backgroundColor: colors,
                borderRadius: 4
            }]
        },
        options: {
            indexAxis: 'y',
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            const val = context.raw;
                            return formatPoints(val);
                        }
                    }
                }
            },
            scales: {
                x: {
                    min: -limit, max: limit,
                    grid: { color: 'rgba(255, 255, 255, 0.08)' },
                    ticks: { color: '#94a3b8' }
                },
                y: {
                    grid: { display: false },
                    ticks: { color: '#e2e8f0' }
                }
            }
        }
    });
}

function renderTopFactors(shapData) {
    const list = document.getElementById('topFactorsList');
    if (!list) return;

    list.innerHTML = '';
    if (!shapData || Object.keys(shapData).length === 0) return;

    const sorted = Object.entries(shapData)
        .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
        .slice(0, 5);

    sorted.forEach(([feature, value]) => {
        const li = document.createElement('li');
        li.className = 'list-group-item bg-transparent text-light border-secondary d-flex justify-content-between align-items-center';

        const label = document.createElement('strong');
        label.textContent = featureLabel(feature);
        const badge = document.createElement('span');
        badge.className = 'badge ' + (value === 0 ? 'bg-secondary' :
            value > 0 ? 'rm-badge-high' : 'rm-badge-low');
        badge.textContent = formatPoints(value * 100);
        li.appendChild(label);
        li.appendChild(badge);
        list.appendChild(li);
    });
}

// ============================================================================
// Prediction History Management
// ============================================================================

let allHistoryRecords = [];

async function initHistoryPage() {
    loadPredictionHistory();

    const filterForm = document.getElementById('filterForm');
    if (filterForm) {
        filterForm.addEventListener('submit', function(e) {
            e.preventDefault();
            applyHistoryFilters();
        });
    }

    const clearBtn = document.getElementById('clearFiltersBtn');
    if (clearBtn) {
        clearBtn.addEventListener('click', function() {
            if (filterForm) filterForm.reset();
            renderHistoryRows(allHistoryRecords);
        });
    }

    const exportBtn = document.getElementById('exportCsvBtn');
    if (exportBtn) {
        exportBtn.addEventListener('click', exportHistoryToCSV);
    }
}

async function loadPredictionHistory() {
    const tbody = document.getElementById('historyTableBody');
    const counter = document.getElementById('historyCount');
    try {
        const token = sessionStorage.getItem('rm_token');
        const headers = token ? { 'Authorization': 'Bearer ' + token } : {};
        const response = await fetch('/api/prediction-history?limit=100', { headers });

        if (response.status === 401) {
            clearTokenAndRedirect();
            return;
        }

        if (response.ok) {
            const data = await response.json();
            if (data.status === 'success' && Array.isArray(data.data)) {
                allHistoryRecords = data.data;
                if (allHistoryRecords.length === 0) {
                    if (tbody) tbody.innerHTML = '<tr><td colspan="5" class="text-center text-muted py-4">No predictions yet</td></tr>';
                    if (counter) counter.textContent = 'Showing 0 records';
                } else {
                    renderHistoryRows(allHistoryRecords);
                }
                return;
            }
        }
        if (tbody) tbody.innerHTML = '<tr><td colspan="5" class="text-center text-danger py-4">Failed to load prediction history.</td></tr>';
        if (counter) counter.textContent = '';
    } catch (e) {
        if (tbody) tbody.innerHTML = '<tr><td colspan="5" class="text-center text-danger py-4">Failed to load prediction history.</td></tr>';
        if (counter) counter.textContent = '';
    }
}

function renderTableMessageRow(tbody, colSpan, message, textClass = 'text-muted', includeLoginLink = false) {
    if (!tbody) return;
    tbody.innerHTML = '';
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.setAttribute('colspan', String(colSpan));
    td.className = `text-center ${textClass} py-4`;
    td.appendChild(document.createTextNode(String(message)));
    if (includeLoginLink) {
        td.appendChild(document.createTextNode(' '));
        const link = document.createElement('a');
        link.setAttribute('href', '/login');
        link.className = 'text-info';
        link.textContent = 'Login';
        td.appendChild(link);
    }
    tr.appendChild(td);
    tbody.appendChild(tr);
}

async function loadRecentPredictions() {
    const tbody = document.getElementById('recentPredictionsBody');
    if (!tbody) return;

    const token = sessionStorage.getItem('rm_token');
    if (!token) {
        renderTableMessageRow(
            tbody,
            4,
            'Log in to view prediction statistics and recent activity.',
            'text-muted',
            true
        );
        return;
    }

    try {
        const headers = { 'Authorization': 'Bearer ' + token };
        const response = await fetch('/api/prediction-history?limit=10', { headers });

        if (response.status === 401) {
            clearTokenAndRedirect();
            return;
        }

        if (response.ok) {
            const data = await response.json();
            if (data.status === 'success' && Array.isArray(data.data)) {
                if (data.data.length === 0) {
                    renderTableMessageRow(tbody, 4, 'No predictions yet', 'text-muted');
                } else {
                    renderHistoryRows(data.data, 'recentPredictionsBody');
                }
                return;
            }
        }
        renderTableMessageRow(tbody, 4, 'Failed to load recent predictions.', 'text-danger');
    } catch (e) {
        renderTableMessageRow(tbody, 4, 'Failed to load recent predictions.', 'text-danger');
    }
}

function renderHistoryRows(records, targetTbodyId = 'historyTableBody') {
    const tbody = document.getElementById(targetTbodyId);
    if (!tbody) return;

    const isRecent = targetTbodyId === 'recentPredictionsBody';
    const colSpan = isRecent ? 4 : 5;
    const counter = !isRecent ? document.getElementById('historyCount') : null;

    tbody.innerHTML = '';
    if (counter) counter.textContent = `Showing ${records.length} records`;

    if (records.length === 0) {
        tbody.innerHTML = `<tr><td colspan="${colSpan}" class="text-center text-muted py-4">No predictions yet</td></tr>`;
        return;
    }

    records.forEach((row, idx) => {
        const tr = document.createElement('tr');
        const score = typeof row.risk_score === 'number' ? row.risk_score.toFixed(2) : row.risk_score;
        const level = (row.risk_level || 'low').toLowerCase();
        const badgeClass = level === 'high' ? 'rm-badge-high' : (level === 'medium' ? 'rm-badge-medium' : 'rm-badge-low');
        const summary = row.applicant_summary || formatApplicantSummary(row.input_data);
        const dateStr = row.timestamp ? (isRecent ? row.timestamp.substring(0, 10) : row.timestamp.substring(0, 16)) : 'Just now';

        if (isRecent) {
            tr.innerHTML = `
                <td>${dateStr}</td>
                <td>${summary}</td>
                <td>${score}</td>
                <td><span class="badge ${badgeClass}">${level.charAt(0).toUpperCase() + level.slice(1)}</span></td>
            `;
        } else {
            tr.innerHTML = `
                <td>${dateStr}</td>
                <td>${summary}</td>
                <td><span class="fw-bold">${score}</span></td>
                <td><span class="badge ${badgeClass}">${level.toUpperCase()}</span></td>
                <td>
                    <button class="btn btn-sm btn-outline-info view-details-btn" data-index="${idx}">
                        <i class="bi bi-eye"></i>
                    </button>
                </td>
            `;
        }
        tbody.appendChild(tr);
    });

    if (!isRecent) {
        document.querySelectorAll('.view-details-btn').forEach(btn => {
            btn.addEventListener('click', function() {
                const index = this.getAttribute('data-index');
                showDetailModal(records[index]);
            });
        });
    }
}

function formatApplicantSummary(inputData) {
    if (!inputData) return 'Standard Applicant';
    if (typeof inputData === 'string') {
        try { inputData = JSON.parse(inputData); } catch (e) { return inputData; }
    }
    const age = inputData.age ? `Age ${inputData.age}` : '';
    const income = inputData.income ? `Income $${(inputData.income/1000).toFixed(0)}K` : '';
    const loan = inputData.loan_amount ? `Loan $${(inputData.loan_amount/1000).toFixed(0)}K` : '';
    return [age, income, loan].filter(Boolean).join(', ') || 'Standard Applicant';
}

function applyHistoryFilters() {
    const levelFilter = document.getElementById('filterRiskLevel').value.toLowerCase();
    const dateFrom = document.getElementById('filterDateFrom').value;
    const dateTo = document.getElementById('filterDateTo').value;

    let filtered = allHistoryRecords.filter(item => {
        if (levelFilter && (item.risk_level || '').toLowerCase() !== levelFilter) return false;
        if (dateFrom && item.timestamp && item.timestamp < dateFrom) return false;
        if (dateTo && item.timestamp && item.timestamp > (dateTo + ' 23:59:59')) return false;
        return true;
    });

    renderHistoryRows(filtered);
}

function exportHistoryToCSV() {
    if (allHistoryRecords.length === 0) {
        showNotification('No history data to export.', 'warning');
        return;
    }

    const headers = ['Timestamp', 'Risk Score', 'Risk Level', 'Summary'];
    const rows = allHistoryRecords.map(r => [
        `"${r.timestamp || ''}"`,
        r.risk_score || '',
        `"${r.risk_level || ''}"`,
        `"${formatApplicantSummary(r.input_data)}"`
    ]);

    const csvContent = 'data:text/csv;charset=utf-8,' + [headers.join(','), ...rows.map(e => e.join(','))].join('\n');
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement('a');
    link.setAttribute('href', encodedUri);
    link.setAttribute('download', `riskmodel_history_${new Date().toISOString().slice(0, 10)}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
}

function showDetailModal(record) {
    const modalBody = document.getElementById('detailModalBody');
    if (!modalBody || !record) return;

    let inputDetails = record.input_data;
    if (typeof inputDetails === 'string') {
        try { inputDetails = JSON.parse(inputDetails); } catch (e) {}
    }

    modalBody.innerHTML = `
        <div class="row g-3">
            <div class="col-md-6">
                <h6>Assessment Summary</h6>
                <p><strong>Timestamp:</strong> ${record.timestamp || 'N/A'}</p>
                <p><strong>Risk Score:</strong> ${(record.risk_score * 100).toFixed(1)}%</p>
                <p><strong>Risk Level:</strong> <span class="badge ${record.risk_level === 'high' ? 'rm-badge-high' : (record.risk_level === 'medium' ? 'rm-badge-medium' : 'rm-badge-low')}">${(record.risk_level || 'LOW').toUpperCase()}</span></p>
            </div>
            <div class="col-md-6">
                <h6>Input Data</h6>
                <pre class="bg-dark p-2 rounded text-light" style="max-height: 200px; overflow-y: auto;">${JSON.stringify(inputDetails, null, 2)}</pre>
            </div>
        </div>
    `;

    const modal = new bootstrap.Modal(document.getElementById('detailModal'));
    modal.show();
}

// ============================================================================
// Dashboard Statistics Management
// ============================================================================

let riskChartInstance = null;
let dashboardInitialized = false;

function isDashboardPage() {
    return Boolean(
        document.getElementById('riskDistributionChart') ||
        document.getElementById('totalPredictions')
    );
}

function setDashboardStatsUnavailable() {
    ['totalPredictions', 'avgRiskScore', 'highRiskPct', 'modelAccuracy'].forEach(id => {
        const el = document.getElementById(id);
        if (el) el.textContent = 'n/a';
    });
}

function showDashboardChartMessage(message, includeLoginLink = false) {
    const canvas = document.getElementById('riskDistributionChart');
    if (!canvas) return;

    if (riskChartInstance) {
        riskChartInstance.destroy();
        riskChartInstance = null;
    }

    canvas.style.display = 'none';

    let msgEl = document.getElementById('riskChartMessage');
    if (!msgEl && canvas.parentElement) {
        msgEl = document.createElement('div');
        msgEl.id = 'riskChartMessage';
        msgEl.className = 'text-center text-muted py-4';
        canvas.parentElement.appendChild(msgEl);
    }

    if (msgEl) {
        msgEl.textContent = '';
        msgEl.appendChild(document.createTextNode(String(message)));
        if (includeLoginLink) {
            msgEl.appendChild(document.createTextNode(' '));
            const link = document.createElement('a');
            link.setAttribute('href', '/login');
            link.className = 'text-info';
            link.textContent = 'Login';
            msgEl.appendChild(link);
        }
        msgEl.style.display = 'block';
    }
}

function updateRiskDistributionChart(counts) {
    const canvas = document.getElementById('riskDistributionChart');
    if (!canvas) return;

    const low = typeof counts.low === 'number' && Number.isFinite(counts.low) ? counts.low : 0;
    const med = typeof counts.medium === 'number' && Number.isFinite(counts.medium) ? counts.medium : 0;
    const high = typeof counts.high === 'number' && Number.isFinite(counts.high) ? counts.high : 0;

    if (low + med + high === 0) {
        showDashboardChartMessage('No predictions yet');
        return;
    }

    const msgEl = document.getElementById('riskChartMessage');
    if (msgEl) msgEl.style.display = 'none';
    canvas.style.display = 'block';

    if (!riskChartInstance) {
        riskChartInstance = new Chart(canvas, {
            type: 'doughnut',
            data: {
                labels: ['Low Risk', 'Medium Risk', 'High Risk'],
                datasets: [{
                    data: [low, med, high],
                    backgroundColor: ['#28a745', '#ffc107', '#e94560'],
                    borderColor: ['#1e7e34', '#d39e00', '#c0392b'],
                    borderWidth: 2
                }]
            },
            options: {
                responsive: true,
                plugins: {
                    legend: {
                        position: 'bottom',
                        labels: { color: '#ccc', padding: 16, font: { size: 13 } }
                    }
                },
                cutout: '60%'
            }
        });
    } else {
        riskChartInstance.data.datasets[0].data = [low, med, high];
        riskChartInstance.update();
    }
}

function renderLoggedOutDashboard() {
    setDashboardStatsUnavailable();
    showDashboardChartMessage('Log in to view prediction statistics and recent activity.', true);
    const tbody = document.getElementById('recentPredictionsBody');
    if (tbody) {
        renderTableMessageRow(
            tbody,
            4,
            'Log in to view prediction statistics and recent activity.',
            'text-muted',
            true
        );
    }
}

function initDashboard() {
    if (!isDashboardPage() || dashboardInitialized) return;
    dashboardInitialized = true;

    const token = sessionStorage.getItem('rm_token');
    if (!token) {
        renderLoggedOutDashboard();
        return;
    }

    loadDashboardStats();
    loadRecentPredictions();
}

async function loadDashboardStats() {
    const token = sessionStorage.getItem('rm_token');
    if (!token) {
        renderLoggedOutDashboard();
        return;
    }

    try {
        const headers = { 'Authorization': 'Bearer ' + token };
        const resp = await fetch('/api/prediction-stats', { headers });
        if (resp.status === 401) {
            clearTokenAndRedirect();
            return;
        }
        if (!resp.ok) {
            setDashboardStatsUnavailable();
            showDashboardChartMessage('Failed to load prediction statistics.');
            showNotification('Failed to load prediction statistics.', 'danger');
            return;
        }

        const data = await resp.json();
        const isFiniteNum = (v) => typeof v === 'number' && Number.isFinite(v);

        const totalEl = document.getElementById('totalPredictions');
        if (totalEl) {
            totalEl.textContent = isFiniteNum(data.total_predictions)
                ? data.total_predictions.toLocaleString()
                : 'n/a';
        }
        const avgEl = document.getElementById('avgRiskScore');
        if (avgEl) {
            avgEl.textContent = isFiniteNum(data.average_risk_score)
                ? data.average_risk_score.toFixed(2)
                : 'n/a';
        }
        const highPctEl = document.getElementById('highRiskPct');
        if (highPctEl) {
            highPctEl.textContent = isFiniteNum(data.high_risk_percentage)
                ? data.high_risk_percentage.toFixed(1) + '%'
                : 'n/a';
        }
        const accEl = document.getElementById('modelAccuracy');
        const accLabelEl = document.getElementById('modelAccuracyLabel');
        if (accLabelEl) {
            if (typeof data.model_accuracy_label === 'string' && data.model_accuracy_label.trim()) {
                accLabelEl.textContent = data.model_accuracy_label.trim();
            } else {
                accLabelEl.textContent = 'Test Accuracy';
            }
        }
        if (accEl) {
            if (isFiniteNum(data.model_accuracy) && data.model_accuracy >= 0 && data.model_accuracy <= 100) {
                accEl.textContent = data.model_accuracy.toFixed(1) + '%';
            } else {
                accEl.textContent = 'Not Available';
            }
        }

        const counts = data.data && data.data.risk_level_counts;
        if (data.total_predictions === 0) {
            showDashboardChartMessage('No predictions yet');
        } else if (counts && typeof counts === 'object' && !Array.isArray(counts)) {
            updateRiskDistributionChart(counts);
        } else {
            showDashboardChartMessage('Risk distribution data is unavailable.');
        }
    } catch (e) {
        setDashboardStatsUnavailable();
        showDashboardChartMessage('Failed to load prediction statistics.');
        showNotification('Failed to load prediction statistics.', 'danger');
    }
}


