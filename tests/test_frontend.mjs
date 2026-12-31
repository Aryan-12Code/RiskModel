import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';

const MAIN_JS_PATH = path.resolve('static/js/main.js');
const MAIN_JS_SOURCE = fs.readFileSync(MAIN_JS_PATH, 'utf8');

class MockClassList {
    constructor(element) {
        this._el = element;
        this._set = new Set();
    }
    _syncFromString(str) {
        this._set = new Set((str || '').split(/\s+/).filter(Boolean));
    }
    _syncToElement() {
        this._el._className = Array.from(this._set).join(' ');
    }
    add(...tokens) {
        for (const t of tokens) if (t) this._set.add(t);
        this._syncToElement();
    }
    remove(...tokens) {
        for (const t of tokens) this._set.delete(t);
        this._syncToElement();
    }
    contains(token) {
        return this._set.has(token);
    }
    toggle(token) {
        if (this._set.has(token)) {
            this._set.delete(token);
        } else {
            this._set.add(token);
        }
        this._syncToElement();
    }
}

class MockTextNode {
    constructor(text) {
        this.nodeType = 3;
        this.textContent = String(text);
        this.parentElement = null;
    }
}

class MockElement {
    constructor(tagName, id = '', ownerDocument = null) {
        this.nodeType = 1;
        this.tagName = String(tagName || 'div').toUpperCase();
        this.id = id;
        this._ownerDocument = ownerDocument;
        this._className = '';
        this.classList = new MockClassList(this);
        this.attributes = new Map();
        this.children = [];
        this.parentElement = null;
        this.style = {};
        this.value = '';
        this.disabled = false;
        this._textContent = '';
        this._rawInnerHTML = '';
        this.listeners = new Map();
    }

    get className() {
        return this._className;
    }
    set className(val) {
        this._className = String(val || '');
        this.classList._syncFromString(this._className);
    }

    get textContent() {
        if (this.children.length === 0) return this._textContent;
        return this.children.map((c) => c.textContent).join('');
    }
    set textContent(val) {
        this.children = [];
        this._rawInnerHTML = '';
        this._textContent = val === null || val === undefined ? '' : String(val);
    }

    get innerHTML() {
        return this._rawInnerHTML;
    }
    set innerHTML(val) {
        this._rawInnerHTML = String(val || '');
        this.children = [];
        this._textContent = this._rawInnerHTML;
        // Parse tags and text segments to approximate DOM textContent and detect HTML injection
        const tokenRegex = /<([a-zA-Z][a-zA-Z0-9-]*)(\s[^>]*)?>|<\/[a-zA-Z][a-zA-Z0-9-]*>|([^<]+)/g;
        let match;
        while ((match = tokenRegex.exec(this._rawInnerHTML)) !== null) {
            if (match[1]) {
                const tag = match[1].toLowerCase();
                const child = new MockElement(tag, '', this._ownerDocument);
                if (tag === 'a' && match[2]) {
                    const hrefMatch = /href=["']([^"']+)["']/i.exec(match[2]);
                    if (hrefMatch) child.setAttribute('href', hrefMatch[1]);
                }
                child.parentElement = this;
                this.children.push(child);
            } else if (match[3]) {
                const txt = new MockTextNode(match[3]);
                txt.parentElement = this;
                this.children.push(txt);
            }
        }
    }

    setAttribute(name, value) {
        const key = String(name);
        const val = String(value);
        this.attributes.set(key, val);
        if (key === 'id') {
            this.id = val;
            if (this._ownerDocument) this._ownerDocument._register(this);
        } else if (key === 'class') {
            this.className = val;
        }
    }
    getAttribute(name) {
        return this.attributes.has(name) ? this.attributes.get(name) : null;
    }
    removeAttribute(name) {
        this.attributes.delete(name);
    }

    appendChild(child) {
        if (!child) return child;
        if (child.parentElement) {
            child.parentElement.removeChild(child);
        }
        child.parentElement = this;
        this.children.push(child);
        if (child.nodeType === 1 && this._ownerDocument) {
            this._ownerDocument._registerSubtree(child);
        }
        return child;
    }

    prepend(child) {
        if (!child) return;
        if (child.parentElement) {
            child.parentElement.removeChild(child);
        }
        child.parentElement = this;
        this.children.unshift(child);
        if (child.nodeType === 1 && this._ownerDocument) {
            this._ownerDocument._registerSubtree(child);
        }
    }

    insertBefore(newNode, refNode) {
        if (!refNode) return this.appendChild(newNode);
        const idx = this.children.indexOf(refNode);
        if (idx === -1) return this.appendChild(newNode);
        if (newNode.parentElement) newNode.parentElement.removeChild(newNode);
        newNode.parentElement = this;
        this.children.splice(idx, 0, newNode);
        if (newNode.nodeType === 1 && this._ownerDocument) {
            this._ownerDocument._registerSubtree(newNode);
        }
        return newNode;
    }

    removeChild(child) {
        const idx = this.children.indexOf(child);
        if (idx >= 0) {
            this.children.splice(idx, 1);
            child.parentElement = null;
        }
        return child;
    }

    remove() {
        if (this.parentElement) {
            this.parentElement.removeChild(this);
        }
        if (this.id && this._ownerDocument) {
            this._ownerDocument._elements.delete(this.id);
        }
    }

    getContext() {
        return {};
    }

    addEventListener(type, fn) {
        if (!this.listeners.has(type)) this.listeners.set(type, []);
        this.listeners.get(type).push(fn);
    }

    querySelector(selector) {
        return this.querySelectorAll(selector)[0] || null;
    }

    querySelectorAll(selector) {
        const results = [];
        const matchEl = (el) => {
            if (el.nodeType !== 1) return false;
            if (selector.startsWith('#')) return el.id === selector.slice(1);
            if (selector.startsWith('.')) return el.classList.contains(selector.slice(1));
            return el.tagName === selector.toUpperCase();
        };
        const walk = (node) => {
            for (const child of node.children) {
                if (child.nodeType === 1) {
                    if (matchEl(child)) results.push(child);
                    walk(child);
                }
            }
        };
        walk(this);
        return results;
    }
}

class MockDocument {
    constructor() {
        this._elements = new Map();
        this._listeners = new Map();
        this.body = new MockElement('body', '', this);
    }
    _register(el) {
        if (el.id) this._elements.set(el.id, el);
    }
    _registerSubtree(el) {
        if (el.id) this._elements.set(el.id, el);
        for (const c of el.children) {
            if (c.nodeType === 1) this._registerSubtree(c);
        }
    }
    registerElement(id, tagName = 'div', attrs = {}) {
        const el = new MockElement(tagName, id, this);
        if (attrs.className) el.className = attrs.className;
        if (attrs.value !== undefined) el.value = String(attrs.value);
        if (attrs.textContent !== undefined) el.textContent = attrs.textContent;
        if (attrs.parent) attrs.parent.appendChild(el);
        this._elements.set(id, el);
        return el;
    }
    getElementById(id) {
        return this._elements.get(id) || null;
    }
    createElement(tag) {
        return new MockElement(tag, '', this);
    }
    createTextNode(text) {
        return new MockTextNode(text);
    }
    querySelectorAll(selector) {
        return this.body.querySelectorAll(selector);
    }
    querySelector(selector) {
        return this.body.querySelector(selector);
    }
    addEventListener(type, fn) {
        if (!this._listeners.has(type)) this._listeners.set(type, []);
        this._listeners.get(type).push(fn);
    }
    dispatchDOMContentLoaded() {
        const handlers = this._listeners.get('DOMContentLoaded') || [];
        for (const fn of handlers) fn();
    }
}

class MockStorage {
    constructor(initial = {}) {
        this._data = new Map(Object.entries(initial));
    }
    getItem(key) {
        return this._data.has(key) ? this._data.get(key) : null;
    }
    setItem(key, value) {
        this._data.set(String(key), String(value));
    }
    removeItem(key) {
        this._data.delete(String(key));
    }
    clear() {
        this._data.clear();
    }
}

function createEnv({
    sessionInit = {},
    localInit = {},
    fetchImpl = async () => { throw new Error('unexpected fetch'); },
    page = 'predict',
} = {}) {
    const document = new MockDocument();
    const sessionStorage = new MockStorage(sessionInit);
    const localStorage = new MockStorage(localInit);
    const redirects = [];
    const fetchCalls = [];
    const chartInstances = [];

    const window = {
        location: {
            _href: '/',
            get href() { return this._href; },
            set href(val) {
                this._href = String(val);
                redirects.push(String(val));
            },
        },
        sessionStorage,
        localStorage,
        document,
    };

    class MockChart {
        constructor(ctx, config) {
            this.ctx = ctx;
            this.config = config;
            this.data = config.data;
            this.options = config.options;
            this.updated = false;
            this.destroyed = false;
            chartInstances.push(this);
        }
        update() {
            this.updated = true;
        }
        destroy() {
            this.destroyed = true;
        }
    }

    const wrappedFetch = async (url, options = {}) => {
        fetchCalls.push({ url, options });
        return fetchImpl(url, options);
    };

    // Common base elements
    document.registerElement('flashContainer', 'div', { parent: document.body });
    document.registerElement('authSection', 'div', { parent: document.body });
    document.registerElement('loginBtn', 'button', { parent: document.body });
    document.registerElement('userSection', 'div', { parent: document.body });
    document.registerElement('usernameBadge', 'span', { parent: document.body });

    if (page === 'predict') {
        const fields = {
            age: '35',
            income: '72000',
            employment_length: '5',
            loan_amount: '25000',
            interest_rate: '5.5',
            credit_score: '720',
            debt_to_income: '35',
            num_credit_lines: '5',
            num_late_payments: '1',
            loan_purpose: 'personal',
            home_ownership: 'own',
            annual_revenue: '85000',
            monthly_expenses: '3500',
            savings_balance: '15000',
        };
        for (const [id, value] of Object.entries(fields)) {
            document.registerElement(id, 'input', { value, parent: document.body });
        }
        document.registerElement('submitBtn', 'button', { parent: document.body });
        document.registerElement('submitText', 'span', { parent: document.body });
        document.registerElement('submitSpinner', 'span', { className: 'd-none', parent: document.body });
        document.registerElement('resultsPlaceholder', 'div', { parent: document.body });
        document.registerElement('loadingCard', 'div', { className: 'd-none', parent: document.body });
        const resultsSection = document.registerElement('resultsSection', 'div', { className: 'd-none', parent: document.body });
        document.registerElement('gaugeScore', 'text', { textContent: '—', parent: resultsSection });
        document.registerElement('gaugeArc', 'path', { parent: resultsSection });
        document.registerElement('riskLevelBadge', 'span', { textContent: '—', parent: resultsSection });
        const shapWrapper = document.createElement('div');
        resultsSection.appendChild(shapWrapper);
        document.registerElement('shapChart', 'canvas', { parent: shapWrapper });
        document.registerElement('topFactorsList', 'ol', { parent: resultsSection });
    } else if (page === 'dashboard') {
        document.registerElement('totalPredictions', 'h2', { textContent: 'n/a', parent: document.body });
        document.registerElement('avgRiskScore', 'h2', { textContent: 'n/a', parent: document.body });
        document.registerElement('highRiskPct', 'h2', { textContent: 'n/a', parent: document.body });
        document.registerElement('modelAccuracy', 'h2', { textContent: 'n/a', parent: document.body });
        document.registerElement('modelAccuracyLabel', 'p', { textContent: 'Test Accuracy', parent: document.body });
        const chartParent = document.createElement('div');
        document.body.appendChild(chartParent);
        document.registerElement('riskDistributionChart', 'canvas', { parent: chartParent });
        document.registerElement('recentPredictionsBody', 'tbody', { parent: document.body });
    }

    const timers = [];
    const context = vm.createContext({
        window,
        document,
        sessionStorage,
        localStorage,
        fetch: wrappedFetch,
        Chart: MockChart,
        console: { log() {}, warn() {}, error() {} },
        setTimeout: (fn, ms) => {
            timers.push({ fn, ms });
            return timers.length;
        },
        clearTimeout: () => {},
        encodeURI,
        JSON,
        Object,
        Array,
        Math,
        Number,
        String,
        Boolean,
        Date,
        Promise,
    });

    vm.runInContext(MAIN_JS_SOURCE, context, { filename: 'static/js/main.js' });

    return {
        context,
        document,
        window,
        sessionStorage,
        localStorage,
        redirects,
        fetchCalls,
        chartInstances,
        timers,
        makeSubmitEvent() {
            return {
                preventDefault() {},
                target: {
                    checkValidity: () => true,
                    classList: new MockClassList(document.createElement('form')),
                },
            };
        },
    };
}

function jsonResponse(body, status = 200) {
    return {
        ok: status >= 200 && status < 300,
        status,
        json: async () => body,
    };
}

function textAll(node) {
    return node.textContent || '';
}

// ============================================================================
// PART 1 & PART 2: Prediction submission & validation
// ============================================================================

test('1. Successful prediction displays genuine results', async () => {
    const env = createEnv({
        sessionInit: { rm_token: 'tok-123' },
        fetchImpl: async () => jsonResponse({
            status: 'success',
            prediction_saved: true,
            data: {
                risk_score: 0.42,
                risk_level: 'medium',
                shap_available: true,
                shap_metadata: { base_value: 0.35, output_space: "probability", model_scope: "ensemble" },
                shap_explanation: { credit_score: -0.15, debt_to_income: 0.22 },
                prediction_saved: true,
            },
        }),
    });

    await env.context.handlePredictionSubmit(env.makeSubmitEvent());

    assert.equal(env.document.getElementById('resultsSection').classList.contains('d-none'), false);
    assert.equal(env.document.getElementById('gaugeScore').textContent, '42.0%');
    assert.equal(env.document.getElementById('riskLevelBadge').textContent, 'MEDIUM RISK');
    assert.equal(env.chartInstances.length, 1);
    assert.equal(env.document.getElementById('submitBtn').disabled, false);
});

test('2. Partial success displays results and persistent save warning', async () => {
    const env = createEnv({
        sessionInit: { rm_token: 'tok-123' },
        fetchImpl: async () => jsonResponse({
            status: 'partial_success',
            prediction_saved: false,
            save_error: 'DB write failed',
            data: {
                risk_score: 0.73,
                risk_level: 'high',
                shap_available: true,
                shap_explanation: { num_late_payments: 0.31 },
                prediction_saved: false,
            },
        }),
    });

    await env.context.handlePredictionSubmit(env.makeSubmitEvent());

    assert.equal(env.fetchCalls.length, 1, 'must not auto-resubmit');
    assert.equal(env.document.getElementById('resultsSection').classList.contains('d-none'), false);
    assert.equal(env.document.getElementById('gaugeScore').textContent, '73.0%');
    assert.equal(env.document.getElementById('riskLevelBadge').textContent, 'HIGH RISK');

    const resultsText = textAll(env.document.getElementById('resultsSection'));
    assert.match(
        resultsText,
        /Prediction generated successfully but could not be saved\.\s*It will not appear in prediction history\./
    );
    const flashText = textAll(env.document.getElementById('flashContainer'));
    assert.doesNotMatch(flashText, /Prediction failed/i);
});

test('2b. prediction_saved=false with status="success" still shows save warning', async () => {
    const env = createEnv({
        sessionInit: { rm_token: 'tok-123' },
        fetchImpl: async () => jsonResponse({
            status: 'success',
            prediction_saved: false,
            data: {
                risk_score: 0.25,
                risk_level: 'low',
                shap_available: false,
                prediction_saved: false,
            },
        }),
    });

    await env.context.handlePredictionSubmit(env.makeSubmitEvent());

    assert.equal(env.document.getElementById('resultsSection').classList.contains('d-none'), false);
    assert.equal(env.document.getElementById('gaugeScore').textContent, '25.0%');
    assert.match(
        textAll(env.document.getElementById('resultsSection')),
        /Prediction generated successfully but could not be saved\.\s*It will not appear in prediction history\./
    );
});

test('3. Subsequent successful submission removes previous save warning', async () => {
    let callCount = 0;
    const env = createEnv({
        sessionInit: { rm_token: 'tok-123' },
        fetchImpl: async () => {
            callCount += 1;
            if (callCount === 1) {
                return jsonResponse({
                    status: 'partial_success',
                    prediction_saved: false,
                    data: { risk_score: 0.65, risk_level: 'high', prediction_saved: false },
                });
            }
            return jsonResponse({
                status: 'success',
                prediction_saved: true,
                data: { risk_score: 0.18, risk_level: 'low', prediction_saved: true },
            });
        },
    });

    await env.context.handlePredictionSubmit(env.makeSubmitEvent());
    assert.match(textAll(env.document.getElementById('resultsSection')), /could not be saved/i);

    await env.context.handlePredictionSubmit(env.makeSubmitEvent());
    assert.doesNotMatch(textAll(env.document.getElementById('resultsSection')), /could not be saved/i);
    assert.equal(env.document.getElementById('gaugeScore').textContent, '18.0%');
    assert.equal(env.document.getElementById('riskLevelBadge').textContent, 'LOW RISK');
});

test('4. Missing risk_score does not display 0%', async () => {
    const env = createEnv({
        sessionInit: { rm_token: 'tok-123' },
        fetchImpl: async () => jsonResponse({
            status: 'success',
            data: { risk_level: 'low' },
        }),
    });

    await env.context.handlePredictionSubmit(env.makeSubmitEvent());

    assert.equal(env.document.getElementById('resultsSection').classList.contains('d-none'), true);
    assert.notEqual(env.document.getElementById('gaugeScore').textContent, '0.0%');
    assert.match(textAll(env.document.getElementById('flashContainer')), /The server returned invalid prediction data\./);
    assert.equal(env.document.getElementById('submitBtn').disabled, false);
});

test('5. Missing risk_level does not display LOW RISK', async () => {
    const env = createEnv({
        sessionInit: { rm_token: 'tok-123' },
        fetchImpl: async () => jsonResponse({
            status: 'success',
            data: { risk_score: 0.5 },
        }),
    });

    await env.context.handlePredictionSubmit(env.makeSubmitEvent());

    assert.equal(env.document.getElementById('resultsSection').classList.contains('d-none'), true);
    assert.notEqual(env.document.getElementById('riskLevelBadge').textContent, 'LOW RISK');
    assert.match(textAll(env.document.getElementById('flashContainer')), /The server returned invalid prediction data\./);
});

test('6. Genuine numeric score of 0 is accepted', async () => {
    const env = createEnv({
        sessionInit: { rm_token: 'tok-123' },
        fetchImpl: async () => jsonResponse({
            status: 'success',
            data: { risk_score: 0, risk_level: 'low', shap_available: false },
        }),
    });

    await env.context.handlePredictionSubmit(env.makeSubmitEvent());

    assert.equal(env.document.getElementById('resultsSection').classList.contains('d-none'), false);
    assert.equal(env.document.getElementById('gaugeScore').textContent, '0.0%');
    assert.equal(env.document.getElementById('riskLevelBadge').textContent, 'LOW RISK');
    assert.equal(textAll(env.document.getElementById('flashContainer')), '');
});

test('7. NaN, Infinity, strings and out-of-range scores are rejected', async () => {
    const badScores = [NaN, Infinity, -Infinity, '0.5', null, -0.01, 1.01, true, {}];
    for (const badScore of badScores) {
        const env = createEnv({ sessionInit: { rm_token: 'tok-123' } });
        env.document.getElementById('resultsSection').classList.remove('d-none');
        env.context.displayPredictionResults({ risk_score: badScore, risk_level: 'low' });
        assert.equal(
            env.document.getElementById('resultsSection').classList.contains('d-none'),
            true,
            `expected score ${String(badScore)} to be rejected`
        );
        assert.match(
            textAll(env.document.getElementById('flashContainer')),
            /The server returned invalid prediction data\./,
            `expected error message for score ${String(badScore)}`
        );
    }
});

test('8. Invalid risk levels are rejected', async () => {
    const badLevels = ['critical', '', 'unknown', null, 123, {}];
    for (const badLevel of badLevels) {
        const env = createEnv({ sessionInit: { rm_token: 'tok-123' } });
        env.document.getElementById('resultsSection').classList.remove('d-none');
        env.context.displayPredictionResults({ risk_score: 0.4, risk_level: badLevel });
        assert.equal(
            env.document.getElementById('resultsSection').classList.contains('d-none'),
            true,
            `expected risk_level ${String(badLevel)} to be rejected`
        );
        assert.match(
            textAll(env.document.getElementById('flashContainer')),
            /The server returned invalid prediction data\./
        );
    }
});

test('9. SHAP unavailability does not hide a valid prediction', async () => {
    const env = createEnv({
        sessionInit: { rm_token: 'tok-123' },
        fetchImpl: async () => jsonResponse({
            status: 'success',
            data: {
                risk_score: 0.55,
                risk_level: 'medium',
                shap_available: false,
                shap_error: 'TreeExplainer unsupported',
                shap_explanation: null,
            },
        }),
    });

    await env.context.handlePredictionSubmit(env.makeSubmitEvent());

    assert.equal(env.document.getElementById('resultsSection').classList.contains('d-none'), false);
    assert.equal(env.document.getElementById('gaugeScore').textContent, '55.0%');
    assert.equal(env.document.getElementById('riskLevelBadge').textContent, 'MEDIUM RISK');
    assert.match(
        textAll(env.document.getElementById('shapUnavailableMsg')),
        /SHAP explanation not available/
    );
});

// ============================================================================
// PART 3, 4 & 5: Dashboard reliability & auth consistency
// ============================================================================

test('10. Logged-out dashboard makes no protected API requests', async () => {
    const env = createEnv({
        page: 'dashboard',
        localInit: { rm_token: 'legacy-should-be-ignored' },
        fetchImpl: async (url) => {
            throw new Error(`Should not fetch ${url} when logged out`);
        },
    });

    env.document.dispatchDOMContentLoaded();
    await new Promise((r) => setTimeout(r, 10));

    assert.equal(env.fetchCalls.length, 0);
    assert.equal(env.redirects.length, 0);
    assert.equal(env.document.getElementById('totalPredictions').textContent, 'n/a');
    assert.equal(env.document.getElementById('avgRiskScore').textContent, 'n/a');
    assert.equal(env.document.getElementById('highRiskPct').textContent, 'n/a');
    assert.equal(env.document.getElementById('modelAccuracy').textContent, 'n/a');
    assert.equal(env.chartInstances.length, 0, 'must not render empty misleading chart when logged out');

    const bodyText = textAll(env.document.getElementById('recentPredictionsBody'));
    assert.match(bodyText, /Log in to view prediction statistics and recent activity\./);
    const links = env.document.getElementById('recentPredictionsBody').querySelectorAll('a');
    assert.ok(links.some((a) => a.getAttribute('href') === '/login'), 'must include working /login link');
});

test('11. Authenticated dashboard displays actual API statistics', async () => {
    const env = createEnv({
        page: 'dashboard',
        sessionInit: { rm_token: 'valid-tok', rm_username: 'alice', rm_role: 'analyst' },
        fetchImpl: async (url) => {
            if (url.startsWith('/api/prediction-stats')) {
                return jsonResponse({
                    status: 'success',
                    total_predictions: 25,
                    average_risk_score: 0.44,
                    high_risk_percentage: 20.0,
                    model_accuracy: 87.5,
                    model_accuracy_label: 'Test Accuracy',
                    data: {
                        total_predictions: 25,
                        avg_risk_score: 0.44,
                        risk_level_counts: { low: 10, medium: 10, high: 5 },
                    },
                });
            }
            if (url.startsWith('/api/prediction-history')) {
                return jsonResponse({
                    status: 'success',
                    data: [
                        {
                            timestamp: '2026-12-30 12:00:00',
                            risk_score: 0.42,
                            risk_level: 'medium',
                            input_data: { age: 35, income: 70000, loan_amount: 20000 },
                        },
                    ],
                });
            }
            throw new Error(`Unexpected URL: ${url}`);
        },
    });

    env.document.dispatchDOMContentLoaded();
    await new Promise((r) => setTimeout(r, 10));

    assert.equal(env.document.getElementById('totalPredictions').textContent, '25');
    assert.equal(env.document.getElementById('avgRiskScore').textContent, '0.44');
    assert.equal(env.document.getElementById('highRiskPct').textContent, '20.0%');
    assert.equal(env.document.getElementById('modelAccuracy').textContent, '87.5%');
});

test('12. Risk distribution chart uses genuine backend counts', async () => {
    const env = createEnv({
        page: 'dashboard',
        sessionInit: { rm_token: 'valid-tok' },
        fetchImpl: async (url) => {
            if (url.startsWith('/api/prediction-stats')) {
                return jsonResponse({
                    status: 'success',
                    total_predictions: 12,
                    average_risk_score: 0.5,
                    high_risk_percentage: 25.0,
                    model_accuracy: 0.9,
                    data: {
                        total_predictions: 12,
                        avg_risk_score: 0.5,
                        risk_level_counts: { low: 4, medium: 5, high: 3 },
                    },
                });
            }
            return jsonResponse({ status: 'success', data: [] });
        },
    });

    env.document.dispatchDOMContentLoaded();
    await new Promise((r) => setTimeout(r, 10));

    assert.equal(env.chartInstances.length, 1);
    const chart = env.chartInstances[0];
    assert.deepEqual(Array.from(chart.data.datasets[0].data), [4, 5, 3]);
    assert.equal(chart.config.type, 'doughnut');
});

test('13. Empty database displays correct empty state', async () => {
    const env = createEnv({
        page: 'dashboard',
        sessionInit: { rm_token: 'valid-tok' },
        fetchImpl: async (url) => {
            if (url.startsWith('/api/prediction-stats')) {
                return jsonResponse({
                    status: 'success',
                    total_predictions: 0,
                    average_risk_score: null,
                    high_risk_percentage: null,
                    model_accuracy: 84.0,
                    data: {
                        total_predictions: 0,
                        avg_risk_score: null,
                        risk_level_counts: {},
                    },
                });
            }
            return jsonResponse({ status: 'success', data: [] });
        },
    });

    env.document.dispatchDOMContentLoaded();
    await new Promise((r) => setTimeout(r, 10));

    assert.equal(env.document.getElementById('totalPredictions').textContent, '0');
    assert.equal(env.document.getElementById('avgRiskScore').textContent, 'n/a');
    assert.equal(env.document.getElementById('highRiskPct').textContent, 'n/a');
    assert.equal(env.document.getElementById('modelAccuracy').textContent, '84.0%');
    assert.match(textAll(env.document.getElementById('recentPredictionsBody')), /No predictions yet/);
    assert.equal(env.chartInstances.length, 0, 'must not display misleading empty doughnut chart');
});

test('14. HTTP 401 clears auth (including legacy localStorage) and redirects once', async () => {
    const env = createEnv({
        page: 'dashboard',
        sessionInit: { rm_token: 'expired-tok', rm_username: 'alice', rm_role: 'analyst' },
        localInit: { rm_token: 'legacy-tok', rm_username: 'legacy-u', rm_role: 'legacy-r' },
        fetchImpl: async () => jsonResponse({ status: 'error', message: 'Token expired' }, 401),
    });

    env.document.dispatchDOMContentLoaded();
    await new Promise((r) => setTimeout(r, 10));

    assert.equal(env.sessionStorage.getItem('rm_token'), null);
    assert.equal(env.sessionStorage.getItem('rm_username'), null);
    assert.equal(env.sessionStorage.getItem('rm_role'), null);
    assert.equal(env.localStorage.getItem('rm_token'), null);
    assert.equal(env.localStorage.getItem('rm_username'), null);
    assert.equal(env.localStorage.getItem('rm_role'), null);
    assert.deepEqual(env.redirects, ['/login'], 'simultaneous 401s must redirect only once');
});

test('15. HTTP 500 and network failures display visible errors independently', async () => {
    const env = createEnv({
        page: 'dashboard',
        sessionInit: { rm_token: 'valid-tok' },
        fetchImpl: async (url) => {
            if (url.startsWith('/api/prediction-stats')) {
                return jsonResponse({ status: 'error', message: 'Database error' }, 500);
            }
            if (url.startsWith('/api/prediction-history')) {
                return jsonResponse({
                    status: 'success',
                    data: [{ timestamp: '2026-12-30 12:00:00', risk_score: 0.2, risk_level: 'low', input_data: { age: 30 } }],
                });
            }
            throw new Error(`Unexpected URL: ${url}`);
        },
    });

    env.document.dispatchDOMContentLoaded();
    await new Promise((r) => setTimeout(r, 10));

    assert.equal(env.document.getElementById('totalPredictions').textContent, 'n/a');
    assert.match(textAll(env.document.getElementById('flashContainer')), /Failed to load prediction statistics/i);
    assert.match(textAll(env.document.getElementById('recentPredictionsBody')), /Age 30/, 'history should still load');

    // Network failure on stats
    const env2 = createEnv({
        page: 'dashboard',
        sessionInit: { rm_token: 'valid-tok' },
        fetchImpl: async () => { throw new Error('Network down'); },
    });

    env2.document.dispatchDOMContentLoaded();
    await new Promise((r) => setTimeout(r, 10));

    assert.match(textAll(env2.document.getElementById('flashContainer')), /Failed to load prediction statistics/i);
    assert.match(textAll(env2.document.getElementById('recentPredictionsBody')), /Failed to load recent predictions/i);
});

test('16. Dashboard initialization does not duplicate API requests', async () => {
    const env = createEnv({
        page: 'dashboard',
        sessionInit: { rm_token: 'valid-tok' },
        fetchImpl: async (url) => {
            if (url.startsWith('/api/prediction-stats')) {
                return jsonResponse({
                    status: 'success',
                    total_predictions: 1,
                    average_risk_score: 0.3,
                    high_risk_percentage: 0,
                    model_accuracy: 88.0,
                    data: { risk_level_counts: { low: 0, medium: 1, high: 0 } },
                });
            }
            return jsonResponse({ status: 'success', data: [] });
        },
    });

    env.document.dispatchDOMContentLoaded();
    env.document.dispatchDOMContentLoaded();
    await new Promise((r) => setTimeout(r, 10));

    const statsCalls = env.fetchCalls.filter((c) => c.url.startsWith('/api/prediction-stats'));
    const historyCalls = env.fetchCalls.filter((c) => c.url.startsWith('/api/prediction-history'));
    assert.equal(statsCalls.length, 1);
    assert.equal(historyCalls.length, 1);
});

// ============================================================================
// PART 6: Safe notification rendering
// ============================================================================

test('17. HTML-like notification text is rendered as plain text', () => {
    const env = createEnv({ page: 'predict' });
    const payload = '<img src=x onerror=alert(1)><b>bold</b>';

    env.context.showNotification(payload, 'danger');

    const container = env.document.getElementById('flashContainer');
    assert.equal(container.children.length, 1);
    const alert = container.children[0];
    assert.equal(alert.querySelectorAll('img').length, 0, 'must not create img element');
    assert.equal(alert.querySelectorAll('b').length, 0, 'must not create b element');
    assert.ok(alert.textContent.includes(payload), 'payload must appear verbatim as text');
    assert.equal(alert.querySelectorAll('i').length, 1, 'must preserve icon element');
    assert.equal(alert.querySelectorAll('button').length, 1, 'must preserve close button');
});

// ============================================================================
// PART 5: Logout clears all auth keys
// ============================================================================

test('18. Logout clears authentication keys from sessionStorage and legacy localStorage', () => {
    const env = createEnv({
        sessionInit: { rm_token: 'tok', rm_username: 'alice', rm_role: 'analyst' },
        localInit: { rm_token: 'legacy-tok', rm_username: 'legacy-alice', rm_role: 'legacy-role' },
    });

    env.context.handleLogout();

    assert.equal(env.sessionStorage.getItem('rm_token'), null);
    assert.equal(env.sessionStorage.getItem('rm_username'), null);
    assert.equal(env.sessionStorage.getItem('rm_role'), null);
    assert.equal(env.localStorage.getItem('rm_token'), null);
    assert.equal(env.localStorage.getItem('rm_username'), null);
    assert.equal(env.localStorage.getItem('rm_role'), null);
});

// ============================================================================
// PART 2: Failed submissions restore form controls and hide stale results
// ============================================================================

test('19. Failed submissions restore form controls and hide stale prediction results', async () => {
    let callCount = 0;
    const env = createEnv({
        sessionInit: { rm_token: 'tok-123' },
        fetchImpl: async () => {
            callCount += 1;
            if (callCount === 1) {
                return jsonResponse({
                    status: 'success',
                    data: { risk_score: 0.81, risk_level: 'high' },
                });
            }
            return jsonResponse({ status: 'error', message: 'Model error' }, 500);
        },
    });

    await env.context.handlePredictionSubmit(env.makeSubmitEvent());
    assert.equal(env.document.getElementById('resultsSection').classList.contains('d-none'), false);

    await env.context.handlePredictionSubmit(env.makeSubmitEvent());
    assert.equal(env.document.getElementById('resultsSection').classList.contains('d-none'), true);
    assert.equal(env.document.getElementById('submitBtn').disabled, false);
    assert.equal(env.document.getElementById('submitText').classList.contains('d-none'), false);
    assert.equal(env.document.getElementById('submitSpinner').classList.contains('d-none'), true);
    assert.equal(env.document.getElementById('loadingCard').classList.contains('d-none'), true);
    assert.equal(env.document.getElementById('resultsPlaceholder').classList.contains('d-none'), false);
});

// ============================================================================
// TASK 10A: Genuine model evaluation metrics rendering
// ============================================================================

test('20. Dashboard displays 76.4% for API percentage 76.4 and dynamic label', async () => {
    const env = createEnv({
        page: 'dashboard',
        sessionInit: { rm_token: 'valid-tok' },
        fetchImpl: async (url) => {
            if (url.startsWith('/api/prediction-stats')) {
                return jsonResponse({
                    status: 'success',
                    total_predictions: 5,
                    average_risk_score: 0.4,
                    high_risk_percentage: 20.0,
                    model_accuracy: 76.4,
                    model_accuracy_label: 'Latest Evaluation Accuracy',
                    data: { risk_level_counts: { low: 2, medium: 2, high: 1 } },
                });
            }
            return jsonResponse({ status: 'success', data: [] });
        },
    });

    env.document.dispatchDOMContentLoaded();
    await new Promise((r) => setTimeout(r, 10));

    assert.equal(env.document.getElementById('modelAccuracy').textContent, '76.4%');
    assert.equal(env.document.getElementById('modelAccuracyLabel').textContent, 'Latest Evaluation Accuracy');
});

test('21. Dashboard renders 0.0% for zero accuracy and Not Available for null/invalid', async () => {
    const envZero = createEnv({
        page: 'dashboard',
        sessionInit: { rm_token: 'valid-tok' },
        fetchImpl: async (url) => {
            if (url.startsWith('/api/prediction-stats')) {
                return jsonResponse({
                    status: 'success',
                    total_predictions: 1,
                    average_risk_score: 0.2,
                    high_risk_percentage: 0,
                    model_accuracy: 0,
                    model_accuracy_label: 'Test Accuracy',
                    data: { risk_level_counts: { low: 1, medium: 0, high: 0 } },
                });
            }
            return jsonResponse({ status: 'success', data: [] });
        },
    });

    envZero.document.dispatchDOMContentLoaded();
    await new Promise((r) => setTimeout(r, 10));
    assert.equal(envZero.document.getElementById('modelAccuracy').textContent, '0.0%');
    assert.equal(envZero.document.getElementById('modelAccuracyLabel').textContent, 'Test Accuracy');

    for (const badVal of [null, undefined, NaN, Infinity, -1, 101, '76.4', true]) {
        const envBad = createEnv({
            page: 'dashboard',
            sessionInit: { rm_token: 'valid-tok' },
            fetchImpl: async (url) => {
                if (url.startsWith('/api/prediction-stats')) {
                    return jsonResponse({
                        status: 'success',
                        total_predictions: 1,
                        average_risk_score: 0.2,
                        high_risk_percentage: 0,
                        model_accuracy: badVal,
                        data: { risk_level_counts: { low: 1, medium: 0, high: 0 } },
                    });
                }
                return jsonResponse({ status: 'success', data: [] });
            },
        });

        envBad.document.dispatchDOMContentLoaded();
        await new Promise((r) => setTimeout(r, 10));
        assert.equal(
            envBad.document.getElementById('modelAccuracy').textContent,
            'Not Available',
            `expected Not Available for ${String(badVal)}`
        );
    }
});

test('22. Small percentage accuracy (0.5) renders as 0.5% instead of 50.0%', async () => {
    const env = createEnv({
        page: 'dashboard',
        sessionInit: { rm_token: 'valid-tok' },
        fetchImpl: async (url) => {
            if (url.startsWith('/api/prediction-stats')) {
                return jsonResponse({
                    status: 'success',
                    total_predictions: 1,
                    average_risk_score: 0.2,
                    high_risk_percentage: 0,
                    model_accuracy: 0.5,
                    data: { risk_level_counts: { low: 1, medium: 0, high: 0 } },
                });
            }
            return jsonResponse({ status: 'success', data: [] });
        },
    });

    env.document.dispatchDOMContentLoaded();
    await new Promise((r) => setTimeout(r, 10));
    assert.equal(env.document.getElementById('modelAccuracy').textContent, '0.5%');
});

// ============================================================================
// TASK 10B: Debt-to-income percentage unit contract
// ============================================================================

test('23. Prediction form sends debt_to_income in percent with explicit unit', async () => {
    const env = createEnv({
        sessionInit: { rm_token: 'tok-123' },
        fetchImpl: async () => jsonResponse({
            status: 'success',
            prediction_saved: true,
            data: { risk_score: 0.31, risk_level: 'medium', shap_available: false },
        }),
    });

    env.document.getElementById('debt_to_income').value = '35';
    await env.context.handlePredictionSubmit(env.makeSubmitEvent());

    assert.equal(env.fetchCalls.length, 1);
    const sentBody = JSON.parse(env.fetchCalls[0].options.body);
    assert.equal(sentBody.debt_to_income, 35);
    assert.equal(sentBody.debt_to_income_unit, 'percent');
});

test('24. Prediction form preserves small percent DTI (0.5) without multiplying by 100', async () => {
    const env = createEnv({
        sessionInit: { rm_token: 'tok-123' },
        fetchImpl: async () => jsonResponse({
            status: 'success',
            prediction_saved: true,
            data: { risk_score: 0.12, risk_level: 'low', shap_available: false },
        }),
    });

    env.document.getElementById('debt_to_income').value = '0.5';
    await env.context.handlePredictionSubmit(env.makeSubmitEvent());

    const sentBody = JSON.parse(env.fetchCalls[0].options.body);
    assert.equal(sentBody.debt_to_income, 0.5);
    assert.equal(sentBody.debt_to_income_unit, 'percent');
});

test('25. Prediction form preserves zero DTI and other applicant fields', async () => {
    const env = createEnv({
        sessionInit: { rm_token: 'tok-123' },
        fetchImpl: async () => jsonResponse({
            status: 'success',
            prediction_saved: true,
            data: { risk_score: 0.1, risk_level: 'low', shap_available: false },
        }),
    });

    env.document.getElementById('debt_to_income').value = '0';
    await env.context.handlePredictionSubmit(env.makeSubmitEvent());

    const sentBody = JSON.parse(env.fetchCalls[0].options.body);
    assert.equal(sentBody.debt_to_income, 0);
    assert.equal(sentBody.debt_to_income_unit, 'percent');
    assert.equal(sentBody.age, 35);
    assert.equal(sentBody.income, 72000);
    assert.equal(sentBody.credit_score, 720);
    assert.equal(sentBody.loan_purpose, 'personal');
});

test('26. Predict template exposes percentage DTI attributes and helper text', () => {
    const html = fs.readFileSync(path.resolve('templates/predict.html'), 'utf8');
    assert.match(html, /Debt-to-Income Ratio \(%\)/);
    assert.match(html, /min="0"\s+max="100"\s+step="0\.01"/);
    assert.match(html, /placeholder="e\.g\. 35"/);
    assert.match(html, /Enter 35 for a debt-to-income ratio of 35%\./);
    assert.match(html, /Enter a DTI percentage between 0 and 100\./);
});

test('Probability SHAP uses signed percentage points, clears old charts and accepts zero', () => {
    const env = createEnv();
    const meta = { base_value: 0.25, output_space: 'probability', model_scope: 'ensemble' };
    const data = { risk_score: 0.35, risk_level: 'medium', shap_metadata: meta,
        shap_available: true, shap_explanation: { debt_to_income: 0.15, income: -0.05 } };
    env.context.displayPredictionResults(data);
    const chart = env.chartInstances[0];
    assert.deepEqual(Array.from(chart.data.datasets[0].data), [15, -5]);
    assert.equal(chart.data.labels[0], 'Debt-to-income ratio');
    assert.equal(env.context.formatPoints(-5), '-5.00 pp');
    env.context.displayPredictionResults({ ...data, risk_score: 0.4 });
    assert.equal(chart.destroyed, true);
    assert.equal(env.document.getElementById('shapChart').style.display, 'none');
    assert.equal(textAll(env.document.getElementById('topFactorsList')), '');
    env.context.displayPredictionResults({ ...data, risk_score: 0.25, shap_explanation: { income: 0 } });
    assert.equal(env.chartInstances.length, 2);
    env.context.resetPrediction();
    assert.equal(env.chartInstances[1].destroyed, true);
});

test('Reset invalidates an in-flight prediction', async () => {
    let resolve;
    const env = createEnv({ fetchImpl: () => new Promise(done => { resolve = done; }) });
    const pending = env.context.handlePredictionSubmit(env.makeSubmitEvent());
    env.context.resetPrediction();
    resolve(jsonResponse({ status: 'success', data: { risk_score: 0.8, risk_level: 'high' } }));
    await pending;
    assert.ok(env.document.getElementById('resultsSection').classList.contains('d-none'));
});
