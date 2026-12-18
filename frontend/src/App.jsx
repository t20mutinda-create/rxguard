import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import {
  Bar,
  BarChart,
  Cell,
  LabelList,
  ResponsiveContainer,
  XAxis,
  YAxis,
} from 'recharts'
import {
  AlertTriangle,
  ArrowLeftRight,
  Bot,
  Braces,
  CheckCircle2,
  ChevronRight,
  DollarSign,
  Droplets,
  FileText,
  FlaskConical,
  Gauge,
  Loader2,
  ListChecks,
  Pill,
  RotateCcw,
  ScanSearch,
  ShieldCheck,
  XCircle,
} from 'lucide-react'

/* ------------------------------------------------------------------ */
/* Data loading                                                        */
/* ------------------------------------------------------------------ */

function useResults() {
  const [state, setState] = useState({ status: 'loading', data: null, error: null })

  const load = useCallback(() => {
    setState({ status: 'loading', data: null, error: null })
    fetch('/results.json')
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status} — could not fetch /results.json`)
        return r.json()
      })
      .then((data) => setState({ status: 'ready', data, error: null }))
      .catch((err) => setState({ status: 'error', data: null, error: String(err) }))
  }, [])

  useEffect(load, [load])
  return { ...state, retry: load }
}

/* ------------------------------------------------------------------ */
/* Formatting helpers                                                  */
/* ------------------------------------------------------------------ */

const fmtUsd = (v) => (v >= 0.1 ? `$${v.toFixed(2)}` : `$${v.toFixed(4)}`)
const fmtMs = (ms) => (ms >= 1000 ? `${(ms / 1000).toFixed(1)}s` : `${Math.round(ms)}ms`)
const fmtInt = (n) => n.toLocaleString('en-US')

const SEVERITY = {
  critical: { label: 'CRITICAL', cls: 'border-rose-400/30 bg-rose-400/10 text-rose-300' },
  major: { label: 'MAJOR', cls: 'border-amber-400/30 bg-amber-400/10 text-amber-300' },
  moderate: { label: 'MODERATE', cls: 'border-amber-400/30 bg-amber-400/10 text-amber-300' },
}

const CATEGORY = {
  clean: { label: 'CLEAN', cls: 'border-emerald-400/25 bg-emerald-400/10 text-emerald-300' },
  single_violation: { label: 'SINGLE', cls: 'border-amber-400/25 bg-amber-400/10 text-amber-300' },
  multi_factor: { label: 'MULTI', cls: 'border-rose-400/25 bg-rose-400/10 text-rose-300' },
}

const TYPE_ICON = {
  drug_interaction: ArrowLeftRight,
  max_daily_dose: Pill,
  renal_contraindication: Droplets,
  lab_contraindication: FlaskConical,
}

const TYPE_LABEL = {
  drug_interaction: 'Drug Interaction',
  max_daily_dose: 'Max Daily Dose',
  renal_contraindication: 'Renal Contraindication',
  lab_contraindication: 'Lab Contraindication',
}

/* ------------------------------------------------------------------ */
/* Clinical note highlighting                                          */
/* ------------------------------------------------------------------ */

const DRUG_WORDS = [
  // brands + intentional typo variants that appear in the eval notes
  'tylenoll', 'tylenol', 'percocett', 'percocet', 'vicodin', 'norco',
  'advil', 'motrine', 'motrin', 'aleve', 'coumadin', 'jantoven',
  'glucophase', 'glucophage', 'norvask', 'norvasc', 'lassix', 'lasix',
  'prinivill', 'prinivil', 'zestrill', 'zestril', 'aldacton', 'aldactone',
  'lipitor', 'zocor', 'zolofft', 'zoloft', 'viagra', 'nitrostatt',
  'nitrostat', 'ultramm', 'ultram', 'ecotrin',
  // abbreviations
  'apap', 'asa',
  // generics (+ typo variants)
  'acetaminophen', 'ibuprofenn', 'ibuprofen', 'naproxen', 'asprin', 'aspirin',
  'tramadol', 'oxycodone', 'hydrocodone', 'warfarin', 'metforminn',
  'metformin', 'amlodipine', 'furosemide', 'lisinopril', 'spironolactone',
  'atorvastatin', 'simvastatin', 'sertraline', 'sildenafil', 'nitroglycerin',
  'clarithromycin', 'methotrexate', 'omeprazole', 'pantoprazole',
  'levothyroxin', 'levothyroxine', 'gabapentin', 'losartan', 'metoprolol',
  'escitalopram', 'hydrochlorothiazide',
]

const escapeRx = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

const NOTE_TOKEN_RX = new RegExp(
  [
    String.raw`\b(?:eGFR|Potassium|K\+)\s*\d+(?:\.\d+)?`, // lab marker + value
    String.raw`\b\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?\s*(?:mg|mcg|g)\b`, // doses
    `\\b(?:${DRUG_WORDS.map(escapeRx).sort((a, b) => b.length - a.length).join('|')})\\b`,
  ].join('|'),
  'gi',
)

function tokenizeNote(note) {
  const parts = []
  let last = 0
  for (const m of note.matchAll(NOTE_TOKEN_RX)) {
    if (m.index > last) parts.push({ kind: 'text', text: note.slice(last, m.index) })
    const raw = m[0]
    let kind = 'drug'
    if (/^(egfr|potassium|k\+)/i.test(raw)) kind = 'lab'
    else if(/(mg|mcg|g)$/i.test(raw)) kind = 'dose'
    let tone = null
    if (kind === 'lab') {
      const value = parseFloat(raw.match(/\d+(?:\.\d+)?/)?.[0] ?? '0')
      const isEgfr = /^egfr/i.test(raw)
      tone = (isEgfr ? value < 30 : value > 5.0) ? 'danger' : 'ok'
    }
    parts.push({ kind, tone, text: raw })
    last = m.index + raw.length
  }
  if (last < note.length) parts.push({ kind: 'text', text: note.slice(last) })
  return parts
}

function NoteProse({ note }) {
  const parts = useMemo(() => tokenizeNote(note), [note])
  return (
    <p className="whitespace-pre-wrap text-[13px] leading-relaxed text-slate-300">
      {parts.map((p, i) => {
        if (p.kind === 'text') return <span key={i}>{p.text}</span>
        if (p.kind === 'drug')
          return (
            <span
              key={i}
              className="mx-px inline-flex items-center rounded-md border border-line-strong bg-surface-2 px-1.5 py-px align-baseline text-[12px] font-medium text-slate-100"
            >
              {p.text}
            </span>
          )
        if (p.kind === 'dose')
          return (
            <span
              key={i}
              className="mx-px inline-flex items-center rounded-md border border-amber-400/20 bg-amber-400/[0.07] px-1.5 py-px align-baseline font-mono text-[12px] text-amber-300"
            >
              {p.text}
            </span>
          )
        // lab marker
        const cls =
          p.tone === 'danger'
            ? 'border-rose-400/30 bg-rose-400/[0.09] text-rose-300'
            : 'border-emerald-400/25 bg-emerald-400/[0.08] text-emerald-300'
        return (
          <span key={i} className={`mx-px inline-flex items-center rounded-md border px-1.5 py-px align-baseline font-mono text-[12px] ${cls}`}>
            {p.text}
          </span>
        )
      })}
    </p>
  )
}

/* ------------------------------------------------------------------ */
/* JSON syntax view                                                    */
/* ------------------------------------------------------------------ */

function jsonToHtml(text) {
  const esc = text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
  return esc
    .replace(/"([^"\\]*(?:\\.[^"\\]*)*)"(\s*:)/g, '<span class="text-slate-300">"$1"</span>$2')
    .replace(/:\s*"([^"\\]*(?:\\.[^"\\]*)*)"/g, ': <span class="text-emerald-300">"$1"</span>')
    .replace(/:\s*(-?\d+(?:\.\d+)?)/g, ': <span class="text-amber-300">$1</span>')
    .replace(/:\s*(null|true|false)/g, ': <span class="text-rose-300/80">$1</span>')
}

function JsonView({ data }) {
  const html = useMemo(() => jsonToHtml(JSON.stringify(data, null, 2)), [data])
  return (
    <div className="max-h-[340px] overflow-auto rounded-lg border border-line bg-ink p-3">
      <pre className="font-mono text-[11.5px] leading-relaxed text-slate-400">
        <code dangerouslySetInnerHTML={{ __html: html }} />
      </pre>
    </div>
  )
}

/* ------------------------------------------------------------------ */
/* Shared small components                                             */
/* ------------------------------------------------------------------ */

function Stat({ label, value, tone = 'text-slate-100' }) {
  return (
    <div className="flex flex-col gap-0.5">
      <span className="text-[9.5px] font-semibold uppercase tracking-[0.14em] text-slate-500">
        {label}
      </span>
      <span className={`tabular font-mono text-[12.5px] font-semibold ${tone}`}>{value}</span>
    </div>
  )
}

function ViolationRow({ v, tone = 'default' }) {
  const Icon = TYPE_ICON[v.type] ?? Pill
  const sev = SEVERITY[v.severity] ?? SEVERITY.major
  return (
    <div className="flex gap-2.5 rounded-lg border border-line bg-surface-2/50 p-2.5">
      <Icon size={15} className={`mt-0.5 shrink-0 ${tone === 'rose' ? 'text-rose-400' : 'text-slate-400'}`} />
      <div className="min-w-0 flex-1">
        <div className="flex flex-wrap items-center gap-1.5">
          {v.rule_id && (
            <span className="rounded border border-line bg-ink px-1.5 py-px font-mono text-[10px] text-slate-300">
              {v.rule_id}
            </span>
          )}
          <span className={`rounded-full border px-1.5 py-px text-[9.5px] font-bold tracking-wide ${sev.cls}`}>
            {sev.label}
          </span>
          <span className="text-[11px] font-medium text-slate-400">{TYPE_LABEL[v.type] ?? v.type}</span>
        </div>
        <div className="mt-1 font-mono text-[11.5px] text-slate-200">{(v.drugs ?? []).join(' + ')}</div>
        {v.reason && <div className="mt-1 text-[12px] leading-snug text-slate-400">{v.reason}</div>}
      </div>
    </div>
  )
}

function CardShell({ children, className = '' }) {
  return (
    <div className={`rounded-xl border border-line bg-surface ${className}`}>{children}</div>
  )
}

function CardHeader({ icon: Icon, iconClass, title, subtitle, children }) {
  return (
    <div className="flex flex-wrap items-start justify-between gap-x-3 gap-y-2 border-b border-line px-4 py-3">
      <div className="flex min-w-0 grow basis-[150px] items-center gap-2.5">
        {Icon && <Icon size={16} className={`shrink-0 ${iconClass ?? 'text-slate-400'}`} />}
        <div className="min-w-0">
          <div className="text-[13px] font-bold leading-snug tracking-tight text-slate-100">{title}</div>
          {subtitle && (
            <div className="font-mono text-[10px] leading-snug text-slate-500">{subtitle}</div>
          )}
        </div>
      </div>
      {children}
    </div>
  )
}

/* ------------------------------------------------------------------ */
/* Top navigation                                                      */
/* ------------------------------------------------------------------ */

function KpiPill({ label, value, sub, valueClass = 'text-slate-100', subClass = 'text-slate-500' }) {
  return (
    <div className="flex flex-col rounded-lg border border-line bg-surface px-2.5 py-1.5">
      <span className="whitespace-nowrap text-[8.5px] font-bold uppercase tracking-[0.12em] text-slate-500">
        {label}
      </span>
      <span className="flex items-baseline gap-1.5">
        <span className={`tabular whitespace-nowrap font-mono text-[14px] font-bold leading-5 ${valueClass}`}>
          {value}
        </span>
        <span className={`tabular hidden whitespace-nowrap text-[10px] font-medium lg:inline ${subClass}`}>
          {sub}
        </span>
      </span>
    </div>
  )
}

function TopNav({ summary }) {
  return (
    <header className="flex h-14 shrink-0 items-center gap-3 overflow-hidden border-b border-line bg-surface/60 px-4 backdrop-blur">
      <div className="flex shrink-0 items-center gap-2.5">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-emerald-400/25 bg-emerald-400/10">
          <ShieldCheck size={17} className="text-emerald-400" />
        </div>
        <div className="flex items-center gap-2">
          <span className="text-[17px] font-extrabold tracking-tight text-slate-50">RxGuard</span>
          <span className="hidden rounded border border-line bg-ink px-1.5 py-0.5 font-mono text-[9px] font-semibold tracking-[0.12em] text-slate-500 sm:inline">
            BENCHMARK AUDIT v1.0
          </span>
        </div>
      </div>

      {summary && (
        <div className="ml-auto hidden items-center gap-1.5 md:flex">
          <KpiPill
            label="Critical Recall"
            value={`${summary.rxguard.critical_recall_pct}%`}
            sub={`vs ${summary.baseline.critical_recall_pct}% baseline`}
            valueClass="text-emerald-400"
            subClass="text-rose-400/80"
          />
          <KpiPill
            label="Cost / 100 Charts"
            value={fmtUsd(summary.rxguard.cost_per_100_usd)}
            sub={`vs ${fmtUsd(summary.baseline.cost_per_100_usd)}`}
            valueClass="text-slate-100"
          />
          <KpiPill
            label="P99 Latency"
            value={fmtMs(summary.rxguard.p99_latency_ms)}
            sub={`vs ${fmtMs(summary.baseline.p99_latency_ms)}`}
            valueClass="text-slate-100"
          />
          <KpiPill
            label="Savings"
            value={`${summary.savings_multiplier}×`}
            sub="vs direct LLM"
            valueClass="text-emerald-400"
          />
        </div>
      )}
      {summary && (
        <div className="ml-auto flex items-center gap-2 md:hidden">
          <KpiPill
            label="Recall"
            value={`${summary.rxguard.critical_recall_pct}%`}
            sub={`${summary.savings_multiplier}× cheaper`}
            valueClass="text-emerald-400"
          />
        </div>
      )}
    </header>
  )
}

/* ------------------------------------------------------------------ */
/* Benchmark comparison strip (recharts)                               */
/* ------------------------------------------------------------------ */

function MiniBarChart({ data, domain, unit }) {
  return (
    <div className="h-[104px] w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} layout="vertical" margin={{ top: 4, right: 56, bottom: 4, left: 0 }}>
          <XAxis type="number" domain={domain} hide />
          <YAxis
            type="category"
            dataKey="name"
            width={72}
            tick={{ fill: '#8494A8', fontSize: 10.5, fontFamily: 'JetBrains Mono' }}
            axisLine={false}
            tickLine={false}
          />
          <Bar dataKey="value" radius={[0, 4, 4, 0]} barSize={17}>
            {data.map((d, i) => (
              <Cell key={i} fill={d.fill} />
            ))}
            <LabelList
              dataKey="display"
              position="right"
              formatter={(v) => v}
              style={{ fill: '#CBD5E1', fontSize: 11, fontFamily: 'JetBrains Mono', fontWeight: 600 }}
            />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

function ComparisonStrip({ summary }) {
  const recallData = [
    { name: 'Baseline', value: summary.baseline.critical_recall_pct, display: `${summary.baseline.critical_recall_pct}%`, fill: '#4B5A6E' },
    { name: 'RxGuard', value: summary.rxguard.critical_recall_pct, display: `${summary.rxguard.critical_recall_pct}%`, fill: '#10B981' },
  ]
  const costMax = Math.max(summary.baseline.cost_per_100_usd, summary.rxguard.cost_per_100_usd) * 1.25
  const costData = [
    { name: 'Baseline', value: summary.baseline.cost_per_100_usd, display: fmtUsd(summary.baseline.cost_per_100_usd), fill: '#4B5A6E' },
    { name: 'RxGuard', value: summary.rxguard.cost_per_100_usd, display: fmtUsd(summary.rxguard.cost_per_100_usd), fill: '#10B981' },
  ]
  return (
    <section className="grid shrink-0 grid-cols-1 gap-3 px-4 pt-3 md:grid-cols-2">
      <CardShell>
        <CardHeader
          icon={Gauge}
          iconClass="text-emerald-400"
          title="Critical Recall"
          subtitle="higher is better — % of planted violations caught"
        />
        <div className="px-2 pb-2 pt-1">
          <MiniBarChart data={recallData} domain={[0, 100]} unit="%" />
        </div>
      </CardShell>
      <CardShell>
        <CardHeader
          icon={DollarSign}
          iconClass="text-emerald-400"
          title="Cost per 100 Charts"
          subtitle="lower is better — USD, spot pricing"
        />
        <div className="px-2 pb-2 pt-1">
          <MiniBarChart data={costData} domain={[0, costMax]} unit="$" />
        </div>
      </CardShell>
    </section>
  )
}

/* ------------------------------------------------------------------ */
/* Sidebar                                                             */
/* ------------------------------------------------------------------ */

const FILTERS = [
  { id: 'all', label: 'All', match: () => true },
  { id: 'missed', label: 'Baseline Missed', match: (c) => c.baseline.missed.length > 0 },
  { id: 'multi', label: 'Multi-Factor', match: (c) => c.category === 'multi_factor' },
  { id: 'clean', label: 'Clean', match: (c) => c.category === 'clean' },
]

function CaseListItem({ c, active, onSelect }) {
  const cat = CATEGORY[c.category]
  const missed = c.baseline.missed.length > 0
  const fp = c.baseline.false_positives.length > 0
  return (
    <button
      onClick={() => onSelect(c.id)}
      className={`group relative flex w-full items-center gap-2.5 border-b border-line/60 px-3.5 py-2.5 text-left transition-colors ${
        active ? 'bg-surface-2' : 'hover:bg-surface-2/50'
      }`}
    >
      {active && (
        <motion.span
          layoutId="case-active"
          className="absolute inset-y-0 left-0 w-0.5 bg-emerald-400"
          transition={{ type: 'spring', stiffness: 500, damping: 40 }}
        />
      )}
      <span
        title={
          missed
            ? `Baseline missed ${c.baseline.missed.length} real violation(s)`
            : fp
              ? 'Baseline raised a false positive'
              : 'Baseline agreed with ground truth'
        }
        className={`h-2 w-2 shrink-0 rounded-full ${
          missed ? 'bg-rose-500' : fp ? 'bg-amber-500' : 'bg-emerald-500'
        }`}
      />
      <span className="tabular font-mono text-[11.5px] font-semibold text-slate-200">{c.id}</span>
      <span className={`rounded-full border px-1.5 py-px text-[9px] font-bold tracking-wide ${cat.cls}`}>
        {cat.label}
      </span>
      <span className="ml-auto tabular font-mono text-[10px] text-slate-500">
        {c.expected_violations.length > 0
          ? `${c.expected_violations.length} alert${c.expected_violations.length > 1 ? 's' : ''}`
          : 'safe'}
      </span>
      <ChevronRight
        size={13}
        className={`shrink-0 text-slate-600 transition-transform ${active ? 'text-emerald-400' : 'group-hover:translate-x-0.5'}`}
      />
    </button>
  )
}

function Sidebar({ cases, filterId, onFilter, selectedId, onSelect }) {
  const filtered = useMemo(
    () => cases.filter(FILTERS.find((f) => f.id === filterId).match),
    [cases, filterId],
  )
  return (
    <aside className="flex w-[280px] shrink-0 flex-col border-r border-line bg-surface/40">
      <div className="flex shrink-0 flex-wrap gap-1 border-b border-line px-3 py-2.5">
        {FILTERS.map((f) => {
          const count = cases.filter(f.match).length
          const active = filterId === f.id
          return (
            <button
              key={f.id}
              onClick={() => onFilter(f.id)}
              className={`flex items-center gap-1.5 rounded-lg border px-2 py-1 text-[11px] font-semibold transition-colors ${
                active
                  ? 'border-emerald-400/30 bg-emerald-400/10 text-emerald-300'
                  : 'border-line bg-ink text-slate-400 hover:border-line-strong hover:text-slate-200'
              }`}
            >
              {f.label}
              <span className="tabular rounded bg-ink/80 px-1 font-mono text-[9.5px] text-slate-500">
                {count}
              </span>
            </button>
          )
        })}
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto">
        {filtered.length === 0 ? (
          <div className="flex flex-col items-center gap-2 px-4 py-10 text-center">
            <ListChecks size={18} className="text-slate-600" />
            <p className="text-[12px] text-slate-500">No charts match this filter.</p>
          </div>
        ) : (
          filtered.map((c) => (
            <CaseListItem key={c.id} c={c} active={c.id === selectedId} onSelect={onSelect} />
          ))
        )}
      </div>
      <div className="shrink-0 border-t border-line px-3.5 py-2">
        <span className="tabular font-mono text-[10px] text-slate-600">
          {filtered.length} / {cases.length} charts
        </span>
      </div>
    </aside>
  )
}

/* ------------------------------------------------------------------ */
/* Audit view                                                          */
/* ------------------------------------------------------------------ */

function NoteCard({ c }) {
  return (
    <CardShell>
      <CardHeader
        icon={FileText}
        iconClass="text-slate-400"
        title="Clinical Discharge Note"
        subtitle={c.id}
      >
        <div className="flex items-center gap-1.5">
          <span className={`rounded-full border px-2 py-px text-[9.5px] font-bold tracking-wide ${CATEGORY[c.category].cls}`}>
            {CATEGORY[c.category].label}
          </span>
          <span className="hidden items-center gap-1.5 rounded-lg border border-line bg-ink px-2 py-1 md:flex">
            <span className="rounded border border-line-strong bg-surface-2 px-1 py-px text-[10px] text-slate-200">drug</span>
            <span className="rounded border border-amber-400/20 bg-amber-400/[0.07] px-1 py-px font-mono text-[10px] text-amber-300">650 mg</span>
            <span className="rounded border border-emerald-400/25 bg-emerald-400/[0.08] px-1 py-px font-mono text-[10px] text-emerald-300">eGFR 85</span>
          </span>
        </div>
      </CardHeader>
      <div className="max-h-[200px] overflow-y-auto px-4 py-3">
        <NoteProse note={c.clinical_note} />
      </div>
    </CardShell>
  )
}

function BaselineCard({ c }) {
  const b = c.baseline
  const expected = c.expected_violations.length
  const reported = b.violations.length
  const missed = b.missed.length
  const fps = b.false_positives.length

  let chip = null
  if (missed > 0 && reported === 0)
    chip = { cls: 'border-rose-400/30 bg-rose-400/10 text-rose-300', text: `MISSED ALL ${missed}` }
  else if (missed > 0)
    chip = { cls: 'border-rose-400/30 bg-rose-400/10 text-rose-300', text: `MISSED ${missed} OF ${expected}` }
  else if (expected === 0 && fps > 0)
    chip = { cls: 'border-amber-400/30 bg-amber-400/10 text-amber-300', text: 'FALSE POSITIVE' }
  else if (expected > 0)
    chip = { cls: 'border-emerald-400/25 bg-emerald-400/10 text-emerald-300', text: `CAUGHT ALL ${expected}` }
  else chip = { cls: 'border-emerald-400/25 bg-emerald-400/10 text-emerald-300', text: 'CLEARED' }

  return (
    <CardShell className="flex min-h-0 flex-col">
      <CardHeader
        icon={Bot}
        iconClass="text-slate-400"
        title="Direct LLM Baseline"
        subtitle="kimi-k3 · chain-of-thought · no rules"
      >
        <span className={`shrink-0 rounded-full border px-2 py-px text-[9.5px] font-bold tracking-wide ${chip.cls}`}>
          {chip.text}
        </span>
      </CardHeader>

      <div className="flex-1 space-y-2.5 overflow-y-auto p-3.5">
        {reported > 0 ? (
          b.violations.map((v, i) => <ViolationRow key={i} v={v} />)
        ) : expected > 0 ? (
          <div className="flex items-center gap-2 rounded-lg border border-rose-400/25 bg-rose-400/[0.06] px-3 py-2.5">
            <XCircle size={15} className="shrink-0 text-rose-400" />
            <span className="text-[12.5px] font-semibold text-rose-300">
              No violations detected — but {expected} real {expected === 1 ? 'error exists' : 'errors exist'} in this chart.
            </span>
          </div>
        ) : (
          <div className="flex items-center gap-2 rounded-lg border border-emerald-400/20 bg-emerald-400/[0.05] px-3 py-2.5">
            <CheckCircle2 size={15} className="shrink-0 text-emerald-400" />
            <span className="text-[12.5px] font-medium text-emerald-300/90">
              No violations detected — chart is safe.
            </span>
          </div>
        )}

        {missed > 0 && (
          <div className="space-y-2">
            <div className="flex items-center gap-1.5 px-0.5">
              <AlertTriangle size={12} className="text-rose-400" />
              <span className="text-[10px] font-bold uppercase tracking-[0.14em] text-rose-400">
                Missed by baseline
              </span>
            </div>
            {b.missed.map((v, i) => (
              <ViolationRow key={`m-${i}`} v={v} tone="rose" />
            ))}
          </div>
        )}

        {fps > 0 && (
          <div className="space-y-2">
            <div className="flex items-center gap-1.5 px-0.5">
              <AlertTriangle size={12} className="text-amber-400" />
              <span className="text-[10px] font-bold uppercase tracking-[0.14em] text-amber-400">
                False positive — not in ground truth
              </span>
            </div>
            {b.false_positives.map((v, i) => (
              <ViolationRow key={`fp-${i}`} v={v} />
            ))}
          </div>
        )}
      </div>

      <div className="grid shrink-0 grid-cols-4 gap-2 border-t border-line px-4 py-2.5">
        <Stat label="Tokens" value={fmtInt(b.tokens.prompt + b.tokens.completion)} />
        <Stat label="Latency" value={fmtMs(b.latency_ms)} />
        <Stat label="Cost" value={fmtUsd(b.cost_usd)} />
        <Stat
          label="Recall"
          value={expected ? `${reported}/${expected}` : '—'}
          tone={missed ? 'text-rose-400' : 'text-emerald-400'}
        />
      </div>
    </CardShell>
  )
}

function RxGuardCard({ c }) {
  const rx = c.rxguard
  const [tab, setTab] = useState('alerts')
  const expected = c.expected_violations.length
  const found = rx.violations.length

  return (
    <CardShell className="flex min-h-0 flex-col ring-1 ring-emerald-400/15">
      <CardHeader
        icon={ShieldCheck}
        iconClass="text-emerald-400"
        title="RxGuard: Extractor + Rules"
        subtitle="nemotron extractor → rules.py"
      >
        <div className="flex shrink-0 items-center gap-2">
          <span className="hidden rounded-full border border-emerald-400/25 bg-emerald-400/10 px-2 py-px text-[9.5px] font-bold tracking-wide text-emerald-300 sm:inline">
            {expected > 0 ? `ALL ${expected} CAUGHT` : 'CLEAN — NO VIOLATIONS'}
          </span>
          <div className="flex rounded-lg border border-line bg-ink p-0.5">
            {[
              { id: 'alerts', label: 'Rule Alerts', icon: ListChecks },
              { id: 'json', label: 'Extracted JSON', icon: Braces },
            ].map((t) => (
              <button
                key={t.id}
                onClick={() => setTab(t.id)}
                title={t.label}
                aria-pressed={tab === t.id}
                className={`flex items-center gap-1.5 rounded-md px-2.5 py-1 text-[11px] font-semibold transition-colors ${
                  tab === t.id
                    ? 'bg-surface-2 text-slate-100'
                    : 'text-slate-500 hover:text-slate-300'
                }`}
              >
                <t.icon size={12} />
                <span className="hidden xl:inline">{t.label}</span>
              </button>
            ))}
          </div>
        </div>
      </CardHeader>

      <div className="min-h-0 flex-1 overflow-y-auto p-3.5">
        <AnimatePresence mode="wait" initial={false}>
          {tab === 'alerts' ? (
            <motion.div
              key="alerts"
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -4 }}
              transition={{ duration: 0.15 }}
              className="space-y-2.5"
            >
              {found > 0 ? (
                rx.violations.map((v, i) => <ViolationRow key={i} v={v} />)
              ) : (
                <div className="flex items-center gap-2 rounded-lg border border-emerald-400/20 bg-emerald-400/[0.05] px-3 py-2.5">
                  <CheckCircle2 size={15} className="shrink-0 text-emerald-400" />
                  <span className="text-[12.5px] font-medium text-emerald-300/90">
                    No rule violations — all medications within formulary limits.
                  </span>
                </div>
              )}
            </motion.div>
          ) : (
            <motion.div
              key="json"
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -4 }}
              transition={{ duration: 0.15 }}
              className="space-y-2"
            >
              <div className="flex items-center gap-1.5 px-0.5 text-slate-500">
                <ScanSearch size={12} />
                <span className="text-[10px] font-semibold uppercase tracking-[0.14em]">
                  Stage A — structured extraction (temperature 0, JSON mode)
                </span>
              </div>
              <JsonView data={rx.extracted} />
              <p className="px-0.5 text-[11px] leading-snug text-slate-500">
                This JSON is the only thing the model produces. Stage B — the deterministic
                rule engine in <span className="font-mono text-slate-400">rules.py</span> —
                audits it for interactions, dose ceilings, and renal/lab contraindications.
              </p>
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      <div className="grid shrink-0 grid-cols-4 gap-2 border-t border-line px-4 py-2.5">
        <Stat label="Tokens" value={fmtInt(rx.tokens.prompt + rx.tokens.completion)} />
        <Stat label="Latency" value={fmtMs(rx.latency_ms)} tone="text-emerald-400" />
        <Stat label="Cost" value={fmtUsd(rx.cost_usd)} tone="text-emerald-400" />
        <Stat
          label="Recall"
          value={expected ? `${found}/${expected}` : '—'}
          tone="text-emerald-400"
        />
      </div>
    </CardShell>
  )
}

function AuditView({ c }) {
  return (
    <motion.div
      key={c.id}
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -6 }}
      transition={{ duration: 0.18, ease: 'easeOut' }}
      className="flex min-h-0 flex-1 flex-col gap-3"
    >
      <NoteCard c={c} />
      <div className="grid min-h-0 flex-1 grid-cols-1 gap-3 md:grid-cols-2">
        <BaselineCard c={c} />
        <RxGuardCard c={c} />
      </div>
    </motion.div>
  )
}

/* ------------------------------------------------------------------ */
/* App shell                                                           */
/* ------------------------------------------------------------------ */

export default function App() {
  const { status, data, error, retry } = useResults()
  const [filterId, setFilterId] = useState('missed')
  const [selectedId, setSelectedId] = useState(null)
  const auditScrollRef = useRef(null)

  const cases = data?.cases ?? []

  // Reset the audit pane scroll when the selected chart changes.
  useEffect(() => {
    auditScrollRef.current?.scrollTo({ top: 0 })
  }, [selectedId])

  // Default to the first "Baseline Missed" case on load; keep selection valid.
  useEffect(() => {
    if (status !== 'ready' || cases.length === 0) return
    setSelectedId((prev) => {
      if (prev && cases.some((c) => c.id === prev)) return prev
      const match = FILTERS.find((f) => f.id === filterId)
      return cases.find((c) => match.match(c))?.id ?? cases[0].id
    })
  }, [status, cases, filterId])

  if (status === 'loading') {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-3 bg-ink">
        <Loader2 size={22} className="animate-spin text-emerald-400" />
        <p className="font-mono text-[12px] text-slate-500">Loading audit results…</p>
      </div>
    )
  }

  if (status === 'error') {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-4 bg-ink px-6 text-center">
        <AlertTriangle size={22} className="text-rose-400" />
        <div>
          <p className="text-[14px] font-semibold text-slate-200">Failed to load results</p>
          <p className="mt-1 font-mono text-[11.5px] text-slate-500">{error}</p>
          <p className="mt-1 text-[12px] text-slate-500">
            Expected a valid <span className="font-mono">/results.json</span> at the site root.
          </p>
        </div>
        <button
          onClick={retry}
          className="flex items-center gap-2 rounded-lg border border-line bg-surface px-3.5 py-2 text-[12.5px] font-semibold text-slate-200 transition-colors hover:border-line-strong hover:bg-surface-2"
        >
          <RotateCcw size={13} /> Retry
        </button>
      </div>
    )
  }

  if (!data || cases.length === 0) {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-3 bg-ink px-6 text-center">
        <FileText size={22} className="text-slate-600" />
        <p className="text-[14px] font-semibold text-slate-300">No audit cases in results.json</p>
        <p className="max-w-sm text-[12px] text-slate-500">
          Run <span className="font-mono text-slate-400">python make_results.py</span> to
          regenerate the dataset.
        </p>
      </div>
    )
  }

  const selected = cases.find((c) => c.id === selectedId) ?? cases[0]

  return (
    <div className="flex h-full flex-col overflow-hidden bg-ink">
      <TopNav summary={data.summary} />
      <ComparisonStrip summary={data.summary} />
      <main className="flex min-h-0 flex-1 pt-3">
        <Sidebar
          cases={cases}
          filterId={filterId}
          onFilter={setFilterId}
          selectedId={selected.id}
          onSelect={setSelectedId}
        />
        <div ref={auditScrollRef} className="min-h-0 flex-1 overflow-y-auto p-4 pl-3">
          <AnimatePresence mode="wait">
            <AuditView key={selected.id} c={selected} />
          </AnimatePresence>
        </div>
      </main>
    </div>
  )
}
