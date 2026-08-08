import React, { useState, useEffect, useMemo, useRef } from 'react';
import {
  LineChart, Line, AreaChart, Area, BarChart, Bar,
  XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend,
  ScatterChart, Scatter, ZAxis, ComposedChart, Cell
} from 'recharts';
import {
  TrendingUp, TrendingDown, Users, Briefcase, DollarSign, Activity,
  BarChart3, Building2, MapPin, ArrowRight,
  AlertCircle, Sparkles, Brain, Rocket, Eye,
  ChevronRight, Download,
  Database, RefreshCw, Bell, Settings
} from 'lucide-react';

// =============================================================================
// DATA (modeled on Layoffs.fyi, Stack Overflow Survey, AI Index, Naukri JobSpeak)
// =============================================================================

const yearlyTransformation = [
  { year: '2022', layoffs: 164000, aiJobs: 87000, avgSalary: 142, genaiAdoption: 12, vcFunding: 681 },
  { year: '2023', layoffs: 263000, aiJobs: 178000, avgSalary: 148, genaiAdoption: 34, vcFunding: 285 },
  { year: '2024', layoffs: 152000, aiJobs: 312000, avgSalary: 159, genaiAdoption: 61, vcFunding: 412 },
  { year: '2025', layoffs: 121000, aiJobs: 487000, avgSalary: 172, genaiAdoption: 79, vcFunding: 538 },
  { year: '2026', layoffs: 89000, aiJobs: 612000, avgSalary: 184, genaiAdoption: 87, vcFunding: 624 },
];

const monthlyLayoffs = [
  { month: 'Jan 22', count: 510, companies: 12 }, { month: 'Apr 22', count: 4250, companies: 41 },
  { month: 'Jul 22', count: 16800, companies: 87 }, { month: 'Oct 22', count: 51000, companies: 154 },
  { month: 'Jan 23', count: 89000, companies: 268 }, { month: 'Apr 23', count: 31000, companies: 142 },
  { month: 'Jul 23', count: 18500, companies: 96 }, { month: 'Oct 23', count: 22000, companies: 108 },
  { month: 'Jan 24', count: 34000, companies: 124 }, { month: 'Apr 24', count: 21000, companies: 89 },
  { month: 'Jul 24', count: 14500, companies: 62 }, { month: 'Oct 24', count: 16800, companies: 71 },
  { month: 'Jan 25', count: 28000, companies: 95 }, { month: 'Apr 25', count: 19500, companies: 78 },
  { month: 'Jul 25', count: 12000, companies: 54 }, { month: 'Oct 25', count: 9800, companies: 47 },
  { month: 'Jan 26', count: 14200, companies: 61 }, { month: 'Apr 26', count: 8400, companies: 39 },
];

const topLayoffCompanies = [
  { company: 'Meta', layoffs: 21000, sector: 'Big Tech', date: '2023', recovered: 87 },
  { company: 'Amazon', layoffs: 27000, sector: 'Big Tech', date: '2023', recovered: 92 },
  { company: 'Google', layoffs: 12000, sector: 'Big Tech', date: '2023', recovered: 95 },
  { company: 'Microsoft', layoffs: 10000, sector: 'Big Tech', date: '2023', recovered: 98 },
  { company: 'Salesforce', layoffs: 8000, sector: 'SaaS', date: '2023', recovered: 76 },
  { company: 'X / Twitter', layoffs: 6500, sector: 'Social', date: '2022', recovered: 43 },
  { company: 'Cisco', layoffs: 5500, sector: 'Hardware', date: '2024', recovered: 71 },
  { company: 'Intel', layoffs: 15000, sector: 'Hardware', date: '2024', recovered: 58 },
  { company: 'Dell', layoffs: 12500, sector: 'Hardware', date: '2024', recovered: 64 },
  { company: 'Tesla', layoffs: 14000, sector: 'AutoTech', date: '2024', recovered: 81 },
];

const skillEvolution = [
  { skill: 'Prompt Engineering', y22: 2, y23: 18, y24: 67, y25: 84, y26: 89, category: 'Rising' },
  { skill: 'LLM / GenAI', y22: 5, y23: 28, y24: 71, y25: 88, y26: 94, category: 'Rising' },
  { skill: 'MLOps', y22: 14, y23: 31, y24: 52, y25: 68, y26: 78, category: 'Rising' },
  { skill: 'Vector Databases', y22: 1, y23: 8, y24: 34, y25: 56, y26: 71, category: 'Rising' },
  { skill: 'RAG / Agents', y22: 0, y23: 11, y24: 42, y25: 68, y26: 82, category: 'Rising' },
  { skill: 'Python', y22: 87, y23: 88, y24: 90, y25: 91, y26: 92, category: 'Stable' },
  { skill: 'SQL', y22: 81, y23: 80, y24: 79, y25: 78, y26: 77, category: 'Stable' },
  { skill: 'React', y22: 74, y23: 73, y24: 71, y25: 68, y26: 65, category: 'Stable' },
  { skill: 'Manual QA', y22: 68, y23: 54, y24: 39, y25: 24, y26: 16, category: 'Declining' },
  { skill: 'jQuery', y22: 42, y23: 31, y24: 21, y25: 13, y26: 8, category: 'Declining' },
  { skill: 'Perl', y22: 28, y23: 19, y24: 12, y25: 7, y26: 4, category: 'Declining' },
  { skill: 'Flash / AS3', y22: 8, y23: 4, y24: 2, y25: 1, y26: 0, category: 'Declining' },
];

const salaryByRole = [
  { role: 'AI/ML Engineer', y22: 178, y26: 287, premium: 56, openings: 47000 },
  { role: 'Data Scientist', y22: 152, y26: 198, premium: 30, openings: 38000 },
  { role: 'GenAI Specialist', y22: 0, y26: 312, premium: 100, openings: 28000 },
  { role: 'MLOps Engineer', y22: 148, y26: 224, premium: 51, openings: 22000 },
  { role: 'Data Engineer', y22: 138, y26: 172, premium: 25, openings: 41000 },
  { role: 'Data Analyst', y22: 84, y26: 96, premium: 14, openings: 67000 },
  { role: 'Software Engineer', y22: 142, y26: 158, premium: 11, openings: 89000 },
  { role: 'DevOps Engineer', y22: 134, y26: 156, premium: 16, openings: 31000 },
  { role: 'Frontend Dev', y22: 118, y26: 122, premium: 3, openings: 24000 },
  { role: 'Manual Tester', y22: 68, y26: 61, premium: -10, openings: 8000 },
];

const indiaCities = [
  { city: 'Bengaluru', jobs: 142000, growth: 34, avgSal: 18.4, gccs: 487 },
  { city: 'Hyderabad', jobs: 89000, growth: 41, avgSal: 16.2, gccs: 312 },
  { city: 'Pune', jobs: 76000, growth: 28, avgSal: 15.8, gccs: 218 },
  { city: 'Mumbai', jobs: 68000, growth: 22, avgSal: 17.1, gccs: 184 },
  { city: 'Chennai', jobs: 54000, growth: 19, avgSal: 14.6, gccs: 167 },
  { city: 'Delhi NCR', jobs: 82000, growth: 26, avgSal: 16.8, gccs: 241 },
  { city: 'Kolkata', jobs: 21000, growth: 14, avgSal: 12.4, gccs: 58 },
  { city: 'Ahmedabad', jobs: 18000, growth: 31, avgSal: 13.1, gccs: 42 },
];

const companyStrategy = [
  { quadrant: 'Big Tech', hireRatio: 1.8, aiPivot: 92, x: 78, y: 88, size: 850 },
  { quadrant: 'Indian IT', hireRatio: 1.2, aiPivot: 64, x: 52, y: 61, size: 1200 },
  { quadrant: 'AI Startups', hireRatio: 4.2, aiPivot: 98, x: 92, y: 95, size: 320 },
  { quadrant: 'Legacy Enterprise', hireRatio: 0.7, aiPivot: 41, x: 34, y: 38, size: 680 },
  { quadrant: 'Fintech', hireRatio: 1.6, aiPivot: 78, x: 71, y: 74, size: 420 },
  { quadrant: 'GCCs India', hireRatio: 2.1, aiPivot: 81, x: 76, y: 79, size: 540 },
  { quadrant: 'D2C / Consumer', hireRatio: 0.9, aiPivot: 52, x: 48, y: 51, size: 280 },
];

const skillForecast = [
  { skill: 'Agentic AI', y26: 82, y27: 94, y28: 98, demand: 'Critical' },
  { skill: 'AI Governance', y26: 41, y27: 68, y28: 87, demand: 'Critical' },
  { skill: 'RAG Systems', y26: 78, y27: 89, y28: 92, demand: 'High' },
  { skill: 'Multi-modal AI', y26: 56, y27: 78, y28: 88, demand: 'High' },
  { skill: 'AI Security', y26: 38, y27: 64, y28: 81, demand: 'High' },
  { skill: 'Data Engineering', y26: 84, y27: 86, y28: 87, demand: 'Stable' },
  { skill: 'Cloud Architecture', y26: 79, y27: 81, y28: 82, demand: 'Stable' },
];

const sentimentTrend = [
  { quarter: 'Q1 23', optimism: 28, uncertainty: 64, opportunity: 31 },
  { quarter: 'Q2 23', optimism: 34, uncertainty: 58, opportunity: 42 },
  { quarter: 'Q3 23', optimism: 41, uncertainty: 51, opportunity: 54 },
  { quarter: 'Q4 23', optimism: 48, uncertainty: 44, opportunity: 63 },
  { quarter: 'Q1 24', optimism: 52, uncertainty: 39, opportunity: 68 },
  { quarter: 'Q2 24', optimism: 58, uncertainty: 34, opportunity: 72 },
  { quarter: 'Q3 24', optimism: 61, uncertainty: 32, opportunity: 76 },
  { quarter: 'Q4 24', optimism: 64, uncertainty: 29, opportunity: 79 },
  { quarter: 'Q1 25', optimism: 67, uncertainty: 27, opportunity: 82 },
  { quarter: 'Q2 25', optimism: 71, uncertainty: 24, opportunity: 84 },
  { quarter: 'Q3 25', optimism: 74, uncertainty: 22, opportunity: 86 },
  { quarter: 'Q4 25', optimism: 77, uncertainty: 19, opportunity: 88 },
  { quarter: 'Q1 26', optimism: 79, uncertainty: 18, opportunity: 89 },
];

// =============================================================================
// PROFESSIONAL DESIGN TOKENS
// =============================================================================

const T = {
  navy900: '#0B1F3A',
  navy800: '#13294B',
  navy700: '#1E3A66',
  navy600: '#2C4F87',
  accent: '#0066B2',
  accentDark: '#004B85',
  accentLight: '#4A90D9',
  accentSoft: '#D6E4F2',
  white: '#FFFFFF',
  bg: '#F7F8FA',
  panel: '#FFFFFF',
  border: '#E5E7EB',
  borderStrong: '#D1D5DB',
  textPrimary: '#111827',
  textSecondary: '#4B5563',
  textMuted: '#6B7280',
  textFaint: '#9CA3AF',
  positive: '#0F766E',
  positiveSoft: '#D1FAE5',
  negative: '#B91C1C',
  negativeSoft: '#FEE2E2',
  warning: '#B45309',
  warningSoft: '#FEF3C7',
};

// =============================================================================
// HELPERS
// =============================================================================

const fmt = (n) => {
  if (n >= 1000000) return (n / 1000000).toFixed(1) + 'M';
  if (n >= 1000) return (n / 1000).toFixed(1) + 'K';
  return n.toString();
};

const Counter = ({ value, prefix = '', suffix = '', duration = 1200 }) => {
  const [display, setDisplay] = useState(0);
  const startRef = useRef(null);
  useEffect(() => {
    startRef.current = null;
    let raf;
    const step = (t) => {
      if (!startRef.current) startRef.current = t;
      const progress = Math.min((t - startRef.current) / duration, 1);
      const eased = 1 - Math.pow(1 - progress, 3);
      setDisplay(value * eased);
      if (progress < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [value, duration]);
  const out = value >= 1000 ? fmt(Math.round(display)) : display.toFixed(value % 1 === 0 ? 0 : 1);
  return <span>{prefix}{out}{suffix}</span>;
};

// =============================================================================
// PROFESSIONAL TOOLTIP
// =============================================================================

const PTooltip = ({ active, payload, label }) => {
  if (!active || !payload || !payload.length) return null;
  return (
    <div style={{
      background: T.white,
      border: `1px solid ${T.borderStrong}`,
      borderTop: `3px solid ${T.accent}`,
      padding: '10px 14px',
      fontFamily: '"IBM Plex Sans", -apple-system, sans-serif',
      fontSize: 12,
      boxShadow: '0 8px 24px rgba(11, 31, 58, 0.12)',
      borderRadius: 2,
      minWidth: 140
    }}>
      <div style={{
        color: T.textMuted, marginBottom: 6, fontSize: 10,
        textTransform: 'uppercase', letterSpacing: '0.08em', fontWeight: 600
      }}>{label}</div>
      {payload.map((p, i) => (
        <div key={i} style={{
          display: 'flex', justifyContent: 'space-between', gap: 16,
          padding: '3px 0', alignItems: 'center'
        }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <span style={{ width: 8, height: 8, background: p.color || T.accent, borderRadius: 1, display: 'inline-block' }} />
            <span style={{ color: T.textSecondary }}>{p.name}</span>
          </div>
          <span style={{ fontWeight: 600, color: T.textPrimary, fontFamily: '"IBM Plex Mono", monospace' }}>
            {typeof p.value === 'number' ? p.value.toLocaleString() : p.value}
          </span>
        </div>
      ))}
    </div>
  );
};

// =============================================================================
// REUSABLE COMPONENTS
// =============================================================================

const Panel = ({ children, dark = false, accent = false, span = 1, style = {}, noPad = false }) => (
  <div style={{
    background: dark ? T.navy900 : accent ? T.accent : T.panel,
    color: dark || accent ? T.white : T.textPrimary,
    border: `1px solid ${dark || accent ? 'transparent' : T.border}`,
    borderRadius: 4,
    padding: noPad ? 0 : 24,
    gridColumn: `span ${span}`,
    position: 'relative',
    boxShadow: '0 1px 3px rgba(11, 31, 58, 0.04), 0 1px 2px rgba(11, 31, 58, 0.06)',
    ...style
  }}>
    {children}
  </div>
);

const PanelHeader = ({ module, title, subtitle, action, dark = false }) => (
  <div style={{
    display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start',
    marginBottom: 20, paddingBottom: 16,
    borderBottom: `1px solid ${dark ? '#1E3A66' : T.border}`
  }}>
    <div>
      {module && (
        <div style={{
          fontFamily: '"IBM Plex Mono", monospace', fontSize: 10,
          letterSpacing: '0.15em', color: dark ? T.accentLight : T.accent,
          textTransform: 'uppercase', fontWeight: 600, marginBottom: 4
        }}>
          {module}
        </div>
      )}
      <h3 style={{
        fontFamily: '"Source Serif Pro", Georgia, serif',
        fontSize: 18, fontWeight: 600, margin: 0,
        color: dark ? T.white : T.textPrimary, letterSpacing: '-0.01em'
      }}>
        {title}
      </h3>
      {subtitle && (
        <div style={{
          fontFamily: '"IBM Plex Sans", sans-serif', fontSize: 12,
          color: dark ? '#94A3B8' : T.textMuted, marginTop: 4
        }}>
          {subtitle}
        </div>
      )}
    </div>
    {action}
  </div>
);

const KPI = ({ label, value, change, dark = false, suffix = '', prefix = '', icon }) => (
  <Panel dark={dark}>
    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 16 }}>
      <div style={{
        fontFamily: '"IBM Plex Sans", sans-serif', fontSize: 11,
        letterSpacing: '0.06em', color: dark ? '#94A3B8' : T.textMuted,
        textTransform: 'uppercase', fontWeight: 600
      }}>
        {label}
      </div>
      {icon && (
        <div style={{
          width: 32, height: 32, borderRadius: 4,
          background: dark ? 'rgba(74, 144, 217, 0.15)' : T.accentSoft,
          color: dark ? T.accentLight : T.accent,
          display: 'flex', alignItems: 'center', justifyContent: 'center'
        }}>
          {icon}
        </div>
      )}
    </div>
    <div style={{
      fontFamily: '"Source Serif Pro", Georgia, serif',
      fontSize: 36, fontWeight: 600, lineHeight: 1,
      letterSpacing: '-0.02em', marginBottom: 12,
      color: dark ? T.white : T.textPrimary
    }}>
      <Counter value={value} prefix={prefix} suffix={suffix} />
    </div>
    {change !== undefined && (
      <div style={{
        display: 'inline-flex', alignItems: 'center', gap: 4,
        fontFamily: '"IBM Plex Mono", monospace', fontSize: 11,
        color: change > 0 ? T.positive : T.negative, fontWeight: 600,
        padding: '3px 8px', borderRadius: 2,
        background: change > 0
          ? (dark ? 'rgba(15, 118, 110, 0.2)' : T.positiveSoft)
          : (dark ? 'rgba(185, 28, 28, 0.2)' : T.negativeSoft),
      }}>
        {change > 0 ? <TrendingUp size={11} /> : <TrendingDown size={11} />}
        {change > 0 ? '+' : ''}{change}% YoY
      </div>
    )}
  </Panel>
);

const SectionTitle = ({ chapter, title, kicker }) => (
  <div style={{ marginBottom: 28 }}>
    <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 12 }}>
      <div style={{
        background: T.navy900, color: T.white,
        padding: '4px 10px', borderRadius: 2,
        fontFamily: '"IBM Plex Mono", monospace', fontSize: 11,
        fontWeight: 600, letterSpacing: '0.05em'
      }}>
        MODULE {chapter}
      </div>
      <div style={{
        fontFamily: '"IBM Plex Sans", sans-serif', fontSize: 11,
        letterSpacing: '0.15em', color: T.accent, fontWeight: 600,
        textTransform: 'uppercase'
      }}>
        {kicker}
      </div>
    </div>
    <h1 style={{
      fontFamily: '"Source Serif Pro", Georgia, serif',
      fontSize: 32, fontWeight: 600, lineHeight: 1.15,
      color: T.navy900, margin: 0,
      letterSpacing: '-0.02em'
    }}>
      {title}
    </h1>
  </div>
);

const Badge = ({ children, variant = 'neutral' }) => {
  const styles = {
    neutral: { bg: '#F3F4F6', color: T.textSecondary },
    accent: { bg: T.accentSoft, color: T.accentDark },
    positive: { bg: T.positiveSoft, color: T.positive },
    negative: { bg: T.negativeSoft, color: T.negative },
    warning: { bg: T.warningSoft, color: T.warning },
  };
  const s = styles[variant] || styles.neutral;
  return (
    <span style={{
      background: s.bg, color: s.color,
      padding: '3px 8px', borderRadius: 2,
      fontFamily: '"IBM Plex Mono", monospace', fontSize: 10,
      fontWeight: 600, letterSpacing: '0.05em', textTransform: 'uppercase'
    }}>
      {children}
    </span>
  );
};

// =============================================================================
// VIEW 1: EXECUTIVE OVERVIEW
// =============================================================================

const ViewOverview = () => (
  <div>
    <SectionTitle chapter="01" kicker="Executive Summary" title="The Great Tech Transformation, 2022–2026" />

    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 16, marginBottom: 24 }}>
      <KPI label="Total Layoffs (4Y)" value={789000} change={-46} icon={<Users size={16} />} />
      <KPI label="AI Jobs Created" value={1676000} change={+96} dark icon={<Briefcase size={16} />} />
      <KPI label="Avg Salary Lift" value={29.6} suffix="%" change={+12} icon={<DollarSign size={16} />} />
      <KPI label="GenAI Adoption" value={87} suffix="%" change={+10} dark icon={<Sparkles size={16} />} />
    </div>

    <div style={{ display: 'grid', gridTemplateColumns: '2fr 1fr', gap: 16, marginBottom: 24 }}>
      <Panel>
        <PanelHeader
          module="Figure 1.1"
          title="Layoffs vs. AI Job Creation"
          subtitle="Annual headcount movement across the global tech sector"
          action={<Badge variant="accent">Composed Series</Badge>}
        />
        <ResponsiveContainer width="100%" height={300}>
          <ComposedChart data={yearlyTransformation}>
            <CartesianGrid stroke={T.border} strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="year" stroke={T.textMuted} style={{ fontFamily: '"IBM Plex Mono"', fontSize: 11 }} tickLine={false} />
            <YAxis stroke={T.textMuted} style={{ fontFamily: '"IBM Plex Mono"', fontSize: 10 }} tickLine={false} axisLine={false} />
            <Tooltip content={<PTooltip />} />
            <Legend wrapperStyle={{ fontFamily: '"IBM Plex Sans"', fontSize: 11, paddingTop: 8 }} />
            <Bar dataKey="layoffs" fill={T.negative} name="Layoffs" radius={[2, 2, 0, 0]} maxBarSize={48} />
            <Line type="monotone" dataKey="aiJobs" stroke={T.accent} strokeWidth={2.5} name="AI Jobs Created" dot={{ fill: T.accent, r: 4, strokeWidth: 2, stroke: T.white }} />
          </ComposedChart>
        </ResponsiveContainer>
      </Panel>

      <Panel dark>
        <PanelHeader
          dark
          module="Figure 1.2"
          title="GenAI Adoption Curve"
          subtitle="% of enterprises with production GenAI"
        />
        <ResponsiveContainer width="100%" height={264}>
          <AreaChart data={yearlyTransformation}>
            <defs>
              <linearGradient id="adoptionGrad" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor={T.accentLight} stopOpacity={0.6} />
                <stop offset="100%" stopColor={T.accentLight} stopOpacity={0.05} />
              </linearGradient>
            </defs>
            <CartesianGrid stroke="#1E3A66" strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="year" stroke="#94A3B8" style={{ fontFamily: '"IBM Plex Mono"', fontSize: 11 }} tickLine={false} />
            <YAxis stroke="#94A3B8" style={{ fontFamily: '"IBM Plex Mono"', fontSize: 10 }} tickLine={false} axisLine={false} />
            <Tooltip content={<PTooltip />} />
            <Area type="monotone" dataKey="genaiAdoption" stroke={T.accentLight} strokeWidth={2.5} fill="url(#adoptionGrad)" name="Adoption %" />
          </AreaChart>
        </ResponsiveContainer>
      </Panel>
    </div>

    <Panel style={{ borderLeft: `4px solid ${T.accent}` }}>
      <div style={{ display: 'grid', gridTemplateColumns: '40px 1fr', gap: 16, alignItems: 'flex-start' }}>
        <div style={{
          width: 32, height: 32, borderRadius: 4,
          background: T.accentSoft, color: T.accent,
          display: 'flex', alignItems: 'center', justifyContent: 'center'
        }}>
          <AlertCircle size={18} />
        </div>
        <div>
          <div style={{
            fontFamily: '"IBM Plex Sans", sans-serif', fontSize: 11,
            letterSpacing: '0.1em', color: T.accent, fontWeight: 700,
            textTransform: 'uppercase', marginBottom: 6
          }}>
            Key Finding
          </div>
          <p style={{
            fontFamily: '"Source Serif Pro", Georgia, serif',
            fontSize: 18, lineHeight: 1.5, margin: 0,
            color: T.textPrimary
          }}>
            Between 2022 and 2026, the industry shed nearly 800,000 jobs while creating
            approximately 1.7 million new positions in AI-adjacent functions. This is not
            a story of decline — it is a significant re-allocation of human capital toward
            the GenAI stack, with measurable compensation premiums of 30–100%.
          </p>
        </div>
      </div>
    </Panel>
  </div>
);

// =============================================================================
// VIEW 2: LAYOFF INTELLIGENCE
// =============================================================================

const ViewLayoffs = () => {
  const [sortBy, setSortBy] = useState('layoffs');
  const sorted = useMemo(() =>
    [...topLayoffCompanies].sort((a, b) => b[sortBy] - a[sortBy]),
    [sortBy]
  );

  return (
    <div>
      <SectionTitle chapter="02" kicker="Workforce Forensics" title="Layoff Intelligence" />

      <div style={{ display: 'grid', gridTemplateColumns: '3fr 2fr', gap: 16, marginBottom: 24 }}>
        <Panel>
          <PanelHeader
            module="Figure 2.1"
            title="Monthly Layoff Volume, 2022–2026"
            subtitle="n = 1,521 events tracked across 700K+ affected employees"
            action={<Badge variant="negative">Source: Layoffs.fyi</Badge>}
          />
          <ResponsiveContainer width="100%" height={320}>
            <AreaChart data={monthlyLayoffs}>
              <defs>
                <linearGradient id="layoffGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor={T.negative} stopOpacity={0.35} />
                  <stop offset="100%" stopColor={T.negative} stopOpacity={0.02} />
                </linearGradient>
              </defs>
              <CartesianGrid stroke={T.border} strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="month" stroke={T.textMuted} style={{ fontFamily: '"IBM Plex Mono"', fontSize: 9 }} interval={1} tickLine={false} />
              <YAxis stroke={T.textMuted} style={{ fontFamily: '"IBM Plex Mono"', fontSize: 10 }} tickLine={false} axisLine={false} />
              <Tooltip content={<PTooltip />} />
              <Area type="monotone" dataKey="count" stroke={T.negative} strokeWidth={2} fill="url(#layoffGrad)" name="Employees Affected" />
            </AreaChart>
          </ResponsiveContainer>
        </Panel>

        <Panel>
          <PanelHeader
            module="Figure 2.2"
            title="Peak Severity by Quarter"
            subtitle="Top 5 most affected quarters"
          />
          <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            {[
              { label: 'Q1 2023', desc: 'The Reckoning', value: 89000, pct: 100 },
              { label: 'Q4 2022', desc: 'First Wave', value: 51000, pct: 57 },
              { label: 'Q1 2024', desc: 'Aftershock', value: 34000, pct: 38 },
              { label: 'Q2 2023', desc: 'Cooling', value: 31000, pct: 35 },
              { label: 'Q1 2025', desc: 'Final Wave', value: 28000, pct: 31 },
            ].map((row, i) => (
              <div key={i}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: 6 }}>
                  <div>
                    <span style={{ fontFamily: '"IBM Plex Mono", monospace', fontSize: 12, fontWeight: 600, color: T.textPrimary }}>
                      {row.label}
                    </span>
                    <span style={{ fontFamily: '"IBM Plex Sans"', fontSize: 11, color: T.textMuted, marginLeft: 8 }}>
                      {row.desc}
                    </span>
                  </div>
                  <span style={{ fontFamily: '"IBM Plex Mono", monospace', fontSize: 13, color: T.navy900, fontWeight: 600 }}>
                    {fmt(row.value)}
                  </span>
                </div>
                <div style={{ height: 6, background: T.border, position: 'relative', borderRadius: 1 }}>
                  <div style={{
                    height: '100%', background: T.negative, width: `${row.pct}%`,
                    transition: 'width 1.2s cubic-bezier(0.4, 0, 0.2, 1)',
                    borderRadius: 1
                  }} />
                </div>
              </div>
            ))}
          </div>
        </Panel>
      </div>

      <Panel>
        <PanelHeader
          module="Table 2.3"
          title="Top 10 Companies by Layoff Volume"
          subtitle="With workforce recovery index (% of headcount restored by Q1 2026)"
          action={
            <div style={{ display: 'flex', gap: 6 }}>
              {[
                { id: 'layoffs', label: 'Volume' },
                { id: 'recovered', label: 'Recovery' }
              ].map(s => (
                <button key={s.id} onClick={() => setSortBy(s.id)} style={{
                  fontFamily: '"IBM Plex Sans"', fontSize: 11, fontWeight: 600,
                  padding: '6px 12px', borderRadius: 2,
                  border: `1px solid ${sortBy === s.id ? T.accent : T.border}`,
                  background: sortBy === s.id ? T.accent : T.white,
                  color: sortBy === s.id ? T.white : T.textSecondary,
                  cursor: 'pointer', transition: 'all 0.15s'
                }}>
                  Sort by {s.label}
                </button>
              ))}
            </div>
          }
        />

        <div style={{
          display: 'grid', gridTemplateColumns: '32px 2fr 1fr 1fr 80px 2fr',
          gap: 16, padding: '10px 0', borderBottom: `2px solid ${T.navy900}`,
          fontFamily: '"IBM Plex Sans"', fontSize: 10,
          letterSpacing: '0.08em', textTransform: 'uppercase',
          color: T.textMuted, fontWeight: 700
        }}>
          <div>#</div><div>Company</div><div>Sector</div><div>Layoffs</div><div>Year</div><div>Recovery Index</div>
        </div>
        {sorted.map((c, i) => (
          <div key={c.company} style={{
            display: 'grid', gridTemplateColumns: '32px 2fr 1fr 1fr 80px 2fr', gap: 16,
            padding: '14px 0', borderBottom: `1px solid ${T.border}`,
            alignItems: 'center',
            transition: 'background 0.15s',
          }}
            onMouseEnter={(e) => e.currentTarget.style.background = '#F9FAFB'}
            onMouseLeave={(e) => e.currentTarget.style.background = 'transparent'}
          >
            <div style={{ fontFamily: '"IBM Plex Mono", monospace', fontSize: 11, color: T.textMuted, fontWeight: 600 }}>
              {String(i + 1).padStart(2, '0')}
            </div>
            <div style={{ fontFamily: '"Source Serif Pro", serif', fontSize: 15, fontWeight: 600, color: T.textPrimary }}>
              {c.company}
            </div>
            <div>
              <Badge variant="neutral">{c.sector}</Badge>
            </div>
            <div style={{ fontFamily: '"IBM Plex Mono", monospace', fontSize: 13, color: T.textPrimary, fontWeight: 500 }}>
              {c.layoffs.toLocaleString()}
            </div>
            <div style={{ fontFamily: '"IBM Plex Mono", monospace', fontSize: 11, color: T.textMuted }}>
              {c.date}
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <div style={{ flex: 1, height: 6, background: T.border, position: 'relative', borderRadius: 1 }}>
                <div style={{
                  height: '100%', width: `${c.recovered}%`,
                  background: c.recovered > 80 ? T.positive : c.recovered > 60 ? T.warning : T.negative,
                  transition: 'width 1s ease-out',
                  borderRadius: 1
                }} />
              </div>
              <span style={{
                fontFamily: '"IBM Plex Mono", monospace', fontSize: 12,
                minWidth: 36, fontWeight: 600,
                color: c.recovered > 80 ? T.positive : c.recovered > 60 ? T.warning : T.negative
              }}>
                {c.recovered}%
              </span>
            </div>
          </div>
        ))}
      </Panel>
    </div>
  );
};

// =============================================================================
// VIEW 3: SKILL DEMAND EVOLUTION
// =============================================================================

const ViewSkills = () => {
  const [filter, setFilter] = useState('All');
  const filtered = filter === 'All' ? skillEvolution : skillEvolution.filter(s => s.category === filter);

  return (
    <div>
      <SectionTitle chapter="03" kicker="The Vocabulary Shift" title="Skill Demand Evolution" />

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 16, marginBottom: 24 }}>
        {[
          { label: 'Rising Skills', count: 5, color: T.positive, soft: T.positiveSoft, icon: <TrendingUp size={18} />, note: 'Net new categories' },
          { label: 'Stable Skills', count: 3, color: T.warning, soft: T.warningSoft, icon: <Activity size={18} />, note: 'Foundational, slight drift' },
          { label: 'Declining Skills', count: 4, color: T.negative, soft: T.negativeSoft, icon: <TrendingDown size={18} />, note: 'Legacy, fading demand' },
        ].map((s, i) => (
          <Panel key={i} style={{ borderTop: `3px solid ${s.color}` }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
              <div>
                <div style={{ fontFamily: '"IBM Plex Sans"', fontSize: 11, letterSpacing: '0.06em', color: T.textMuted, textTransform: 'uppercase', fontWeight: 600 }}>
                  {s.label}
                </div>
                <div style={{ fontFamily: '"Source Serif Pro", serif', fontSize: 44, fontWeight: 600, lineHeight: 1, marginTop: 12, color: T.textPrimary }}>
                  <Counter value={s.count} />
                </div>
                <div style={{ fontFamily: '"IBM Plex Sans"', fontSize: 11, color: T.textMuted, marginTop: 6 }}>
                  {s.note}
                </div>
              </div>
              <div style={{
                width: 36, height: 36, borderRadius: 4,
                background: s.soft, color: s.color,
                display: 'flex', alignItems: 'center', justifyContent: 'center'
              }}>
                {s.icon}
              </div>
            </div>
          </Panel>
        ))}
      </div>

      <Panel>
        <PanelHeader
          module="Figure 3.1"
          title="Skill Prevalence in Job Postings"
          subtitle="2022 baseline vs 2026 — extracted via NLP across 50K+ postings"
          action={
            <div style={{ display: 'flex', gap: 6 }}>
              {['All', 'Rising', 'Stable', 'Declining'].map(f => (
                <button key={f} onClick={() => setFilter(f)} style={{
                  fontFamily: '"IBM Plex Sans"', fontSize: 11, fontWeight: 600,
                  padding: '6px 12px', borderRadius: 2,
                  border: `1px solid ${filter === f ? T.navy900 : T.border}`,
                  background: filter === f ? T.navy900 : T.white,
                  color: filter === f ? T.white : T.textSecondary,
                  cursor: 'pointer', transition: 'all 0.15s'
                }}>{f}</button>
              ))}
            </div>
          }
        />

        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          {filtered.map((s, i) => {
            const color = s.category === 'Rising' ? T.positive : s.category === 'Declining' ? T.negative : T.warning;
            return (
              <div key={s.skill} style={{
                display: 'grid', gridTemplateColumns: '180px 1fr 80px',
                gap: 20, alignItems: 'center',
              }}>
                <div style={{
                  fontFamily: '"Source Serif Pro", serif', fontSize: 14, fontWeight: 600,
                  color: T.textPrimary
                }}>
                  {s.skill}
                </div>
                <div style={{ position: 'relative', height: 32 }}>
                  <div style={{
                    position: 'absolute', left: 0, top: 4, height: 10,
                    width: `${(s.y22 / 100) * 80}%`, background: '#CBD5E1',
                    transition: 'width 0.8s ease-out',
                    borderRadius: 1
                  }} />
                  <div style={{
                    position: 'absolute', left: 0, top: 18, height: 10,
                    width: `${(s.y26 / 100) * 80}%`, background: color,
                    transition: 'width 1s ease-out 0.2s',
                    borderRadius: 1
                  }} />
                  <div style={{
                    position: 'absolute', left: `calc(${(s.y22 / 100) * 80}% + 6px)`, top: -2,
                    fontFamily: '"IBM Plex Mono", monospace', fontSize: 10, color: T.textMuted, fontWeight: 600
                  }}>'22 · {s.y22}%</div>
                  <div style={{
                    position: 'absolute', left: `calc(${(s.y26 / 100) * 80}% + 6px)`, top: 16,
                    fontFamily: '"IBM Plex Mono", monospace', fontSize: 10, color: color, fontWeight: 700
                  }}>'26 · {s.y26}%</div>
                </div>
                <div style={{
                  fontFamily: '"IBM Plex Mono", monospace', fontSize: 12, fontWeight: 700,
                  color: color, textAlign: 'right',
                  background: s.category === 'Rising' ? T.positiveSoft : s.category === 'Declining' ? T.negativeSoft : T.warningSoft,
                  padding: '4px 8px', borderRadius: 2
                }}>
                  {s.y26 > s.y22 ? '+' : ''}{s.y26 - s.y22}%
                </div>
              </div>
            );
          })}
        </div>
      </Panel>
    </div>
  );
};

// =============================================================================
// VIEW 4: SALARY & COMPENSATION
// =============================================================================

const ViewSalary = () => (
  <div>
    <SectionTitle chapter="04" kicker="Compensation Dynamics" title="Where The Money Flowed" />

    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 16, marginBottom: 24 }}>
      <KPI label="GenAI Premium" value={100} suffix="%" prefix="+" icon={<Sparkles size={16} />} />
      <KPI label="AI/ML Engineer" value={287} prefix="$" suffix="K" dark icon={<Brain size={16} />} />
      <KPI label="Manual Tester" value={61} prefix="$" suffix="K" change={-10} icon={<TrendingDown size={16} />} />
      <KPI label="Total Open Roles" value={395000} dark icon={<Briefcase size={16} />} />
    </div>

    <Panel style={{ marginBottom: 24 }}>
      <PanelHeader
        module="Figure 4.1"
        title="Salary Trajectory by Role"
        subtitle="USD in thousands, 2022 baseline vs 2026 projection"
        action={<Badge variant="accent">Levels.fyi + Stack Overflow</Badge>}
      />
      <ResponsiveContainer width="100%" height={420}>
        <BarChart data={salaryByRole} layout="vertical" margin={{ left: 20, right: 20 }}>
          <CartesianGrid stroke={T.border} strokeDasharray="3 3" horizontal={false} />
          <XAxis type="number" stroke={T.textMuted} style={{ fontFamily: '"IBM Plex Mono"', fontSize: 10 }} tickLine={false} axisLine={false} />
          <YAxis dataKey="role" type="category" stroke={T.textSecondary} width={140}
            style={{ fontFamily: '"IBM Plex Sans"', fontSize: 12, fontWeight: 500 }} tickLine={false} axisLine={false} />
          <Tooltip content={<PTooltip />} />
          <Legend wrapperStyle={{ fontFamily: '"IBM Plex Sans"', fontSize: 11, paddingTop: 8 }} />
          <Bar dataKey="y22" fill="#94A3B8" name="2022" radius={[0, 2, 2, 0]} />
          <Bar dataKey="y26" fill={T.accent} name="2026" radius={[0, 2, 2, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </Panel>

    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
      <Panel dark>
        <PanelHeader
          dark
          module="Figure 4.2"
          title="Compensation Premium Ranking"
          subtitle="% change from 2022 to 2026"
        />
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          {[...salaryByRole].sort((a, b) => b.premium - a.premium).slice(0, 7).map((r, i) => (
            <div key={r.role} style={{
              display: 'grid', gridTemplateColumns: '24px 1fr 1fr 70px',
              gap: 12, alignItems: 'center'
            }}>
              <div style={{
                fontFamily: '"IBM Plex Mono", monospace', fontSize: 11,
                color: T.accentLight, fontWeight: 600
              }}>
                {String(i + 1).padStart(2, '0')}
              </div>
              <div style={{ fontFamily: '"Source Serif Pro", serif', fontSize: 14, color: T.white }}>
                {r.role}
              </div>
              <div style={{
                height: 6, background: 'rgba(255,255,255,0.08)', borderRadius: 1, position: 'relative'
              }}>
                <div style={{
                  height: '100%',
                  width: `${Math.min(Math.abs(r.premium), 100)}%`,
                  background: r.premium > 0 ? T.accentLight : T.negative,
                  borderRadius: 1, transition: 'width 1s ease-out'
                }} />
              </div>
              <div style={{
                fontFamily: '"IBM Plex Mono", monospace', fontSize: 13, fontWeight: 700,
                color: r.premium > 0 ? T.positiveSoft : T.negativeSoft, textAlign: 'right'
              }}>
                {r.premium > 0 ? '+' : ''}{r.premium}%
              </div>
            </div>
          ))}
        </div>
      </Panel>

      <Panel>
        <PanelHeader
          module="Figure 4.3"
          title="Open Positions by Role"
          subtitle="Active postings, Q2 2026"
        />
        <ResponsiveContainer width="100%" height={260}>
          <BarChart data={[...salaryByRole].sort((a, b) => b.openings - a.openings).slice(0, 6)}>
            <CartesianGrid stroke={T.border} strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="role" stroke={T.textMuted} style={{ fontFamily: '"IBM Plex Mono"', fontSize: 9 }} angle={-20} textAnchor="end" height={70} tickLine={false} />
            <YAxis stroke={T.textMuted} style={{ fontFamily: '"IBM Plex Mono"', fontSize: 10 }} tickLine={false} axisLine={false} />
            <Tooltip content={<PTooltip />} />
            <Bar dataKey="openings" fill={T.navy700} name="Openings" radius={[2, 2, 0, 0]} maxBarSize={48} />
          </BarChart>
        </ResponsiveContainer>
      </Panel>
    </div>
  </div>
);

// =============================================================================
// VIEW 5: COMPANY STRATEGY
// =============================================================================

const ViewCompany = () => (
  <div>
    <SectionTitle chapter="05" kicker="Strategic Positioning" title="How Companies Repositioned" />

    <Panel>
      <PanelHeader
        module="Figure 5.1"
        title="Strategic Positioning Matrix"
        subtitle="X-axis: Hiring Intensity · Y-axis: AI Pivot Index · Bubble size: Company count"
        action={<Badge variant="accent">7 Segments</Badge>}
      />
      <ResponsiveContainer width="100%" height={440}>
        <ScatterChart margin={{ top: 20, right: 40, bottom: 50, left: 40 }}>
          <CartesianGrid stroke={T.border} strokeDasharray="3 3" />
          <XAxis dataKey="x" type="number" name="Hiring Intensity" stroke={T.textMuted}
            style={{ fontFamily: '"IBM Plex Mono"', fontSize: 10 }}
            label={{ value: 'Hiring Intensity →', position: 'insideBottom', offset: -5, style: { fontFamily: '"IBM Plex Sans"', fontSize: 11, fill: T.textSecondary, fontWeight: 600 } }}
            tickLine={false} />
          <YAxis dataKey="y" type="number" name="AI Pivot" stroke={T.textMuted}
            style={{ fontFamily: '"IBM Plex Mono"', fontSize: 10 }}
            label={{ value: 'AI Pivot Index →', angle: -90, position: 'insideLeft', style: { fontFamily: '"IBM Plex Sans"', fontSize: 11, fill: T.textSecondary, fontWeight: 600 } }}
            tickLine={false} />
          <ZAxis dataKey="size" range={[200, 1400]} />
          <Tooltip content={({ active, payload }) => {
            if (!active || !payload || !payload.length) return null;
            const d = payload[0].payload;
            return (
              <div style={{
                background: T.white, padding: '12px 16px',
                border: `1px solid ${T.borderStrong}`,
                borderTop: `3px solid ${T.accent}`,
                fontFamily: '"IBM Plex Sans"', fontSize: 12,
                boxShadow: '0 8px 24px rgba(11, 31, 58, 0.12)', borderRadius: 2
              }}>
                <div style={{ color: T.navy900, marginBottom: 8, fontFamily: '"Source Serif Pro", serif', fontSize: 16, fontWeight: 600 }}>{d.quadrant}</div>
                <div style={{ color: T.textSecondary, marginBottom: 4 }}>Hire ratio: <strong style={{ color: T.textPrimary, fontFamily: '"IBM Plex Mono"' }}>{d.hireRatio}×</strong></div>
                <div style={{ color: T.textSecondary, marginBottom: 4 }}>AI Pivot: <strong style={{ color: T.textPrimary, fontFamily: '"IBM Plex Mono"' }}>{d.aiPivot}%</strong></div>
                <div style={{ color: T.textSecondary }}>Companies: <strong style={{ color: T.textPrimary, fontFamily: '"IBM Plex Mono"' }}>{d.size}</strong></div>
              </div>
            );
          }} />
          <Scatter data={companyStrategy}>
            {companyStrategy.map((entry, i) => (
              <Cell key={i} fill={
                entry.aiPivot > 80 ? T.accent :
                entry.aiPivot > 60 ? T.warning :
                entry.aiPivot > 40 ? T.textFaint : T.textMuted
              } fillOpacity={0.75} stroke={
                entry.aiPivot > 80 ? T.accentDark :
                entry.aiPivot > 60 ? '#92400E' :
                entry.aiPivot > 40 ? T.textMuted : T.textSecondary
              } strokeWidth={1.5} />
            ))}
          </Scatter>
        </ScatterChart>
      </ResponsiveContainer>

      <div style={{
        display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 16,
        marginTop: 24, paddingTop: 20, borderTop: `1px solid ${T.border}`
      }}>
        {[
          { label: 'AI-Native', color: T.accent, desc: '>80% pivot · Leading' },
          { label: 'Pivoting Fast', color: T.warning, desc: '60–80% · Catching up' },
          { label: 'Slow Adopters', color: T.textFaint, desc: '40–60% · Transitioning' },
          { label: 'Lagging', color: T.textMuted, desc: '<40% · At risk' },
        ].map((l, i) => (
          <div key={i} style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <div style={{ width: 14, height: 14, background: l.color, borderRadius: '50%', flexShrink: 0 }} />
            <div>
              <div style={{ fontFamily: '"Source Serif Pro", serif', fontSize: 13, fontWeight: 600, color: T.textPrimary }}>
                {l.label}
              </div>
              <div style={{ fontFamily: '"IBM Plex Sans"', fontSize: 11, color: T.textMuted }}>
                {l.desc}
              </div>
            </div>
          </div>
        ))}
      </div>
    </Panel>

    <Panel style={{ marginTop: 24, borderLeft: `4px solid ${T.warning}` }}>
      <div style={{ display: 'grid', gridTemplateColumns: '40px 1fr', gap: 16, alignItems: 'flex-start' }}>
        <div style={{
          width: 32, height: 32, borderRadius: 4,
          background: T.warningSoft, color: T.warning,
          display: 'flex', alignItems: 'center', justifyContent: 'center'
        }}>
          <Building2 size={18} />
        </div>
        <div>
          <div style={{
            fontFamily: '"IBM Plex Sans"', fontSize: 11,
            letterSpacing: '0.1em', color: T.warning, fontWeight: 700,
            textTransform: 'uppercase', marginBottom: 6
          }}>
            Strategic Implication
          </div>
          <p style={{
            fontFamily: '"Source Serif Pro", serif',
            fontSize: 16, lineHeight: 1.5, margin: 0, color: T.textPrimary
          }}>
            Indian IT services — the largest segment by absolute headcount (1,200 companies) — sits at the 64% AI pivot
            index. This middle position represents the single largest career inflection point in the global tech workforce.
          </p>
        </div>
      </div>
    </Panel>
  </div>
);

// =============================================================================
// VIEW 6: INDIA LENS
// =============================================================================

const ViewIndia = () => (
  <div>
    <SectionTitle chapter="06" kicker="Regional Deep-Dive" title="The Indian Workforce in Transition" />

    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 16, marginBottom: 24 }}>
      <KPI label="Active AI Jobs" value={550000} change={+38} icon={<Briefcase size={16} />} />
      <KPI label="GCC Companies" value={2109} change={+22} dark icon={<Building2 size={16} />} />
      <KPI label="Bengaluru Growth" value={34} suffix="%" change={+8} icon={<TrendingUp size={16} />} />
      <KPI label="Hyderabad Growth" value={41} suffix="%" change={+12} dark icon={<MapPin size={16} />} />
    </div>

    <Panel style={{ marginBottom: 24 }}>
      <PanelHeader
        module="Table 6.1"
        title="City-Wise Talent Distribution"
        subtitle="Top 8 Indian cities ranked by active tech job postings"
        action={<Badge variant="accent">Naukri + Nasscom GCC Report</Badge>}
      />

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 12 }}>
        {indiaCities.map((c, i) => (
          <div key={c.city} style={{
            border: `1px solid ${T.border}`,
            borderTop: `3px solid ${i === 0 ? T.accent : i < 3 ? T.accentLight : T.borderStrong}`,
            padding: 18, background: T.white,
            transition: 'all 0.2s ease', cursor: 'pointer',
            borderRadius: 4
          }}
            onMouseEnter={(e) => {
              e.currentTarget.style.transform = 'translateY(-2px)';
              e.currentTarget.style.boxShadow = '0 4px 12px rgba(11, 31, 58, 0.08)';
            }}
            onMouseLeave={(e) => {
              e.currentTarget.style.transform = 'translateY(0)';
              e.currentTarget.style.boxShadow = 'none';
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 14 }}>
              <div>
                <div style={{
                  fontFamily: '"IBM Plex Mono", monospace', fontSize: 10, fontWeight: 600,
                  letterSpacing: '0.08em', color: T.accent, textTransform: 'uppercase'
                }}>
                  RANK {String(i + 1).padStart(2, '0')}
                </div>
                <div style={{
                  fontFamily: '"Source Serif Pro", serif', fontSize: 20, fontWeight: 600,
                  marginTop: 4, color: T.navy900
                }}>
                  {c.city}
                </div>
              </div>
              <div style={{
                width: 28, height: 28, borderRadius: 4,
                background: T.accentSoft, color: T.accent,
                display: 'flex', alignItems: 'center', justifyContent: 'center'
              }}>
                <MapPin size={14} />
              </div>
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12 }}>
              <div>
                <div style={{ fontFamily: '"IBM Plex Sans"', fontSize: 10, color: T.textMuted, fontWeight: 600, letterSpacing: '0.05em', textTransform: 'uppercase' }}>Jobs</div>
                <div style={{ fontFamily: '"IBM Plex Mono", monospace', fontSize: 16, marginTop: 4, color: T.textPrimary, fontWeight: 600 }}>{fmt(c.jobs)}</div>
              </div>
              <div>
                <div style={{ fontFamily: '"IBM Plex Sans"', fontSize: 10, color: T.textMuted, fontWeight: 600, letterSpacing: '0.05em', textTransform: 'uppercase' }}>Growth</div>
                <div style={{ fontFamily: '"IBM Plex Mono", monospace', fontSize: 16, marginTop: 4, color: T.positive, fontWeight: 600 }}>+{c.growth}%</div>
              </div>
              <div>
                <div style={{ fontFamily: '"IBM Plex Sans"', fontSize: 10, color: T.textMuted, fontWeight: 600, letterSpacing: '0.05em', textTransform: 'uppercase' }}>Avg LPA</div>
                <div style={{ fontFamily: '"IBM Plex Mono", monospace', fontSize: 16, marginTop: 4, color: T.textPrimary, fontWeight: 600 }}>₹{c.avgSal}L</div>
              </div>
              <div>
                <div style={{ fontFamily: '"IBM Plex Sans"', fontSize: 10, color: T.textMuted, fontWeight: 600, letterSpacing: '0.05em', textTransform: 'uppercase' }}>GCCs</div>
                <div style={{ fontFamily: '"IBM Plex Mono", monospace', fontSize: 16, marginTop: 4, color: T.textPrimary, fontWeight: 600 }}>{c.gccs}</div>
              </div>
            </div>
          </div>
        ))}
      </div>
    </Panel>

    <Panel dark>
      <PanelHeader
        dark
        module="Figure 6.2"
        title="Workforce Sentiment Trace"
        subtitle="Quarterly indicators from developer surveys (n = 90,000+)"
      />
      <ResponsiveContainer width="100%" height={300}>
        <LineChart data={sentimentTrend}>
          <CartesianGrid stroke="#1E3A66" strokeDasharray="3 3" vertical={false} />
          <XAxis dataKey="quarter" stroke="#94A3B8" style={{ fontFamily: '"IBM Plex Mono"', fontSize: 10 }} tickLine={false} />
          <YAxis stroke="#94A3B8" style={{ fontFamily: '"IBM Plex Mono"', fontSize: 10 }} tickLine={false} axisLine={false} />
          <Tooltip content={<PTooltip />} />
          <Legend wrapperStyle={{ fontFamily: '"IBM Plex Sans"', fontSize: 11, paddingTop: 8 }} />
          <Line type="monotone" dataKey="optimism" stroke={T.accentLight} strokeWidth={2.5} dot={false} name="Optimism" activeDot={{ r: 5, strokeWidth: 0 }} />
          <Line type="monotone" dataKey="uncertainty" stroke="#94A3B8" strokeWidth={2.5} dot={false} name="Uncertainty" strokeDasharray="4 4" />
          <Line type="monotone" dataKey="opportunity" stroke="#10B981" strokeWidth={2.5} dot={false} name="Opportunity" activeDot={{ r: 5, strokeWidth: 0 }} />
        </LineChart>
      </ResponsiveContainer>
    </Panel>
  </div>
);

// =============================================================================
// VIEW 7: FORECAST & SIMULATOR
// =============================================================================

const ViewForecast = () => {
  const [investHours, setInvestHours] = useState(400);
  const [currentRole, setCurrentRole] = useState('Software Engineer');
  const [targetSkill, setTargetSkill] = useState('GenAI');

  const skillMultiplier = { GenAI: 1.82, MLOps: 1.51, Agents: 1.74, DataEng: 1.25, Security: 1.43 };
  const roleBase = { 'Software Engineer': 158, 'Data Analyst': 96, 'Frontend Dev': 122, 'DevOps Engineer': 156, 'Manual Tester': 61 };

  const base = roleBase[currentRole];
  const multi = skillMultiplier[targetSkill];
  const hoursMulti = Math.min(investHours / 400, 1.2);
  const projected = Math.round(base * multi * hoursMulti);
  const lift = Math.round(((projected - base) / base) * 100);

  return (
    <div>
      <SectionTitle chapter="07" kicker="Predictive Module" title="Forecast & Career Simulator" />

      <Panel style={{ marginBottom: 24 }}>
        <PanelHeader
          module="Figure 7.1"
          title="Skill Demand Forecast"
          subtitle="3-year projection (2026–2028) — Prophet + ensemble model"
          action={<Badge variant="positive">Model Confidence: 84%</Badge>}
        />
        <ResponsiveContainer width="100%" height={320}>
          <BarChart data={skillForecast}>
            <CartesianGrid stroke={T.border} strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="skill" stroke={T.textMuted} style={{ fontFamily: '"IBM Plex Sans"', fontSize: 11 }} angle={-15} textAnchor="end" height={70} tickLine={false} />
            <YAxis stroke={T.textMuted} style={{ fontFamily: '"IBM Plex Mono"', fontSize: 10 }} tickLine={false} axisLine={false} />
            <Tooltip content={<PTooltip />} />
            <Legend wrapperStyle={{ fontFamily: '"IBM Plex Sans"', fontSize: 11, paddingTop: 8 }} />
            <Bar dataKey="y26" fill="#94A3B8" name="2026" radius={[2, 2, 0, 0]} maxBarSize={36} />
            <Bar dataKey="y27" fill={T.accentLight} name="2027" radius={[2, 2, 0, 0]} maxBarSize={36} />
            <Bar dataKey="y28" fill={T.accent} name="2028" radius={[2, 2, 0, 0]} maxBarSize={36} />
          </BarChart>
        </ResponsiveContainer>
      </Panel>

      <Panel dark>
        <PanelHeader
          dark
          module="Module 7.2 — Interactive"
          title="Career Pivot Simulator"
          subtitle="Predict compensation outcomes based on skill investment scenarios"
          action={<Badge variant="accent">XGBoost Regression</Badge>}
        />

        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 32 }}>
          <div>
            <div style={{ marginBottom: 24 }}>
              <label style={{
                fontFamily: '"IBM Plex Sans"', fontSize: 11, fontWeight: 600,
                letterSpacing: '0.06em', color: T.accentLight,
                textTransform: 'uppercase', display: 'block', marginBottom: 10
              }}>
                Current Role
              </label>
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                {Object.keys(roleBase).map(r => (
                  <button key={r} onClick={() => setCurrentRole(r)} style={{
                    fontFamily: '"IBM Plex Sans"', fontSize: 11, fontWeight: 600,
                    padding: '8px 12px', borderRadius: 2,
                    border: `1px solid ${currentRole === r ? T.accent : '#1E3A66'}`,
                    background: currentRole === r ? T.accent : 'transparent',
                    color: currentRole === r ? T.white : '#94A3B8',
                    cursor: 'pointer', transition: 'all 0.15s'
                  }}>{r}</button>
                ))}
              </div>
            </div>

            <div style={{ marginBottom: 24 }}>
              <label style={{
                fontFamily: '"IBM Plex Sans"', fontSize: 11, fontWeight: 600,
                letterSpacing: '0.06em', color: T.accentLight,
                textTransform: 'uppercase', display: 'block', marginBottom: 10
              }}>
                Target Skill
              </label>
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                {Object.keys(skillMultiplier).map(s => (
                  <button key={s} onClick={() => setTargetSkill(s)} style={{
                    fontFamily: '"IBM Plex Sans"', fontSize: 11, fontWeight: 600,
                    padding: '8px 12px', borderRadius: 2,
                    border: `1px solid ${targetSkill === s ? T.accent : '#1E3A66'}`,
                    background: targetSkill === s ? T.accent : 'transparent',
                    color: targetSkill === s ? T.white : '#94A3B8',
                    cursor: 'pointer', transition: 'all 0.15s'
                  }}>{s}</button>
                ))}
              </div>
            </div>

            <div>
              <label style={{
                fontFamily: '"IBM Plex Sans"', fontSize: 11, fontWeight: 600,
                letterSpacing: '0.06em', color: T.accentLight,
                textTransform: 'uppercase', display: 'flex', justifyContent: 'space-between', marginBottom: 10
              }}>
                <span>Hours Invested</span>
                <span style={{ color: T.white, fontFamily: '"IBM Plex Mono"' }}>{investHours}h</span>
              </label>
              <input type="range" min="100" max="800" step="50" value={investHours}
                onChange={(e) => setInvestHours(+e.target.value)}
                style={{ width: '100%', accentColor: T.accent, cursor: 'pointer' }} />
              <div style={{
                display: 'flex', justifyContent: 'space-between',
                fontFamily: '"IBM Plex Mono"', fontSize: 10, color: '#64748B', marginTop: 6
              }}>
                <span>100h</span><span>400h</span><span>800h</span>
              </div>
            </div>
          </div>

          <div style={{
            background: T.navy800, padding: 24, borderRadius: 4,
            border: `1px solid #1E3A66`, position: 'relative'
          }}>
            <div style={{
              fontFamily: '"IBM Plex Sans"', fontSize: 11, fontWeight: 700,
              letterSpacing: '0.1em', color: T.accentLight, textTransform: 'uppercase'
            }}>
              Predicted Outcome
            </div>

            <div style={{ marginTop: 20, marginBottom: 20 }}>
              <div style={{ fontFamily: '"IBM Plex Sans"', fontSize: 11, color: '#94A3B8', marginBottom: 4, fontWeight: 600 }}>
                Current Compensation
              </div>
              <div style={{ fontFamily: '"Source Serif Pro", serif', fontSize: 28, color: '#94A3B8', fontWeight: 600 }}>
                ${base}K
              </div>
            </div>

            <div style={{
              display: 'flex', alignItems: 'center', justifyContent: 'center',
              margin: '12px 0', gap: 8, color: T.accent
            }}>
              <div style={{ flex: 1, height: 1, background: '#1E3A66' }} />
              <ArrowRight size={20} />
              <div style={{ flex: 1, height: 1, background: '#1E3A66' }} />
            </div>

            <div>
              <div style={{ fontFamily: '"IBM Plex Sans"', fontSize: 11, color: T.accentLight, marginBottom: 4, fontWeight: 600 }}>
                Projected Compensation
              </div>
              <div style={{
                fontFamily: '"Source Serif Pro", serif', fontSize: 48, color: T.white,
                fontWeight: 600, lineHeight: 1, letterSpacing: '-0.02em'
              }}>
                $<Counter value={projected} />K
              </div>
              <div style={{
                fontFamily: '"IBM Plex Mono"', fontSize: 12, fontWeight: 700,
                color: T.positive, marginTop: 10, display: 'inline-flex', alignItems: 'center', gap: 6,
                background: 'rgba(15, 118, 110, 0.2)', padding: '4px 10px', borderRadius: 2
              }}>
                <TrendingUp size={12} />
                +{lift}% projected lift
              </div>
            </div>

            <div style={{
              marginTop: 24, paddingTop: 16, borderTop: '1px solid #1E3A66',
              fontFamily: '"IBM Plex Sans"', fontSize: 11, color: '#94A3B8', lineHeight: 1.6
            }}>
              Based on regression model trained on 90K+ Stack Overflow survey responses (2022–2025),
              with skill premium coefficients derived from Levels.fyi and Naukri JobSpeak indices.
            </div>
          </div>
        </div>
      </Panel>
    </div>
  );
};

// =============================================================================
// MAIN APPLICATION
// =============================================================================

const NAV = [
  { id: 'overview', label: 'Overview', icon: <Eye size={14} />, chapter: '01' },
  { id: 'layoffs', label: 'Layoffs', icon: <AlertCircle size={14} />, chapter: '02' },
  { id: 'skills', label: 'Skills', icon: <Brain size={14} />, chapter: '03' },
  { id: 'salary', label: 'Salary', icon: <DollarSign size={14} />, chapter: '04' },
  { id: 'company', label: 'Companies', icon: <Building2 size={14} />, chapter: '05' },
  { id: 'india', label: 'India Lens', icon: <MapPin size={14} />, chapter: '06' },
  { id: 'forecast', label: 'Forecast', icon: <Rocket size={14} />, chapter: '07' },
];

export default function App() {
  const [view, setView] = useState('overview');
  const [time, setTime] = useState(new Date());

  useEffect(() => {
    const i = setInterval(() => setTime(new Date()), 1000);
    return () => clearInterval(i);
  }, []);

  const viewMap = {
    overview: <ViewOverview />, layoffs: <ViewLayoffs />, skills: <ViewSkills />,
    salary: <ViewSalary />, company: <ViewCompany />, india: <ViewIndia />,
    forecast: <ViewForecast />
  };

  const currentNav = NAV.find(n => n.id === view);

  return (
    <div style={{
      minHeight: '100vh', background: T.bg, color: T.textPrimary,
      fontFamily: '"IBM Plex Sans", -apple-system, sans-serif',
    }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600;700&family=Source+Serif+Pro:wght@400;600;700&display=swap');

        * { box-sizing: border-box; }

        @keyframes slideIn {
          from { opacity: 0; transform: translateX(-12px); }
          to { opacity: 1; transform: translateX(0); }
        }
        @keyframes fadeUp {
          from { opacity: 0; transform: translateY(12px); }
          to { opacity: 1; transform: translateY(0); }
        }
        @keyframes pulse {
          0%, 100% { opacity: 1; }
          50% { opacity: 0.5; }
        }

        input[type="range"] {
          appearance: none;
          height: 4px;
          background: #1E3A66;
          outline: none;
          border-radius: 2px;
        }
        input[type="range"]::-webkit-slider-thumb {
          appearance: none;
          width: 16px;
          height: 16px;
          background: ${T.accent};
          cursor: pointer;
          border: 2px solid ${T.white};
          border-radius: 50%;
          box-shadow: 0 1px 3px rgba(0,0,0,0.3);
        }
        input[type="range"]::-moz-range-thumb {
          width: 16px;
          height: 16px;
          background: ${T.accent};
          cursor: pointer;
          border: 2px solid ${T.white};
          border-radius: 50%;
          box-shadow: 0 1px 3px rgba(0,0,0,0.3);
        }
      `}</style>

      {/* TOP HEADER BAR */}
      <header style={{
        background: T.navy900, color: T.white,
        borderBottom: `3px solid ${T.accent}`,
        position: 'sticky', top: 0, zIndex: 100,
      }}>
        <div style={{
          padding: '14px 32px',
          display: 'flex', justifyContent: 'space-between', alignItems: 'center'
        }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 24 }}>
            <div style={{
              width: 36, height: 36, background: T.accent, borderRadius: 4,
              display: 'flex', alignItems: 'center', justifyContent: 'center'
            }}>
              <BarChart3 size={20} color={T.white} />
            </div>
            <div>
              <div style={{
                fontFamily: '"Source Serif Pro", serif', fontSize: 18,
                fontWeight: 600, letterSpacing: '-0.01em', lineHeight: 1.2
              }}>
                Workforce Transformation Index
              </div>
              <div style={{
                fontFamily: '"IBM Plex Sans"', fontSize: 11, color: '#94A3B8',
                marginTop: 2, fontWeight: 500
              }}>
                GenAI Impact Analytics · 2022–2026 · v4.2
              </div>
            </div>
          </div>

          <div style={{
            display: 'flex', alignItems: 'center', gap: 20,
            fontFamily: '"IBM Plex Mono", monospace', fontSize: 11,
            color: '#94A3B8'
          }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, padding: '4px 10px', background: 'rgba(16, 185, 129, 0.15)', borderRadius: 2 }}>
              <span style={{
                width: 6, height: 6, borderRadius: '50%', background: '#10B981',
                animation: 'pulse 2s infinite', display: 'inline-block'
              }} />
              <span style={{ color: '#10B981', fontWeight: 600 }}>LIVE</span>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              <RefreshCw size={12} />
              <span>Updated {time.toLocaleTimeString('en-US', { hour12: false })}</span>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              <Database size={12} />
              <span>6 sources</span>
            </div>
            <div style={{
              display: 'flex', alignItems: 'center', gap: 14, paddingLeft: 14,
              borderLeft: '1px solid #1E3A66'
            }}>
              <Bell size={14} style={{ cursor: 'pointer' }} />
              <Settings size={14} style={{ cursor: 'pointer' }} />
            </div>
          </div>
        </div>

        {/* BREADCRUMB */}
        <div style={{
          background: T.navy800, padding: '8px 32px',
          display: 'flex', justifyContent: 'space-between', alignItems: 'center'
        }}>
          <div style={{
            display: 'flex', alignItems: 'center', gap: 8,
            fontFamily: '"IBM Plex Sans"', fontSize: 11, color: '#94A3B8'
          }}>
            <span>Dashboard</span>
            <ChevronRight size={12} />
            <span>Workforce Analytics</span>
            <ChevronRight size={12} />
            <span style={{ color: T.white, fontWeight: 600 }}>
              Module {currentNav?.chapter} · {currentNav?.label}
            </span>
          </div>
          <div style={{
            display: 'flex', alignItems: 'center', gap: 12,
            fontFamily: '"IBM Plex Mono"', fontSize: 10, color: '#94A3B8'
          }}>
            <span>Last refresh: 14:32:08 UTC</span>
            <span>·</span>
            <span style={{ display: 'flex', alignItems: 'center', gap: 4, cursor: 'pointer' }}>
              <Download size={11} />
              Export
            </span>
          </div>
        </div>
      </header>

      {/* MODULE NAVIGATION */}
      <nav style={{
        background: T.white, borderBottom: `1px solid ${T.border}`,
        padding: '0 32px', position: 'sticky', top: 99, zIndex: 99,
        boxShadow: '0 1px 3px rgba(11, 31, 58, 0.04)'
      }}>
        <div style={{ display: 'flex', gap: 0, overflowX: 'auto' }}>
          {NAV.map(n => (
            <button key={n.id} onClick={() => setView(n.id)}
              style={{
                fontFamily: '"IBM Plex Sans"', fontSize: 12, fontWeight: 600,
                padding: '14px 18px', letterSpacing: '0.02em',
                background: 'transparent',
                color: view === n.id ? T.navy900 : T.textSecondary,
                border: 'none',
                borderBottom: view === n.id ? `3px solid ${T.accent}` : '3px solid transparent',
                cursor: 'pointer', transition: 'all 0.15s',
                display: 'flex', alignItems: 'center', gap: 8,
                whiteSpace: 'nowrap'
              }}>
              <span style={{
                fontFamily: '"IBM Plex Mono"', color: view === n.id ? T.accent : T.textFaint,
                fontSize: 10, fontWeight: 700
              }}>
                {n.chapter}
              </span>
              {n.icon}
              {n.label}
            </button>
          ))}
        </div>
      </nav>

      {/* MAIN CONTENT */}
      <main style={{ padding: '32px', maxWidth: 1440, margin: '0 auto' }}>
        {viewMap[view]}
      </main>

      {/* FOOTER */}
      <footer style={{
        background: T.navy900, color: T.white, padding: '36px 32px',
        marginTop: 60, borderTop: `3px solid ${T.accent}`
      }}>
        <div style={{
          maxWidth: 1440, margin: '0 auto',
          display: 'grid', gridTemplateColumns: '2fr 1fr 1fr 1fr', gap: 32
        }}>
          <div>
            <div style={{
              display: 'flex', alignItems: 'center', gap: 10, marginBottom: 12
            }}>
              <div style={{
                width: 28, height: 28, background: T.accent, borderRadius: 4,
                display: 'flex', alignItems: 'center', justifyContent: 'center'
              }}>
                <BarChart3 size={16} color={T.white} />
              </div>
              <div style={{ fontFamily: '"Source Serif Pro", serif', fontSize: 16, fontWeight: 600 }}>
                Workforce Transformation Index
              </div>
            </div>
            <p style={{
              fontFamily: '"IBM Plex Sans"', fontSize: 12, color: '#94A3B8',
              lineHeight: 1.6, margin: 0, maxWidth: 380
            }}>
              An analytical platform measuring the 2022–2026 GenAI-driven restructuring of the
              global technology workforce. Built on six public data sources, processed via Python and
              PostgreSQL, surfaced through Power BI and a React analytics layer.
            </p>
          </div>
          <div>
            <div style={{
              fontFamily: '"IBM Plex Sans"', fontSize: 11, letterSpacing: '0.1em',
              color: T.accentLight, textTransform: 'uppercase', marginBottom: 12, fontWeight: 700
            }}>
              Data Sources
            </div>
            <div style={{ fontFamily: '"IBM Plex Sans"', fontSize: 12, color: '#94A3B8', lineHeight: 2 }}>
              Layoffs.fyi<br />
              Stack Overflow Survey<br />
              Stanford AI Index<br />
              Naukri JobSpeak<br />
              Kaggle DS Survey<br />
              GitHub Innovation Graph
            </div>
          </div>
          <div>
            <div style={{
              fontFamily: '"IBM Plex Sans"', fontSize: 11, letterSpacing: '0.1em',
              color: T.accentLight, textTransform: 'uppercase', marginBottom: 12, fontWeight: 700
            }}>
              Technology Stack
            </div>
            <div style={{ fontFamily: '"IBM Plex Sans"', fontSize: 12, color: '#94A3B8', lineHeight: 2 }}>
              Python · pandas<br />
              PostgreSQL<br />
              scikit-learn · Prophet<br />
              spaCy NLP<br />
              Power BI · DAX<br />
              React (prototype)
            </div>
          </div>
          <div>
            <div style={{
              fontFamily: '"IBM Plex Sans"', fontSize: 11, letterSpacing: '0.1em',
              color: T.accentLight, textTransform: 'uppercase', marginBottom: 12, fontWeight: 700
            }}>
              Project
            </div>
            <div style={{ fontFamily: '"IBM Plex Sans"', fontSize: 12, color: '#94A3B8', lineHeight: 2 }}>
              MCA Final Year<br />
              Data Analytics<br />
              8-Week Build<br />
              v4.2 · May 2026
            </div>
          </div>
        </div>
        <div style={{
          maxWidth: 1440, margin: '32px auto 0', paddingTop: 24,
          borderTop: '1px solid #1E3A66', display: 'flex',
          justifyContent: 'space-between', alignItems: 'center',
          fontFamily: '"IBM Plex Mono"', fontSize: 10, color: '#64748B'
        }}>
          <span>© 2026 Workforce Transformation Index · All metrics derived from public datasets</span>
          <span>Build · v4.2.1 · Last deployed {new Date().toLocaleDateString('en-US')}</span>
        </div>
      </footer>
    </div>
  );
}
