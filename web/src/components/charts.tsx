// Charts (Recharts). Marks follow the data-viz spec: bars at most 24px thick with a 4px
// rounded end, hairline grid, value labels at the bar tips, a tooltip on every bar, a
// legend whenever there are two series, and a table view under each chart.
import {
  Bar,
  BarChart,
  CartesianGrid,
  LabelList,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  type TooltipContentProps,
} from 'recharts'
import { useThemeColors } from '../lib/theme'

export interface BarDatum {
  key: string
  value: number | null
}

type TooltipProps = TooltipContentProps<number, string>

function ChartTooltip({
  active,
  payload,
  format,
}: TooltipProps & { format: (v: number | null) => string }) {
  if (!active || !payload?.length) return null
  const row = payload[0].payload as { key?: unknown }
  return (
    <div className="chart-tooltip">
      <div>
        <strong>{String(row.key)}</strong>
      </div>
      {payload.map((p) => (
        <div key={String(p.name)}>
          {String(p.name)}: {format(typeof p.value === 'number' ? p.value : null)}
        </div>
      ))}
    </div>
  )
}

const tick = (fill: string) => ({ fill, fontSize: 12 })

/** One series, one bar per group (e.g. pass rate by model). The title names the series,
 *  so there is no legend. Missing values (e.g. unknown cost) are listed, not drawn. */
export function HBarChart({
  title,
  sub,
  data,
  format,
  domainMax,
}: {
  title: string
  sub?: string
  data: BarDatum[]
  format: (v: number | null) => string
  domainMax?: number
}) {
  const c = useThemeColors()
  const drawn = data.filter((d) => d.value !== null)
  const missing = data.filter((d) => d.value === null)
  const height = Math.max(80, drawn.length * 34 + 30)
  return (
    <figure className="card" style={{ margin: 0 }} aria-label={title}>
      <div className="chart-title">{title}</div>
      {sub ? <div className="chart-sub">{sub}</div> : null}
      {drawn.length ? (
        <div style={{ width: '100%', height }}>
          <ResponsiveContainer>
            <BarChart data={drawn} layout="vertical" margin={{ left: 8, right: 56, top: 4, bottom: 4 }}>
              <CartesianGrid horizontal={false} stroke={c.grid} />
              <XAxis
                type="number"
                domain={[0, domainMax ?? 'auto']}
                tick={tick(c.muted)}
                tickFormatter={(v: number) => format(v)}
                stroke={c.axis}
              />
              <YAxis type="category" dataKey="key" width={170} tick={tick(c.text2)} stroke={c.axis} />
              <Tooltip
                cursor={{ fill: c.grid, opacity: 0.4 }}
                content={(props: TooltipProps) => <ChartTooltip {...props} format={format} />}
              />
              <Bar dataKey="value" name={title} fill={c.series1} barSize={16} radius={[0, 4, 4, 0]} isAnimationActive={false}>
                <LabelList
                  dataKey="value"
                  position="right"
                  formatter={(v: unknown) => format(typeof v === 'number' ? v : null)}
                  style={{ fill: c.text2, fontSize: 12 }}
                />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      ) : (
        <div className="empty">No data</div>
      )}
      {missing.length ? (
        <div className="chart-sub">Not shown (unknown): {missing.map((d) => d.key).join(', ')}</div>
      ) : null}
      <TableView
        headers={['', title]}
        rows={data.map((d) => [d.key, format(d.value)])}
      />
    </figure>
  )
}

export interface PairDatum {
  key: string
  a: number | null
  b: number | null
}

/** Two series per group (e.g. two models' pass rate per scenario), with a legend. */
export function PairedBarChart({
  title,
  sub,
  data,
  aLabel,
  bLabel,
  format,
  domainMax,
}: {
  title: string
  sub?: string
  data: PairDatum[]
  aLabel: string
  bLabel: string
  format: (v: number | null) => string
  domainMax?: number
}) {
  const c = useThemeColors()
  const height = Math.max(100, data.length * 40 + 30)
  return (
    <figure className="card" style={{ margin: 0 }} aria-label={title}>
      <div className="chart-title">{title}</div>
      {sub ? <div className="chart-sub">{sub}</div> : null}
      <div className="legend" aria-hidden="true">
        <span>
          <span className="swatch" style={{ background: c.series1 }} />A: {aLabel}
        </span>
        <span>
          <span className="swatch" style={{ background: c.series2 }} />B: {bLabel}
        </span>
      </div>
      <div style={{ width: '100%', height }}>
        <ResponsiveContainer>
          <BarChart data={data} layout="vertical" barGap={2} margin={{ left: 8, right: 48, top: 4, bottom: 4 }}>
            <CartesianGrid horizontal={false} stroke={c.grid} />
            <XAxis
              type="number"
              domain={[0, domainMax ?? 'auto']}
              tick={tick(c.muted)}
              tickFormatter={(v: number) => format(v)}
              stroke={c.axis}
            />
            <YAxis type="category" dataKey="key" width={190} tick={tick(c.text2)} stroke={c.axis} />
            <Tooltip
              cursor={{ fill: c.grid, opacity: 0.4 }}
              content={(props: TooltipProps) => <ChartTooltip {...props} format={format} />}
            />
            <Bar dataKey="a" name={`A: ${aLabel}`} fill={c.series1} barSize={10} radius={[0, 4, 4, 0]} isAnimationActive={false} />
            <Bar dataKey="b" name={`B: ${bLabel}`} fill={c.series2} barSize={10} radius={[0, 4, 4, 0]} isAnimationActive={false} />
          </BarChart>
        </ResponsiveContainer>
      </div>
      <TableView
        headers={['', `A: ${aLabel}`, `B: ${bLabel}`]}
        rows={data.map((d) => [d.key, format(d.a), format(d.b)])}
      />
    </figure>
  )
}

function TableView({ headers, rows }: { headers: string[]; rows: string[][] }) {
  return (
    <details>
      <summary>Show as table</summary>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              {headers.map((h) => (
                <th key={h}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row[0]}>
                {row.map((cell, i) => (
                  <td key={i} className={i ? 'num' : undefined}>
                    {cell}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  )
}
