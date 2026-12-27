import { useQuery } from '@tanstack/react-query'
import { NavLink, Outlet } from 'react-router'
import { api, STATIC_MODE } from '../api/client'

const NAV = [
  { to: '/', label: 'Runs', end: true },
  { to: '/compare', label: 'Compare' },
  { to: '/regressions', label: 'Regressions' },
  { to: '/experiments', label: 'Experiments' },
  { to: '/failures', label: 'Failures' },
]

export function Layout() {
  const meta = useQuery({ queryKey: ['meta'], queryFn: api.meta, staleTime: 60_000 })
  return (
    <>
      <header className="app-header">
        <NavLink to="/" className="brand">
          ClinicSim
        </NavLink>
        <nav className="nav" aria-label="Main">
          {NAV.map((item) => (
            <NavLink key={item.to} to={item.to} end={item.end}>
              {item.label}
            </NavLink>
          ))}
        </nav>
        {meta.data ? (
          <span className="header-meta">
            v{meta.data.version} · evaluator v{meta.data.evaluator_version} · {meta.data.database}
            {meta.data.read_only ? ' · read-only' : ''}
          </span>
        ) : null}
      </header>
      {STATIC_MODE ? (
        <div className="banner" role="note">
          Read-only demo: real free-tier runs from the benchmark-v1 experiments, exported to static
          files. Filters and charts are computed in your browser; nothing here calls a model.{' '}
          <a href="https://github.com/Megha1207/clinicsim">Run ClinicSim yourself</a>.
        </div>
      ) : null}
      {meta.data?.demo ? (
        <div className="banner" role="note">
          Demo data. Runs marked <span className="tag">simulated</span> come from made-up{' '}
          <code>demo/</code> models driven through the real agents, environment and evaluator;
          their latency, tokens and costs are simulated. Runs marked <span className="tag">real</span>{' '}
          are actual free-tier model runs.
        </div>
      ) : null}
      <main>
        <Outlet />
      </main>
      <footer>
        All patients and records are synthetic and fictional. ClinicSim is a research project,
        not a medical product.
      </footer>
    </>
  )
}
