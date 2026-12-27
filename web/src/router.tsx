import { createBrowserRouter } from 'react-router'
import { Layout } from './components/Layout'
import { ComparePage } from './pages/ComparePage'
import { ExperimentPage } from './pages/ExperimentPage'
import { ExperimentsPage } from './pages/ExperimentsPage'
import { FailuresPage } from './pages/FailuresPage'
import { RegressionsPage } from './pages/RegressionsPage'
import { RunDetailPage } from './pages/RunDetailPage'
import { RunsPage } from './pages/RunsPage'

export const routes = [
  {
    path: '/',
    element: <Layout />,
    children: [
      { index: true, element: <RunsPage /> },
      { path: 'runs/:runId', element: <RunDetailPage /> },
      { path: 'compare', element: <ComparePage /> },
      { path: 'regressions', element: <RegressionsPage /> },
      { path: 'experiments', element: <ExperimentsPage /> },
      { path: 'experiments/:experimentId', element: <ExperimentPage /> },
      { path: 'failures', element: <FailuresPage /> },
      { path: '*', element: <div className="empty">Page not found.</div> },
    ],
  },
]

// Under a sub-path on GitHub Pages (VITE_BASE=/clinicsim/), routes live below it.
const basename = import.meta.env.BASE_URL.replace(/\/$/, '') || undefined

export const router = createBrowserRouter(routes, { basename })
