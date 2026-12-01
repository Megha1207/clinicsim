import { createBrowserRouter } from 'react-router'
import { Layout } from './components/Layout'
import { ComparePage } from './pages/ComparePage'
import { ExperimentsPage } from './pages/ExperimentsPage'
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
      { path: '*', element: <div className="empty">Page not found.</div> },
    ],
  },
]

export const router = createBrowserRouter(routes)
