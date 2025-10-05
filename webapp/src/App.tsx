import React from 'react'
import PipelinePage from './pages/PipelinePage'

export default function App(): JSX.Element{
  return (
    <div className="app">
      <header>
        <h1>AI Video Pipeline</h1>
      </header>
      <main>
        <PipelinePage />
      </main>
    </div>
  )
}
