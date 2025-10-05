import React, { useState } from 'react'

const STAGES = [
  'Upload Script',
  'Parse Storyboard',
  'Generate Characters',
  'Render Scenes',
  'Compose Video'
]

function Stage({name, status}){
  return (
    <div className={`stage ${status}`}>
      <div className="stage-name">{name}</div>
      <div className="stage-status">{status}</div>
    </div>
  )
}

export default function PipelinePage(){
  const [statuses, setStatuses] = useState(STAGES.map(()=> 'idle'))
  const [running, setRunning] = useState(false)

  function reset(){
    setStatuses(STAGES.map(()=> 'idle'))
    setRunning(false)
  }

  async function runPipeline(){
    if(running) return
    setRunning(true)
    const nextStatuses = [...statuses]
    for(let i=0;i<STAGES.length;i++){
      nextStatuses[i] = 'running'
      setStatuses([...nextStatuses])
      // simulate work
      await new Promise(res => setTimeout(res, 900))
      nextStatuses[i] = 'done'
      setStatuses([...nextStatuses])
    }
    setRunning(false)
  }

  return (
    <div className="pipeline">
      <div className="controls">
        <button onClick={runPipeline} disabled={running}>Run Pipeline</button>
        <button onClick={reset}>Reset</button>
      </div>

      <div className="stages">
        {STAGES.map((s, i)=> (
          <Stage key={s} name={s} status={statuses[i]} />
        ))}
      </div>
    </div>
  )
}
